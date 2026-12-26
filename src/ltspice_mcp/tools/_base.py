"""Shared utilities for tool handlers."""

import asyncio
import base64
import contextlib
import contextvars
import hashlib
import logging
import math
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from pathlib import Path, PurePath
from typing import Any, Literal, NamedTuple, TypedDict, TypeVar, get_args, get_origin

from mcp import types
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from ltspice_mcp.config import SIM_EXECUTABLES_KEY as _SIM_EXECUTABLES_KEY
from ltspice_mcp.config import SIM_SECTION as _SIM_SECTION
from ltspice_mcp.errors import (
    InvalidCursorError,
    LTSpiceMCPError,
    PathSecurityError,
    SimulationError,
    decided_reply,
    state_reading_on,
)
from ltspice_mcp.lib import (
    CIRCUIT_EXTENSIONS,
    atomic_write_bytes,
    pointers,
    presenter,
    response_budget,
    said_once,
)
from ltspice_mcp.lib.capabilities import CAPABILITIES_CALL
from ltspice_mcp.lib.circuit_file import existing_circuit
from ltspice_mcp.lib.continuation import Unfilled, mcp_call
from ltspice_mcp.lib.encoding import (
    eight_bit_statement,
    reading_observation,
    recording_eight_bit_reads,
)
from ltspice_mcp.lib.format import SAME_VALUE_RTOL, cap_note, held_to_cap
from ltspice_mcp.lib.job_registry import (
    recording_unread_records,
    unread_record_observations,  # noqa: TID251 - states it in every reply
    unread_record_statement,  # noqa: TID251 - states it in every refusal
)

# Re-exported façade names: the strict Pydantic base lives in ``lib`` (models
# below the tool layer declare models too), and the tool modules reach it here.
from ltspice_mcp.lib.log_conditions import COVERAGE as LOG_COVERAGE
from ltspice_mcp.lib.log_types import FAILED, NO_NUMBER_REASONS
from ltspice_mcp.lib.ltspice_window import (
    Comparison,
    Lacked,
    LackedLabel,
    LackedPart,
    LackedPort,
    LackedWire,
    OpenWindows,
    ReadBack,
    Shown,
)
from ltspice_mcp.lib.models import StrictModel as StrictModel
from ltspice_mcp.lib.netlist_graph import IncludeResolver
from ltspice_mcp.lib.observability import note_request
from ltspice_mcp.lib.presenter import ListCut as ListCut
from ltspice_mcp.lib.presenter import StoredAnswer as StoredAnswer
from ltspice_mcp.lib.presenter import not_sent as not_sent
from ltspice_mcp.lib.raster import DEFAULT_SCALE, RenderedImage, render_image
from ltspice_mcp.lib.raw_parser import OtherRawKind
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.reply_fields import (
    Kept,
    active_kept,
    keep_when_no_tool_replies,
    omit_silent,
    relax_required,
    replying_with,
)

# Re-exported, not defined here: both netlist injections live in the runner
# layer so the experiment coordinator (lib/) can call them without importing
# tools/, and the tool handlers keep reaching them through this module as before.
from ltspice_mcp.lib.runner_base import inject_logopinfo as inject_logopinfo
from ltspice_mcp.lib.runner_base import (
    inject_ngspice_control_write as inject_ngspice_control_write,
)
from ltspice_mcp.lib.schematic_renderer import render_svg
from ltspice_mcp.lib.schematic_scene import Scene
from ltspice_mcp.lib.sheet import and_list
from ltspice_mcp.lib.sheet_findings import RULES as SHEET_RULES
from ltspice_mcp.lib.signal_analysis import NO_REASON_GIVEN
from ltspice_mcp.lib.simulator import (
    family_refusal,
    no_simulator_message,
    simulator_family,
)
from ltspice_mcp.lib.symbol_library import SymbolResolver
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._schema import (
    ToolInput,
    build_input_schema,
    schema_from_typeddict,
)

logger = logging.getLogger(__name__)


class RawDialectFields(StrictModel):
    """Explicit format selection shared by RAW and log readers."""

    dialect: Literal["ltspice", "ngspice", "qspice", "xyce"] | None = Field(
        default=None,
        description="Explicit producing format for ambiguous imports; must agree with recorded and header evidence.",
    )


class OtherRawFields(StrictModel):
    """Read a job case's other raw in place of its raw."""

    other_raw: OtherRawKind | None = Field(
        default=None,
        description=(
            "Read the case's raw of this kind from its run row's other_raws instead "
            "of its raw (an FRA's results, a .tran's .op). Needs a job."
        ),
    )


class OptionalRawSelectionFields(RawDialectFields):
    """Choose a RAW plot only when the requested operation reads RAW."""

    plot_index: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        description="Zero-based RAW plot; omitted reads the first. A log source takes none.",
    )


# ---------------------------------------------------------------------------
# Response helpers — standardize tool output format
#
# All helpers return types.CallToolResult, the MCP protocol's canonical
# response type, with the reply's data as structuredContent. The server then
# makes the text block that data serialized (server._with_serialized_text), so
# the data dict has to carry everything a caller acts on.
# ---------------------------------------------------------------------------


# Most named key paths one scrub warning lists — a fully-NaN trace array
# should produce one warning naming a few paths plus a count, not thousands.
_SCRUB_NAMED_PATHS = 10


def _scrub_non_finite(obj: Any, path: str, stats: dict[str, Any]) -> Any:
    """Replace non-finite floats with None, copy-on-write, recording key paths.

    Returns ``obj`` itself when nothing changed so unchanged payloads cost no
    copies. ``stats`` accumulates ``total`` hits and the first few ``named``
    paths.
    """
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        stats["total"] += 1
        if len(stats["named"]) < _SCRUB_NAMED_PATHS:
            stats["named"].append(path or "<root>")
        return None
    if isinstance(obj, dict):
        out: dict | None = None
        for k, v in obj.items():
            nv = _scrub_non_finite(v, f"{path}.{k}" if path else str(k), stats)
            if nv is not v:
                if out is None:
                    out = dict(obj)
                out[k] = nv
        return out if out is not None else obj
    if isinstance(obj, list):
        out_l: list | None = None
        for i, v in enumerate(obj):
            nv = _scrub_non_finite(v, f"{path}[{i}]", stats)
            if nv is not v:
                if out_l is None:
                    out_l = list(obj)
                out_l[i] = nv
        return out_l if out_l is not None else obj
    return obj


def sanitize_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Null out non-finite floats and surface the substitution as a warning.

    NaN/Inf are not JSON: pydantic silently serializes them as null on the
    wire, so a degenerate result would read as a number that is simply
    missing. Per the emit-a-null-over-a-meaningless-number rule
    (lib/result_observations.py), substitute null OURSELVES and say so,
    naming the affected keys, so the substitution is a surfaced fact instead
    of a serializer accident.
    """
    stats: dict[str, Any] = {"total": 0, "named": []}
    scrubbed = _scrub_non_finite(data, "", stats)
    if not stats["total"]:
        return data
    unnamed = stats["total"] - len(stats["named"])
    note = (
        f"Non-finite values (NaN/Inf) at {', '.join(stats['named'])}"
        + (f" and {unnamed} more" if unnamed else "")
        + " were replaced with null; the underlying samples are not finite."
    )
    # Any hit already forced a fresh top-level dict via copy-on-write.
    existing = scrubbed.get("warnings")
    scrubbed["warnings"] = [*existing, note] if isinstance(existing, list) else [note]
    return scrubbed


def reply_payload(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` as a reply sends it: the fields that say nothing left out, with
    the kept fields of the tool replying now, and any number that is not finite
    replaced with null and reported.

    The one place the rule of ``lib/reply_fields.py`` is applied to a reply.
    The rule runs first, so a null written for a number that is not finite
    stays, named in ``warnings``. Inside :func:`replying_as`, the reading of
    any 8-bit circuit file the call read is stated (:func:`state_reading`)
    before the reply is cut or stored, so a stored answer and its pages carry
    it too. ``data`` is not changed.
    """
    tool = _REPLYING_TOOL.get()
    if tool is not None:
        data = state_reading(data, tool)
    return sanitize_payload(omit_silent(data, active_kept()))


def format_response(data: Mapping[str, Any]) -> types.CallToolResult:
    """Return a CallToolResult with ``data`` as its structuredContent.

    Accepts any mapping so TypedDict return values from lib functions pass
    through without cast/copy. The reply's text block is ``data`` serialized,
    which the server adds (``server._with_serialized_text``), so ``data`` must
    carry everything the caller needs to act on: any caller guidance (hints,
    referrals, recovery steps, caveats) belongs in it, conventionally as an
    optional ``hint`` key declared in the tool's output_schema. A handler adds
    only the blocks that are not text, such as an image.

    The fields that say nothing are left out of ``data`` here
    (:func:`reply_payload`).
    """
    # MCP SDK's CallToolResult wants a plain dict for structuredContent;
    # TypedDicts ARE plain dicts at runtime, but wrap defensively so
    # non-dict mappings (rare, but cheap to support) also work.
    payload: dict[str, Any] = dict(data) if not isinstance(data, dict) else data
    return types.CallToolResult(content=[], structured_content=reply_payload(payload))


def reply_target(state: SessionState) -> int | None:
    """The size, in estimated tokens, a reply of a tool with no ``budget``
    argument is presented to: ``[analysis] default_budget``, or None (every
    answer whole) when that is 0, or under the Python API's automatic mode,
    which promises complete results."""
    return resolve_response_budget(None, state).tokens


async def presented(
    data: dict[str, Any],
    *,
    tool: str,
    schema: Mapping[str, Any],
    snapshot: dict[str, Any] | Callable[[], dict[str, Any]],
    state: SessionState,
    annotate: presenter.Annotate | None = None,
    target: int | Literal["default"] | None = "default",
    records: Mapping[str, presenter.Record] | None = None,
    caps: Mapping[str, int] | None = None,
    over: presenter.Over | None = None,
    apart: Mapping[str, int] | None = None,
    series: presenter.Series | None = None,
    stamps: tuple[presenter.SourceStamp, ...] = (),
    delivery: said_once.Delivery | None = None,
) -> dict[str, Any]:
    """``data``, a complete answer, as the reply to send: whole when it fits
    the reply target, else cut by ``lib/presenter.py``, and stored when a list
    that is not one of ``records`` is cut. ``snapshot`` names what the answer
    was computed from; ``annotate`` adds the tool's words about a cut;
    ``over`` says once that the reply is still over its target; ``apart`` and
    ``series`` are as for ``presenter.present``; ``stamps`` are the source
    files' stamps taken before the answer was computed, which its pages
    check. ``target`` is the call's own
    (its ``budget``), else :func:`reply_target`. A pointer of the hint
    already sent in full in this session goes out short when ``delivery``
    shortens (``lib/said_once.py``). Build the result with
    :func:`format_response`, as :func:`present_reply` does."""
    data, planned, memory = _said_once_planned(data, state=state, delivery=delivery)
    shown = await asyncio.to_thread(
        presenter.present,
        reply_payload(data),
        schema,
        target=reply_target(state) if target == "default" else target,
        tool=tool,
        snapshot=snapshot,
        store=state.store,
        ttl_hours=state.config.result_set_ttl_hours,
        max_stored_mb=state.config.max_stored_answers_mb,
        annotate=annotate,
        records=records,
        caps=caps,
        over=over,
        apart=apart,
        series=series,
        stamps=stamps,
    )
    said_once.commit(planned, memory)
    return shown.reply


def said_once_applied(
    data: dict[str, Any], *, state: SessionState, delivery: said_once.Delivery
) -> dict[str, Any]:
    """``data`` with the pointers of its hint already sent in full in this
    session sent short, as :func:`presented` sends them, for a reply sent
    whole; the notes it carries are remembered as sent."""
    data, planned, memory = _said_once_planned(data, state=state, delivery=delivery)
    said_once.commit(planned, memory)
    return data


def _said_once_planned(
    data: dict[str, Any], *, state: SessionState, delivery: said_once.Delivery | None
) -> tuple[dict[str, Any], said_once.Plan | None, said_once.NotesSent | None]:
    """``data`` with the pointers already sent in this session sent short,
    the plan, and the memory to commit it to once the reply goes out."""
    _whole, memory = _note_delivery(state)
    planned = (
        said_once.plan(data, memory=memory, delivery=delivery, said=pointers.uses())
        if delivery is not None
        else None
    )
    if planned is not None:
        data = dict(data)
        said_once.apply(data, planned)
    return data, planned, memory


async def present_reply(
    data: dict[str, Any],
    *,
    tool: str,
    schema: Mapping[str, Any],
    snapshot: dict[str, Any] | Callable[[], dict[str, Any]],
    state: SessionState,
    annotate: presenter.Annotate | None = None,
    stamps: tuple[presenter.SourceStamp, ...] = (),
    delivery: said_once.Delivery | None = None,
) -> types.CallToolResult:
    """``data``, a complete answer, as a reply to the reply target
    (:func:`presented`). An answer that fits is what :func:`format_response`
    sends for ``data``."""
    reply = await presented(
        data,
        tool=tool,
        schema=schema,
        snapshot=snapshot,
        state=state,
        annotate=annotate,
        stamps=stamps,
        delivery=delivery,
    )
    # Through format_response, as every reply is built: the presented reply
    # is already as sent, which the rule leaves as it is.
    return format_response(reply)


@dataclass(frozen=True)
class _PageReader:
    """What the pages of one tool's stored answers need (:func:`register_page_reader`)."""

    schema: Mapping[str, Any]
    gone: str
    again: Callable[[presenter.StoredAnswer], str | None]
    annotate: Callable[
        [presenter.StoredAnswer], tuple[presenter.Annotate | None, Mapping[str, int] | None]
    ]
    caps: Callable[[presenter.StoredAnswer, int | None], Mapping[str, int]] | None
    sources: Callable[[presenter.StoredAnswer], presenter.SourceCheck]
    series: presenter.Series | None
    admits: Callable[[presenter.StoredAnswer, SessionState], None] | None


#: The page of a record a cursor names, as its kind's reader gives it: read
#: from the record now, at the cursor's place, to the call's target.
RecordReader = Callable[
    [presenter.RecordAt, SessionState, int | None], Awaitable[presenter.Answer]
]


@dataclass(frozen=True)
class _RecordKind:
    """What reads a kind of record (:func:`register_record_reader`)."""

    tool: str
    page: RecordReader


@dataclass(frozen=True)
class RecordPage:
    """A record cursor :func:`read_page` read: where it reads on (``at``), and
    ``page``, the function its kind registered that gives the page from there
    (:func:`register_record_reader`)."""

    at: presenter.RecordAt
    page: RecordReader


_PAGE_READERS: dict[str, _PageReader] = {}
_RECORD_READERS: dict[str, _RecordKind] = {}


def _check_stamps(stored: presenter.StoredAnswer) -> presenter.SourceCheck:
    return presenter.check_stamps(stored.stamps)


def register_page_reader(
    tool: str,
    *,
    schema: Mapping[str, Any],
    gone: str,
    again: Callable[[presenter.StoredAnswer], str | None],
    annotate: Callable[
        [presenter.StoredAnswer], tuple[presenter.Annotate | None, Mapping[str, int] | None]
    ],
    caps: Callable[[presenter.StoredAnswer, int | None], Mapping[str, int]] | None = None,
    sources: Callable[[presenter.StoredAnswer], presenter.SourceCheck] = _check_stamps,
    series: presenter.Series | None = None,
    admits: Callable[[presenter.StoredAnswer, SessionState], None] | None = None,
) -> None:
    """Register, once at import, what a page of ``tool``'s stored answers
    needs: its output ``schema``; ``gone``, how to get a fresh answer when the
    stored one has expired; ``again(stored)``, the call that gives the current
    answer, said when a source changed; ``annotate(stored)``, the tool's words
    about a cut and the lists kept apart (``presenter.present``); ``caps``,
    the most entries a list's page holds at a target; ``sources(stored)``,
    whether the files the answer was computed from are as they were; ``series``,
    how the tool redraws the samples its schema declares a series;
    ``admits(stored, state)``, which raises ``PathSecurityError`` when the
    session's sandbox refuses a path the stored answer's request named, as
    that request sent now would be refused. The annotate, caps, sources and
    admits functions run off the loop."""
    if tool in _PAGE_READERS:
        raise RuntimeError(f"a page reader for {tool!r} is already registered")
    _PAGE_READERS[tool] = _PageReader(schema, gone, again, annotate, caps, sources, series, admits)


def register_record_reader(kind: str, *, tool: str, page: RecordReader) -> None:
    """Register, once at import, ``page``: the function that gives the page
    of a record of ``kind`` a cursor names, as an answer of ``tool``, from
    the cursor alone (``page(at, state, target)``). The record is read, as
    it stands, by ``page``; :func:`read_page` gives it with the cursor's
    place (:class:`RecordPage`)."""
    if kind in _RECORD_READERS:
        raise RuntimeError(f"a record reader for {kind!r} is already registered")
    _RECORD_READERS[kind] = _RecordKind(tool, page)


async def read_page(
    cursor: str,
    state: SessionState,
    *,
    target: int | None,
) -> presenter.Answer | RecordPage | presenter.Unread:
    """What a cursor reads, decoded once and read by the reader of what it
    names: a page of a stored answer of the tool that stored it, as the
    answer :func:`present_pages` places; for a record cursor, the page
    function its kind registered, with where it reads on; or why it reads
    nothing.

    A page is served until its answer expires or is removed. It states at its
    root whether the files its answer was computed from changed
    (``source_changed``) or could not be checked (``source_not_checked``),
    with the call that gives the current answer. ``target`` is the reply's
    target, which a list's cap may depend on."""

    def opened() -> presenter.Answer | RecordPage | presenter.Unread:
        # The stored answer is read, and its sources checked, off the loop.
        found = presenter.open_cursor(  # noqa: TID251 - read_page is the one reader of cursors
            cursor,
            store=state.store,
            schemas={tool: reader.schema for tool, reader in _PAGE_READERS.items()},
            records=_RECORD_READERS.keys(),
        )
        if isinstance(found, presenter.Unread):
            return found
        if isinstance(found, presenter.RecordAt):
            return RecordPage(found, _RECORD_READERS[found.record.kind].page)
        stored, pointer, offset = found
        reader = _PAGE_READERS[stored.tool]
        if reader.admits is not None:
            # A page is read from the cursor alone, so the sandbox is asked
            # here what it would answer the request that stored the answer.
            reader.admits(stored, state)
        annotate, apart = reader.annotate(stored)
        held = None if reader.caps is None else reader.caps(stored, target).get(pointer)
        source = presenter.source_fields(reader.sources(stored), reader.again(stored))
        return presenter.Answer(
            "",
            reader.schema,
            stored.tool,
            stored.snapshot,
            annotate,
            None,
            None,
            apart,
            page=presenter.PageOf(stored, pointer, offset, held, source),
        )

    return await asyncio.to_thread(opened)


@dataclass(frozen=True)
class AnyPage:
    """The page a cursor of any tool names (:func:`read_any_page`): the tool
    whose reply it is a page of, the page as an answer to place, and how that
    tool redraws a series."""

    tool: str
    answer: presenter.Answer
    series: presenter.Series | None = None


#: How a caller gets a fresh answer for a stored answer whose tool its file
#: no longer names.
_GONE_ANY = "Send the call that gave the cursor again for a fresh answer."


async def read_any_page(cursor: str, state: SessionState, *, target: int | None) -> AnyPage:
    """The page ``cursor`` names, whichever tool gave it, as the page call
    reads it: a stored answer's page as its tool's reader places it, or a
    record's page as its kind's reader gives it, from the cursor alone.
    ``InvalidCursorError`` for anything else: an ``edit_schematic`` view
    cursor is named as one, and a gone stored answer says how its tool gives
    a fresh answer."""
    found = await read_page(cursor, state, target=target)
    if isinstance(found, RecordPage):
        kind = _RECORD_READERS[found.at.record.kind]
        return AnyPage(kind.tool, await kind.page(found.at, state, target))
    if isinstance(found, presenter.Answer):
        return AnyPage(found.tool, found, _PAGE_READERS[found.tool].series)
    if found.why == "not_a_cursor" and presenter.is_view_cursor(cursor):
        raise InvalidCursorError(
            f"{cursor[:40]!r} is an edit_schematic view cursor, not a page cursor; "
            "pass it to edit_schematic as view_cursors.",
            show_hint=False,
        )
    reader = _PAGE_READERS.get(found.tool)
    raise presenter.refused(
        cursor, found, returned_by="any tool", gone=_GONE_ANY if reader is None else reader.gone
    )


def page_schema_of(tool: str) -> Mapping[str, Any]:
    """The schema a page of ``tool``'s reply is in: its page reader's."""
    return _PAGE_READERS[tool].schema


async def present_pages(
    answers: Sequence[presenter.Answer],
    *,
    target: int | None,
    over: presenter.Over | None = None,
    series: presenter.Series | None = None,
) -> dict[str, Any]:
    """Pages :func:`read_page` gave, placed at their roots and cut together to
    ``target``, as the reply to send. Nothing is computed again or stored."""
    shown = await asyncio.to_thread(
        presenter.present_many,
        {},
        answers,
        target=target,
        store=None,
        ttl_hours=0,
        over=over,
        series=series,
    )
    return shown.reply


#: The most run rows an MCP reply about a job holds when it has no target
#: (``[analysis] default_budget = 0`` and no ``budget``), as pages held before
#: replies were cut by size. The Python API's automatic mode holds them all.
ROWS_WITHOUT_TARGET = 50

_NOTES_IN_FULL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "notes_in_full", default=False
)


def _note_delivery(state: SessionState) -> tuple[bool, said_once.NotesSent | None]:
    """How this call's replies deliver standing notes and pointers: whether
    it arrived through the Python API's automatic mode, which returns every
    answer whole, and the memory of notes sent, None where every note goes
    out in full and none is remembered (that mode, and :func:`notes_in_full`)."""
    whole = in_automatic_door()
    return whole, None if whole or _NOTES_IN_FULL.get() else state.notes_sent


@contextlib.contextmanager
def notes_in_full() -> Iterator[None]:
    """Present the replies inside with every standing note in full, and
    remember none of them: for a call the server makes on its own behalf, such
    as the Python API's polling wait, whose reply no caller reads."""
    token = _NOTES_IN_FULL.set(True)
    try:
        yield
    finally:
        _NOTES_IN_FULL.reset(token)


#: Builds one job's complete answer at a moment, every run row and its
#: attached analysis whole.
JobAnswerBuild = Callable[[], dict[str, Any]]


@dataclass(frozen=True)
class JobAnswerParts:
    """What a tool tells the reply layer about a job's answer
    (:func:`present_job_answer`)."""

    #: The pointer of the answer's run rows, which are cut as rows.
    rows: str
    #: The record a job's run rows are read back from, by job id.
    record: Callable[[str], presenter.Record]
    #: The words a cut of the run rows adds, by job id (None for an answer that
    #: names no job) and the complete answer before the cut, with the fields
    #: it adds that are sized apart and the bound each reserves
    #: (``presenter.present``'s ``apart``).
    annotate: Callable[
        [str | None, Mapping[str, Any]], tuple[presenter.Annotate, Mapping[str, int]]
    ]
    #: The answer of another tool the answer carries (a receipt's attached
    #: analysis), as the presenter presents it beside the job's own under one
    #: target: ``(answer, target, whole, built)``, whole for the Python API's
    #: automatic mode, ``built`` the answer's observations as built, before
    #: any is sent by its code; None when it carries none.
    attached: Callable[[dict[str, Any], int | None, bool, Sequence[Any]], presenter.Answer | None]
    #: How the presenter redraws the attached answer's series.
    series: presenter.Series | None
    #: The other lists of the answer the job's record holds, by pointer, each
    #: with its record, by job id.
    other_records: Callable[[str], Mapping[str, presenter.Record]] = lambda _job_id: {}
    #: The run-row fields every row of the complete answer holds with one
    #: value, each with that value.
    every_row: Callable[[Mapping[str, Any]], dict[str, Any]] = lambda _data: {}
    #: States once, in the answer, what each row or finding would repeat:
    #: ``(answer, every_row)``, with ``every_row`` as given by ``every_row``.
    state: Callable[[dict[str, Any], Mapping[str, Any]], None] = lambda _data, _facts: None


def say_over_target(reply: dict[str, Any], size: int, target: int, *, more: str = "") -> None:
    """Say once that a reply went out over its target, what it cut, and
    ``more`` (``response_budget.over_target_observation``). The reply's
    ``observations`` list is replaced, not extended, so the answer it was cut
    from keeps its own."""
    held = _cuts_held(reply)
    if "runs_not_shown" in reply:
        # Never cut, so part of what the target could not hold.
        more = " ".join(
            part
            for part in (
                "runs_not_shown, which is never cut, is part of what the target could not hold.",
                more,
            )
            if part
        )
    reply["observations"] = [
        *reply.get("observations", []),
        response_budget.over_target_observation(size, target, held, more=more),
    ]


def _cuts_held(reply: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """What ``reply`` holds of each list the presenter cut, by the list's
    pointer from the reply's root: the cut of each answer placed in it (the
    reply's own ``cut`` and that of each answer nested in it, such as an entry
    of a batch or a receipt's attached analysis), in the order they appear."""
    held: dict[str, tuple[int, int]] = {}

    def walk(node: Any, at: str) -> None:
        if isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f"{at}/{index}")
            return
        if not isinstance(node, Mapping):
            return
        cut = node.get("cut")
        if isinstance(cut, Mapping) and all(
            isinstance(pointer, str) and pointer.startswith("/") for pointer in cut
        ):
            for pointer, entry in cut.items():
                if isinstance(entry, Mapping):
                    held[f"{at}{pointer}"] = (entry["returned"], entry["total"])
        for key, child in node.items():
            if key != "cut":
                walk(child, f"{at}/{presenter.join_pointer((str(key),))[1:]}")

    walk(reply, "")
    return held


#: The most entries an MCP reply with no target sends of a list the presenter
#: may cut and nothing else holds to fewer. Also the largest page a caller may
#: ask of a list by size: any surface that lets a caller ask for a page size,
#: including run_experiments' attached-analysis request, bounds itself on this
#: name, so a limit accepted at submission is a limit the analysis can serve.
MAX_PAGE_SIZE = 100


def caps_without_target(
    answer: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    root: str = "",
    named: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """The most entries an MCP reply with no target sends of each list of
    ``answer`` the presenter may cut (``schema``), by pointer under ``root``:
    ``named`` where it names the list (by its pointer from ``answer``), else
    :data:`MAX_PAGE_SIZE`, so no list of a reply with no target is unbounded.
    The Python API's automatic mode holds none, so its caller passes none."""
    named = named or {}
    return {
        f"{root}{pointer}": named.get(pointer, MAX_PAGE_SIZE)
        for pointer, _kind in presenter.cuttable_lists(answer, schema)
    }


async def present_job_answer(
    build: JobAnswerBuild,
    parts: JobAnswerParts,
    *,
    tool: str,
    schema: Mapping[str, Any],
    budget: "ResponseBudget",
    state: SessionState,
    delivery: said_once.Delivery,
) -> dict[str, Any]:
    """One delivery of a job's answer as the reply to send, through the
    presenter. Build the result with :func:`format_response`.

    ``build`` gives the job's complete answer. Its run rows (``parts.rows``)
    are cut as rows to fit the budget's target, at least one kept, and read
    back from the job's record (``parts.record``), so nothing is stored for
    them and no file is written. The answer of another tool it carries
    (``parts.attached``, a receipt's attached analysis) is presented beside
    it under the same target (``presenter.present_many``), one size search
    over the lists of both, and is stored as that tool's answer when it is
    cut. A standing note this session was already sent in full goes out by
    its code when ``delivery`` shortens (``lib/said_once.py``); the Python
    API's automatic mode sends every note in full. A reply still over its
    target says so once. An answer that names no job has no record to read
    rows back from, so its rows are stored.

    Rendering and sizing a large job's whole table is slow, so it runs off the
    loop: the snapshot behind ``build`` is detached, and the session's note
    memory takes its own lock.
    """
    whole, memory = _note_delivery(state)
    # With no target an MCP reply still holds a bounded number of run rows;
    # the Python API's automatic mode returns them all.
    caps = {parts.rows: ROWS_WITHOUT_TARGET} if budget.tokens is None and not whole else None
    reply, planned = await asyncio.to_thread(
        _present_job_answer,
        build,
        parts,
        tool,
        schema,
        budget,
        state,
        delivery,
        memory,
        caps,
        whole,
    )
    # Remembered on the loop, once the reply is in hand: a call cancelled
    # while the thread ran records nothing it did not send.
    said_once.commit(planned, memory)
    return reply


def _present_job_answer(
    build: JobAnswerBuild,
    parts: JobAnswerParts,
    tool: str,
    schema: Mapping[str, Any],
    budget: "ResponseBudget",
    state: SessionState,
    delivery: said_once.Delivery,
    memory: said_once.NotesSent | None,
    caps: Mapping[str, int] | None,
    whole: bool,
) -> tuple[dict[str, Any], said_once.Plan | None]:
    """The reply, and the plan of standing notes it carries, which the caller
    commits to the memory."""
    data = build()
    job_id = data.get("job_id")
    named = isinstance(job_id, str)
    # A presented reply about a job states once what each of its rows would
    # repeat; the Python API's automatic mode returns the answer whole. An
    # answer that names no job is stored when cut, so it is stored as built.
    stating = named and not whole
    # The observations as built, before a note is sent by its code: what the
    # attached answer compares its own with.
    built = list(data.get("observations") or ())
    every_row = parts.every_row(data) if stating else {}
    if every_row:
        response_budget.append_hint(data, pointers.say("rows_state_every_row"))
    planned = said_once.plan(data, memory=memory, delivery=delivery, said=pointers.uses())
    said_once.apply(data, planned)
    if stating:
        parts.state(data, every_row)
    annotate, apart = parts.annotate(job_id if named else None, data)
    answer = reply_payload(data)
    answers = [
        presenter.Answer(
            "",
            schema,
            tool,
            {"request_id": data.get("request_id")},
            annotate=annotate,
            records=(
                {parts.rows: parts.record(job_id), **parts.other_records(job_id)}
                if named
                else None
            ),
            caps=caps,
            apart=apart,
        )
    ]
    attached = parts.attached(answer, budget.tokens, whole, built)
    if attached is not None:
        answers.append(attached)
    shown = presenter.present_many(
        answer,
        answers,
        target=budget.tokens,
        store=state.store,
        ttl_hours=state.config.result_set_ttl_hours,
        max_stored_mb=state.config.max_stored_answers_mb,
        over=say_over_target,
        series=parts.series,
    )
    # Every list of a job's own answer it may cut is held by the job's record
    # (its run rows, its circuits' findings); an answer that names no job has
    # none, so its rows are stored.
    assert shown.stored is None or not named, "a job's answer cut a list not a record"
    return shown.reply, planned


def image_content(image: RenderedImage) -> types.ImageContent:
    """A raster image as the MCP image block a model looks at."""
    return types.ImageContent(
        type="image",
        data=base64.b64encode(image.data).decode("ascii"),
        mime_type=image.mime_type,
    )


# ---------------------------------------------------------------------------
# Shared tool schema fragments and annotations
# ---------------------------------------------------------------------------

#: ``cut``: present on a reply too long to send whole, by the JSON Pointer of
#: each list it cut (``lib/presenter.py``).
CUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present when the reply was too long to send whole: each list it cut, by "
        "JSON Pointer, with the entries it holds. Pass next back to read the rest."
    ),
    "additionalProperties": {
        "type": "object",
        "properties": {
            "total": {"type": "integer", "description": "Entries in the whole list."},
            "returned": {"type": "integer", "description": "Entries this reply holds."},
            "offset": {
                "type": "integer",
                "description": "The index of the first entry this reply holds; absent for 0.",
            },
            "next": {
                "type": "string",
                "description": "The cursor for the entries after these; absent on the last.",
            },
            "rest": {
                "type": "string",
                "description": (
                    "Present on an entry that leaves entries out and has no next: where "
                    "the rest is."
                ),
            },
        },
        "required": ["total", "returned"],
    },
}

#: ``page_of``: present on a page read from a stored answer
#: (``presenter.present_page``).
PAGE_OF_SCHEMA: dict[str, Any] = {
    "type": "string",
    "description": (
        "Present on a page: the JSON Pointer of the list this page reads. A page holds "
        "that list's entries and what identifies it; every other field the first reply "
        "gave is left out, not absent."
    ),
}

#: ``source_changed``: present on a page whose answer's source files changed
#: since it was computed (``presenter.source_fields``). Never cut.
SOURCE_CHANGED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present on a page when a file its answer was computed from changed since: the "
        "page is still of that answer. detail says how, and the call that gives the "
        "current answer."
    ),
    "properties": {
        "changed": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
        "detail": {"type": "string"},
    },
    "required": ["changed", "detail"],
}

#: ``source_not_checked``: present on a page when whether its answer's source
#: files changed could not be checked (``presenter.source_fields``).
SOURCE_NOT_CHECKED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present on a page when whether a file its answer was computed from changed "
        "could not be checked: the page is of that answer. detail says why."
    ),
    "properties": {
        "reason": {
            "type": "string",
            "enum": ["gone", "window_closed", "unreadable", "bridge_unavailable", "not_stamped"],
        },
        "detail": {"type": "string"},
    },
    "required": ["reason", "detail"],
}

#: ``stored_answer``: where the complete answer behind a cut reply is kept.
STORED_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present beside cut: the complete answer, kept as JSON under 'answer' in the "
        "file at path until it expires, and what it was computed from; or, when it "
        "could not be written, only not_kept, and the cut entries carry no cursor."
    ),
    "properties": {
        "id": {"type": "string"},
        "path": {"type": "string"},
        "not_kept": {
            "type": "object",
            "description": "Why the answer could not be kept, and what to ask instead.",
            "properties": {"code": {"type": "string"}, "message": {"type": "string"}},
            "required": ["code", "message"],
        },
        "snapshot": {
            "type": "object",
            "description": (
                "What the answer was computed from, such as a file's sha256: a page "
                "read later says whether it predates a change."
            ),
        },
    },
}

#: A reference more than one instance card of one scope of a netlist carries
#: (``spice_lex_views.RepeatedReference.as_dict``).
REPEATED_REFERENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reference": {"type": "string", "description": "As its first card writes it."},
        "subcircuit": {
            "type": "array",
            "items": {"type": "string"},
            CUT: NEVER,
            "description": "The .subckt bodies it is in, outermost first; absent at the top level.",
        },
        "lines": {
            "type": "array",
            "items": {"type": "integer"},
            CUT: NEVER,
            "description": "The first line of each card that carries it.",
        },
    },
    "required": ["reference", "lines"],
}

# Output-schema fragment for the optional ``hint`` key: caller guidance a
# reply carries in its data (see format_response). Sites needing a custom
# description inline their own dict.
HINT_SCHEMA: dict[str, str] = {"type": "string"}

# Free-text measurement caveats (see the observations-vs-warnings rule in
# lib/result_observations.py).
WARNINGS_SCHEMA: dict[str, Any] = {"type": "array", "items": {"type": "string"}, CUT: NEVER}

PIN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
        "dir": {"type": "string"},
        "order": {"type": "integer"},
    },
}

BBOX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "x": {"type": "integer"},
        "y": {"type": "integer"},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
    },
}

#: The LTspice window a reply names: its process, and the build it runs.
LTSPICE_WINDOW_PROPERTIES: dict[str, Any] = {
    "pid": {"type": "integer", "description": "The LTspice process."},
    "version": {"type": "string"},
}


#: What a reply says of something a caller asked to be shown in LTspice.
LTSPICE_SHOWN_PROPERTIES: dict[str, Any] = {
    "shown": {"type": "boolean"},
    **LTSPICE_WINDOW_PROPERTIES,
    "started": {
        "type": "boolean",
        "description": "LTspice was not running and was started for this.",
    },
}


def shown_in_window(shown: Shown) -> dict[str, Any]:
    """The window something was shown in, as a reply says it: ``shown``, the
    window, and ``started`` when LTspice was started for it."""
    report: dict[str, Any] = {
        "shown": True,
        "pid": shown.window.pid,
        "version": shown.window.version,
    }
    if shown.started:
        report["started"] = True
    return report


#: How a reply that lists them says where a window's sheet differs from its file.
LTSPICE_DIFFERENCE_ENTRIES: dict[str, Any] = {
    "only_in_window": {
        "type": "array",
        "items": {"type": "string"},
        CUT: ITEMS,
        "description": (
            "Where it differs: what the window has and the file lacks, each a "
            "symbol with its attributes or one other line, as .asc lines. A part "
            "whose value changed is in both lists, once with each value."
        ),
    },
    "only_in_file": {
        "type": "array",
        "items": {"type": "string"},
        CUT: ITEMS,
        "description": "The same, for what the file has and the window lacks.",
    },
    "difference_omitted": {
        "type": "integer",
        "description": "How many more entries differ than the two lists hold.",
    },
    "hint": {
        "type": "string",
        "description": "With difference_omitted: the call that reads every entry.",
    },
}


def difference_in_full(sheet: str = "this path", window: str = "the window's process") -> str:
    """The call that reads every entry where an LTspice window's copy of a sheet
    differs from its file, as a reply names it: ``inspect``'s ``open_in_ltspice``
    query given the sheet as ``path`` and the window as ``pid``, which pages them.

    A reply that names a difference only in part (``Difference.summary``, or the
    first entries of each side) points here; ``sheet`` and ``window`` say where
    that reply gives the two.
    """
    return (
        "inspect(queries=[{'kind': 'open_in_ltspice', 'path': ..., 'pid': ...}]) with path "
        f"set to {sheet} and pid to {window} "
        "reads every entry where the window's copy differs from the file, paged."
    )


def sha256_from_open_in_ltspice(sheet: str) -> str:
    """Where a reply that carries no sha256 of a sheet tells its reader to find
    it: ``inspect``'s ``open_in_ltspice`` query given the sheet as ``path``,
    whose reply gives the file's ``sha256``. ``sheet`` says where the reply
    gives the sheet."""
    return (
        "the sha256 that inspect(queries=[{'kind': 'open_in_ltspice', 'path': ...}]) with "
        f"path set to {sheet} gives"
    )


def open_window_call(
    sheet: str, sha256: str, choice: str | None, *, window_pid: str | None = None
) -> str:
    """The ``edit_schematic`` call that saves or drops an LTspice window's copy
    of a sheet once the user has chosen, as every reply that sends its reader
    there writes it.

    The call acts on an existing file, so like every write to one it is
    refused without the file's sha256 as ``expected_sha256``
    (``expected_sha256_required``): each argument it needs is written out,
    ``sheet`` saying where the reply gives the sheet's path and ``sha256``
    where its reader finds that sha256. ``choice`` is the ``open_window``
    value, ``"save"`` or ``"discard"``, or None for the reader to choose;
    ``window_pid`` says which window's process, for a save where several
    windows hold different copies. Written by ``continuation.mcp_call``.
    """
    arguments: dict[str, Any] = {
        "path": Unfilled(sheet),
        "ops": [],
        "expected_sha256": Unfilled(sha256),
        "open_window": Unfilled("save or discard") if choice is None else choice,
    }
    if window_pid is not None:
        arguments["window_pid"] = Unfilled(window_pid)
    return mcp_call("edit_schematic", arguments)


#: What of the file an LTspice window does not show, which is no difference
#: between the two (``Comparison.not_in_window``).
NOT_IN_WINDOW_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    CUT: ITEMS,
    "description": (
        "What the file has and the window lacks all or part of, each as the file's own .asc "
        "lines: wires, labels and parts of the kinds LTspice 26.1.1 leaves out when it opens "
        "a sheet. No part of a difference. The user may instead have deleted a wire or a "
        "label there; the hint or note says more."
    ),
}

#: What LTspice was recorded doing (``tests/fixtures/ltspice_bridge_recorded``:
#: the sheets ``wires`` and ``wires_and_pins``).
_LEFT_OUT_ON_OPENING = (
    "LTspice 26.1.1 leaves out a wire straight between two pins of one part, and one of "
    "no length, when it opens a sheet"
)


#: Of how many wires a sentence gives the points that delete them.
_POINTS_GIVEN = 10
#: How many labels, ports or parts a sentence names.
_NAMED = 10


def lines_of(lacked: Sequence[Lacked]) -> list[str]:
    """The file's own lines that draw ``lacked``, each once: one can draw two wires."""
    return list(dict.fromkeys(line for each in lacked for line in each.lines))


def _it(lacked: Sequence[Lacked]) -> str:
    """``lacked`` after a sentence that named its lines."""
    return "it" if len(lines_of(lacked)) == 1 else "them"


def _one(wires: Sequence[LackedWire]) -> str:
    """Any one of ``wires`` after such a sentence."""
    return "it" if len(lines_of(wires)) == 1 else "one"


def _lines_named(wires: Sequence[LackedWire]) -> str:
    """``lines_of``, as a sentence names them: every one, since nothing else in
    the reply holds them and after a commit no call reads them again."""
    return "; ".join(lines_of(wires))


def _ends_of(wire: LackedWire) -> str:
    (x1, y1), (x2, y2) = wire.run
    return f"x1={x1}, y1={y1}, x2={x2}, y2={y2}"


def _how_to_delete(wires: Sequence[LackedWire], again: str) -> str:
    """How ``edit_schematic`` takes one of ``wires`` that the user deleted in the
    window out of the file: by its own ends where several lines draw it or one
    goes on past it, and otherwise by the ends of the line. ``again`` says what
    the user did and what to do, up to the way."""
    by_points = [wire for wire in wires if not wire.is_one_line]
    ways = []
    for wire in by_points[:_POINTS_GIVEN]:
        rest = " (the rest of the line stays)" if wire.goes_on else ""
        ways.append(f"{_ends_of(wire)} for {' and '.join(wire.lines)}{rest}")
    which = " for any other line" if by_points else ""
    if len(by_points) > _POINTS_GIVEN:
        others = "each of the others goes by the points of the two pins it lies between"
        ways.append(cap_note(_POINTS_GIVEN, len(by_points), "such wires", others))
        # "Any other line" would take in the lines of the wires not listed here.
        which = " for a line that ends at both those pins or has no length"
    if len(by_points) < len(wires):
        ways.append(f"the line's x1, y1, x2 and y2{which}")
    return f"{again}, with edit_schematic's remove_wire op and {'; '.join(ways)}."


def _window(pid: int | None) -> str:
    return "the LTspice window" + ("" if pid is None else f" of process {pid}")


def _wires_of(lacked: Sequence[Lacked]) -> list[LackedWire]:
    return [each for each in lacked if isinstance(each, LackedWire)]


def _maybe_never_held(why: str, it: str) -> str:
    """``why``, as what may be the reason a window lacks something: the user may
    have deleted it there instead."""
    return f"{why}, so the window may never have held {it}."


def _delete_labels(lacked: Sequence[Lacked], again: str) -> list[str]:
    """How ``edit_schematic`` takes a label among ``lacked`` that the user deleted
    in the window out of the file, after ``again`` (:func:`_how_to_delete`)."""
    if not any(isinstance(each, LackedLabel) for each in lacked):
        return []
    return [
        f"{again}: edit_schematic's remove_net_label op with the label's x and y removes every "
        "label on the point, and add_net_label puts the last one back."
    ]


def _never_shown(
    lacked: Sequence[Lacked], lead: str, *, listed: bool = False, opened: bool = False
) -> list[str]:
    """What a reply says of the labels, ports and parts among ``lacked``: which
    they are, after ``lead`` ("... does not show"), and what LTspice leaves out.
    ``listed`` and ``opened`` are as in :func:`not_in_window_note`."""
    said: list[str] = []

    def name(noun: str, named: Sequence[str], why: str) -> None:
        if not named:
            return
        shown = named[:_NAMED] if listed else named
        names = "; ".join(shown)
        if len(named) > len(shown):
            names += f" ({cap_note(_NAMED, len(named), noun, 'not_in_window has the others')})"
        it = "it" if len(named) == 1 else "them"
        said.append(f"{lead} {names}: {f'{why}.' if opened else _maybe_never_held(why, it)}")

    name(
        "labels",
        [
            f"label '{each.name}' at ({each.at[0]},{each.at[1]}), where the last is '{each.kept}'"
            for each in lacked
            if isinstance(each, LackedLabel)
        ],
        "of different labels on one point LTspice 26.1.1 keeps only the last in the file "
        "when it opens a sheet",
    )
    name(
        "ports",
        [
            f"the port of a label at ({each.at[0]},{each.at[1]})"
            for each in lacked
            if isinstance(each, LackedPort)
        ],
        "LTspice 26.1.1 keeps no IOPIN line on a point with more than one FLAG line when it "
        "opens a sheet",
    )
    name(
        "parts",
        [
            f"{each.reference} at ({each.at[0]},{each.at[1]}), symbol '{each.symbol}'"
            for each in lacked
            if isinstance(each, LackedPart)
        ],
        "LTspice 26.1.1 leaves a part out when it opens a sheet and does not find its symbol",
    )
    return said


def not_in_window_note(
    lacked: Sequence[Lacked],
    *,
    listed: bool = False,
    pid: int | None = None,
    takes_an_edit: bool = True,
    opened: bool = False,
) -> str:
    """What a reply says of ``lacked``, what a window does not show of the file
    (``Comparison.not_in_window``): what a save from the window does, and how to
    delete a wire or a label that the user deleted there, where an edit is taken
    now (``takes_an_edit``). ``opened`` says the window has just opened the file,
    so nobody deleted anything there. With ``listed``, the reply lists it under
    ``not_in_window``. ``pid`` is the window's process, where the place of the
    note does not say it."""
    wires = _wires_of(lacked)
    window = _window(pid)
    lead = f"{window[0].upper()}{window[1:]} does not show"
    said = _never_shown(lacked, lead, listed=listed, opened=opened)
    if wires:
        in_part = any(wire.goes_on for wire in wires)
        if listed and len(wires) == len(lacked):
            lacks = "lacks, all or part of each" if in_part else "does not"
            said.append(f"not_in_window lists what the file has and {window} {lacks}.")
        else:
            absent = "not or only partly" if in_part else "not"
            said.append(f"In the file and {absent} in {window}: {_lines_named(wires)}.")
        said.append(
            f"{_LEFT_OUT_ON_OPENING}."
            if opened
            else _maybe_never_held(_LEFT_OUT_ON_OPENING, _it(wires))
        )
    said.append(f"A save from the window removes {_it(lacked)} from the file.")
    if takes_an_edit and not opened:
        said += _delete_labels(
            lacked, "If the user deleted a label there, delete it from the file too"
        )
        if wires:
            said.append(
                _how_to_delete(
                    wires, f"If the user deleted {_one(wires)} there, delete it from the file too"
                )
            )
    return " ".join(said)


def copy_not_known_note(copy: ReadBack, *, pid: int | None = None) -> list[str]:
    """What a reply says where a window took a sheet and its copy, read back, does
    not say that it shows it (``ReadBack.not_known``)."""
    if copy.not_known is None:
        return []
    return [
        f"It is not known whether {_window(pid)} shows the file's sheet: {copy.not_known}. "
        "Look at it there, or ask with inspect's open_in_ltspice query."
    ]


def read_back_notes(
    copy: ReadBack, *, pid: int | None = None, takes_an_edit: bool = True, opened: bool = False
) -> list[str]:
    """What a reply that lists ``not_in_window`` says beside it of what a window
    then holds (``ReadBack``). The rest is as in :func:`not_in_window_note`."""
    said = copy_not_known_note(copy, pid=pid)
    if copy.lacks:
        said.append(
            not_in_window_note(
                copy.lacks, listed=True, pid=pid, takes_an_edit=takes_an_edit, opened=opened
            )
        )
    return said


def _undecided_note(parts: Sequence[LackedPart], discard: str) -> str:
    """What a reply says of ``parts`` that only the file has and that LTspice may
    not have found the symbol of (``Comparison.undecided``). ``discard`` is the
    call that opens the file in the window again."""
    by_symbol: dict[str, list[LackedPart]] = {}
    for part in parts:
        by_symbol.setdefault(part.symbol, []).append(part)
    said: list[str] = []
    for symbol, placed in by_symbol.items():
        names = and_list([part.reference for part in placed])
        are, were, them = (
            ("is", "it was", "it") if len(placed) == 1 else ("are", "they were", "them")
        )
        said.append(
            f"{names} {are} only in the file: {were} deleted in the window, or LTspice did not "
            f"find symbol '{symbol}', which the server reads from {placed[0].read_from}. If "
            f"nobody deleted {them}, see that {PurePath(symbol.replace(chr(92), '/')).name}.asy "
            "is beside the sheet, then open the file in the window again."
        )
    said.append(f"{discard} opens it, and drops any other change made in the window.")
    return " ".join(said)


def window_copy_notes(
    compared: Comparison, *, sheet: str, sha256: str, listed: bool = True, pid: int | None = None
) -> list[str]:
    """What a reply says beside ``window_difference`` of a window's copy: what of
    the file it does not show, and which parts it may lack for want of a symbol.
    ``sheet`` and ``sha256`` are as in :func:`open_window_call`, and ``listed``
    and ``pid`` as in :func:`not_in_window_note`."""
    said: list[str] = []
    if compared.not_in_window:
        same = compared.difference is None
        said.append(
            not_in_window_note(compared.not_in_window, listed=listed, pid=pid, takes_an_edit=same)
        )
    if compared.undecided:
        said.append(
            _undecided_note(compared.undecided, open_window_call(sheet, sha256, "discard"))
        )
    return said


def _lacked_before(wires: Sequence[LackedWire], pid: int) -> str:
    had = "have all of" if any(wire.goes_on for wire in wires) else "have"
    return f"Before this edit {_window(pid)} did not {had} {_lines_named(wires)}."


def changed_wires_note(
    wires: Sequence[LackedWire], *, pid: int, shown: bool, takes_an_edit: bool = True
) -> str:
    """What the reply to a commit says of ``wires`` that the window of process
    ``pid`` was without before the edit, and that no op is named for since
    (``LackedSince.changed``). ``shown`` says the window took the sheet, and
    ``takes_an_edit`` that the next edit of it is taken now."""
    said = [_lacked_before(wires, pid)]
    in_part = [wire for wire in wires if wire.goes_on]
    if in_part:
        stretches = (f"{_ends_of(wire)} of {' and '.join(wire.lines)}" for wire in in_part)
        said.append(f"It lacked {'; '.join(stretches)}.")
    they = "it" if len(lines_of(wires)) == 1 else "they"
    said.append(
        f"This edit moved or changed part of the sheet, so {they} may be drawn elsewhere or by "
        "other lines now, and a line in the old place can be another wire."
        + (" The window shows the file's sheet." if shown else "")
    )
    said.append(_maybe_never_held(_LEFT_OUT_ON_OPENING, _it(wires)))
    if takes_an_edit:
        said.append(
            f"If the user had deleted {_one(wires)} there, read the sheet again and delete only "
            "what the window lacked, where it is still drawn."
        )
    return " ".join(said)


def given_back_note(lacked: Sequence[Lacked], *, pid: int, known: bool = True) -> str:
    """What the reply to a commit says of ``lacked``, what the window of process
    ``pid`` was without before the edit and has now (``lacked_since``). Without
    ``known`` its copy does not say that it has them (:func:`copy_not_known_note`)."""
    wires = _wires_of(lacked)
    said = _never_shown(lacked, f"Before this edit {_window(pid)} did not show")
    if wires:
        said.append(_lacked_before(wires, pid))
    if known:
        said.append(f"It has {_it(lacked)} now, because it shows the file's sheet.")
    said += _delete_labels(lacked, "If the user had deleted a label there, delete it again")
    if wires:
        said.append(_maybe_never_held(_LEFT_OUT_ON_OPENING, _it(wires)))
        said.append(
            _how_to_delete(wires, f"If the user had deleted {_one(wires)} there, delete it again")
        )
    return " ".join(said)


def window_difference(compared: Comparison, *, entries: int = 0) -> dict[str, Any]:
    """Whether an LTspice window's copy of a sheet is the file's, as a reply says
    it of the two ``compared``: ``differs_from_file``, with ``difference`` when it
    does, and ``not_in_window`` for what of the file the window does not show,
    which the reply explains beside it (:func:`window_copy_notes`).

    With ``entries``, where they differ is listed too, up to that many entries
    from each side, and the rest are counted, with a ``hint`` naming the call
    that reads them (``LTSPICE_DIFFERENCE_ENTRIES``).
    """
    difference = compared.difference
    lacked = {"not_in_window": lines_of(compared.not_in_window)}
    if difference is None:
        return {"differs_from_file": False, **lacked}
    said: dict[str, Any] = {
        "differs_from_file": True,
        "difference": difference.summary(),
        **lacked,
    }
    if entries:
        sides = (difference.only_in_window, difference.only_in_file)
        said["only_in_window"], said["only_in_file"] = (list(side[:entries]) for side in sides)
        omitted = sum(max(0, len(side) - entries) for side in sides)
        if omitted:
            said["difference_omitted"] = omitted
            said["hint"] = difference_in_full(window="this pid")
    return said


def shown_copy(
    windows: OpenWindows, shown: Shown, path: Path, symbols: SymbolResolver, *, sheet: str
) -> tuple[dict[str, Any], list[str]]:
    """What a reply that showed the sheet ``path`` says of the copy its window
    holds: the fields of ``window_difference``, and the sentences beside them.
    ``sheet`` is as in :func:`open_window_call`. Reads files: call off the loop."""
    if shown.held is not None:
        compared = windows.compare(path.read_bytes(), shown.held, symbols, shown.earlier)
        notes = window_copy_notes(compared, sheet=sheet, sha256=sha256_from_open_in_ltspice(sheet))
        return window_difference(compared), notes
    # The window opened the file for this call.
    copy = shown.copy
    fields: dict[str, Any] = {"not_in_window": lines_of(copy.lacks)}
    if shown.closed is not None and copy.not_known is None:
        fields["differs_from_file"] = False
    # Only a copy that was closed for it can be one the user deleted a wire from.
    return fields, read_back_notes(copy, opened=shown.closed is None)


# A sheet finding as edit_schematic's preexisting view publishes it
# (``schematic_edit.finding_row``). ``message`` is always present and stands
# alone; the other keys depend on ``kind``. The kinds are the rules of the
# registry in ``lib/sheet_findings.py``, so producer and schema cannot fall
# out of step.
VALIDATION_WARNING_KINDS: tuple[str, ...] = tuple(SHEET_RULES)

RULES_RUN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "The sheet rules that ran, each with how many findings it had, zero "
        "included: a rule that found nothing is told from one that did not run."
    ),
    "additionalProperties": {"type": "integer"},
}

VALIDATION_WARNINGS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(VALIDATION_WARNING_KINDS)},
            "message": {"type": "string"},
            "ref": {"type": "string"},
            "refs": {
                "type": "array",
                "items": {"type": "string"},
                CUT: NEVER,
                "description": "Every part the finding names, when it names more than one.",
            },
            "pin": {"type": "string", "description": "The pin the finding names, as part.pin."},
            "label": {"type": "string"},
            "symbol": {"type": "string"},
            "net": {"type": "string"},
            "text": {"type": "string"},
            "x": {"type": "integer"},
            "y": {"type": "integer"},
            "points": {
                "type": "array",
                CUT: NEVER,
                "items": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                },
                "description": "Every point the finding names, when x and y are only the first.",
            },
            "from": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            },
            "to": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            },
            "count": {
                "type": "integer",
                "description": (
                    "How many copies are at one place; for a finding gathered beside "
                    "parts with no usable symbol, how many places it names."
                ),
            },
            "unknown_pins": {
                "type": "array",
                "items": {"type": "string"},
                CUT: NEVER,
                "description": (
                    "The parts with no usable symbol whose unknown pins any of the "
                    "finding's places may be on; its places are gathered into this one finding."
                ),
            },
            "pins": {
                "type": "array",
                "items": {"type": "string"},
                CUT: NEVER,
                "description": "The pins the finding names, each as part.pin.",
            },
            "labels": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
            "problem": {
                "type": "string",
                "description": "unresolved_symbol: what is wrong with the symbol file found.",
            },
            "searched": {
                "type": "array",
                "items": {"type": "string"},
                CUT: NEVER,
                "description": "unresolved_symbol: every folder searched for a symbol not found.",
            },
            "not_known": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                CUT: NEVER,
                "description": "floating_pin: each pin whose node is not known, with why.",
            },
            "nodes": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                CUT: NEVER,
                "description": "a_device_open_pins: each pin with the node LTspice writes it as.",
            },
        },
        "required": ["kind", "message"],
    },
}

# Structured .MEAS parse errors surfaced from extract_log_diagnostics.
# Each entry is the offending directive plus an optional fix suggestion
# pulled from the spice_validator blocklist.
MEAS_ERRORS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "directive": {"type": "string"},
            "raw_block": {"type": "string"},
            "suggestion": {"type": ["string", "null"]},
        },
    },
}

# What the simulator said about a run (``lib/log_conditions.py``): one entry per
# condition, the first occurrence as written. The run rows of run_experiments
# and jobs and the summary recipe carry the same two fields.
RUN_DIAGNOSTICS_SCHEMA: dict[str, Any] = {
    "type": "array",
    # One entry is one condition on one channel: leaving one out would hide
    # something the simulator said.
    CUT: NEVER,
    "description": (
        "What the simulator said about the run, one entry per condition and channel: 'code' is "
        "the server's name for it, 'severity' the strongest word the simulator wrote on "
        "it, 'first_text' the first occurrence as written, 'count' how often. A line "
        "the server does not recognise is counted under 'unclassified'. The run's "
        "'log' and the summary recipe hold the rest."
    ),
    "items": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "count": {"type": "integer", "minimum": 1},
            "first_text": {"type": "string"},
            "channel": {"type": "string", "enum": ["log", "console"]},
            "severity": {"type": "string"},
        },
        "required": ["code", "count", "first_text", "channel"],
        "additionalProperties": False,
    },
}
DIAGNOSTICS_COVERAGE_SCHEMA: dict[str, Any] = {
    "type": "string",
    "enum": list(LOG_COVERAGE),
    "description": (
        "Present only when 'diagnostics' is not the reading of the run's own "
        "simulator and build: "
        + "; ".join(f"{key}: {text}" for key, text in LOG_COVERAGE.items())
        + "."
    ),
}

# Surfaced result observations — see lib/result_observations.py. A surfacing
# layer: facts lifted into view for the consuming agent to judge, never a trust
# verdict. ``severity`` is present only on ``relay`` items (the simulator's own
# classification); ``value``/``reconciliation``/``coverage`` items omit it. A
# read by job repeats a run's own observations
# (``result_observations.READ_BY_JOB``), so ``execution`` is one kind it holds:
# ``raw_names_disagree`` is the run's. ``provenance`` says whose log a fact
# came from (``log_of_another_run``).
OBSERVATIONS_SCHEMA: dict[str, Any] = {
    "type": "array",
    CUT: NEVER,
    "items": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "kind": {
                "type": "string",
                "enum": [
                    "relay",
                    "reconciliation",
                    "value",
                    "coverage",
                    "execution",
                    "provenance",
                ],
            },
            "detail": {"type": "string"},
            "severity": {"type": "string"},
            "evidence": {"type": "object"},
        },
        "required": ["code", "kind", "detail"],
    },
}

#: The steps of a measurement whose printed value is not established as its
#: result, from 0, and why (``log_parser.answered_measurements``).
NOT_ESTABLISHED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {"type": "integer"}, CUT: NEVER},
        "reason": {"type": "string"},
    },
    "required": ["steps", "reason"],
}

#: Why a measurement's printed value is null where the log printed other than
#: a finite number (``log_parser.parse_measurements``): the line, the reason
#: quoting what was printed, and the steps it concerns where not every step.
UNREADABLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "line": {"type": ["string", "null"]},
        "reason": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "integer"}, CUT: NEVER},
    },
    "required": ["reason"],
}

#: A value the log printed once for a run of several steps
#: (``log_parser.answered_measurements``).
PRINTED_ONCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "step_count": {"type": "integer"},
        "step": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["step_count", "reason"],
    "description": (
        "The log printed this value once for a run of several steps (a stepped "
        ".op): how many steps the run had, the step, from 0, whose value it is "
        "where a recording establishes it, and how to read the other steps' "
        "values, which are not in the log."
    ),
}

#: The angles of a measurement's complex results, one per step
#: (``log_parser.parse_measurements`` decides which are complex).
ANGLE_DEG_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": ["number", "null"]},
    CUT: NEVER,
    "description": (
        "Present when a result was complex (an AC .meas of a phasor): its angle in "
        "degrees, one per step, null at a step whose result is real. The value "
        "beside an angle is the magnitude."
    ),
}

#: One measurement's statistics in a measurements row
#: (``signal_analysis.compute_measurement_stats``). Its counts of the steps
#: with no number are by the reasons the log decoder gives
#: (``log_types.NO_NUMBER_REASONS``), from which ``no_number`` is built.
MEASUREMENT_STATS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "total_count": {
            "type": "integer",
            "description": (
                "Steps read: valid_count plus failure_count plus every count in no_number."
            ),
        },
        "valid_count": {
            "type": "integer",
            "description": "Steps with a number; the statistics are over these.",
        },
        "failure_count": {
            "type": "integer",
            "description": next(r.counted for r in NO_NUMBER_REASONS if r.field == FAILED),
        },
        "no_number": {
            "type": "object",
            "description": (
                "The other steps with no number, counted under the name of the row "
                "field that gives their reason."
            ),
            "properties": {
                **{
                    reason.field: {"type": "integer", "description": reason.counted}
                    for reason in NO_NUMBER_REASONS
                    if reason.field != FAILED
                },
                NO_REASON_GIVEN: {
                    "type": "integer",
                    "description": "Steps with no number for which no reason was given.",
                },
            },
            "additionalProperties": False,
        },
        "angle_deg": ANGLE_DEG_SCHEMA,
    },
}

# Parsed .MEAS results, keyed by measurement name. Each entry names the field
# holding its result in ``answer`` (``log_parser.measurement_answer``): a WHEN
# with no FIND printed on its own line prints the level it searched for, which
# ``values`` holds, and the crossing, which ``at`` holds; any other entry's
# result is in ``values``.
MEASUREMENTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {"type": ["number", "null"]},
                "description": (
                    "Per-.step value(s) printed after '='. The result unless "
                    "'answer' is 'at', where it is the level a WHEN searched for."
                ),
            },
            # Scalar when the bound is constant across .step iterations; list
            # (one entry per step) when it varies (e.g. TRIG/TARG marker times).
            "range_from": {
                "type": ["number", "array", "null"],
                "items": {"type": ["number", "null"]},
            },
            "range_to": {
                "type": ["number", "array", "null"],
                "items": {"type": ["number", "null"]},
            },
            "at": {
                "type": ["number", "array", "null"],
                "items": {"type": ["number", "null"]},
                "description": (
                    "The point printed after AT: a WHEN's crossing time (.tran) or "
                    "frequency (.ac), which is its result where 'answer' is 'at', "
                    "or the point a FIND, DERIV or MAX read at."
                ),
            },
            "angle_deg": ANGLE_DEG_SCHEMA,
            "answer": {
                "type": "string",
                "enum": ["value", "at"],
                "description": (
                    "The field holding the result: 'at' for a WHEN with no FIND "
                    "printed on its own line, 'value' (the 'values' list) otherwise."
                ),
            },
            "answer_unknown": {
                "type": "string",
                "description": (
                    "Why the field holding the result is not known, in place of "
                    "'answer'; read neither field as the result."
                ),
            },
            "not_established": {
                **NOT_ESTABLISHED_SCHEMA,
                "description": (
                    "The steps, from 0, whose printed value is not established as "
                    "the result, and why: LTspice XVII prints 0 in a stepped "
                    "table for a step whose measurement failed. Their 'values' "
                    "are null."
                ),
            },
            "unreadable": {
                **UNREADABLE_SCHEMA,
                "description": (
                    "Present when the log printed something other than a finite "
                    "number for this value, such as a WHEN threshold written as a "
                    "parameter or an expression, or a gain margin of infdB: 'values' "
                    "is null, 'line' is the log line, 'reason' quotes what was "
                    "printed, and 'steps' names the steps it concerns where not "
                    "every step. Only this entry fails."
                ),
            },
            "printed_once": PRINTED_ONCE_SCHEMA,
        },
        "required": ["values"],
    },
}


# ---------------------------------------------------------------------------
# The shared response envelope
#
# Every consolidated tool's payload carries these five keys, and they mean the
# same thing on all of them. Defined once here so agreement is a property of
# the construction rather than of a test that compares six hand-written
# schemas.
# ---------------------------------------------------------------------------

#: The ratified call-level outcome vocabulary, in escalating order.
CONTRACT_OUTCOMES: tuple[str, ...] = ("complete", "partial", "failed", "in_progress")

CallOutcome = Literal["complete", "partial", "failed", "in_progress"]


class Envelope(TypedDict, total=False):
    """The five keys shared by every consolidated tool's payload.

    ``outcome`` — the call-level verdict, from ``CONTRACT_OUTCOMES``, decided
    by ``outcome_of``.

    ``failures`` — what did not work. One channel, but deliberately NOT one row
    shape: a verify failure names the stage that failed, and a receipt failure
    names the case that failed. Each tool declares its own row schema; what is
    shared is that the channel exists, is an array, and is separate from the
    two below.

    ``observations`` — is the data trustworthy: relayed simulator errors,
    coverage gaps, provenance facts. Structured on the tools that have a
    structured vocabulary (``OBSERVATIONS_SCHEMA``), free text on the rest.

    ``warnings`` — did this measurement assume something: a clamped window, an
    unparseable deck diffed as empty. Free text, always actionable.

    ``hint`` — the one next step, carried in the data like everything else a
    caller acts on.

    ``observations`` and ``warnings`` are never merged; see the
    surface-don't-judge rules in ``lib/result_observations.py``.
    """

    outcome: CallOutcome
    failures: list[Any]
    observations: list[Any]
    warnings: list[str]
    hint: str


#: The envelope's keys, in declaration order. Derived from the type so the
#: contract battery reads one declaration instead of restating the list.
ENVELOPE_KEYS: tuple[str, ...] = tuple(Envelope.__annotations__)

#: The three fact channels, which stay separate on every tool that has them.
ENVELOPE_CHANNELS: tuple[str, ...] = ("failures", "observations", "warnings")


# ---------------------------------------------------------------------------
# The fields a reply always carries
#
# Every reply leaves out the fields that say nothing (lib/reply_fields.py): an
# empty list or object, a null, a false flag, a sub-answer the overall answer
# gives. A field is kept anyway only when its empty, null or false value is
# itself the answer. Each tool lists those fields here, with the reason, and
# the list is the whole exemption: no handler leaves a field out, or keeps one,
# on its own. A key is kept wherever it appears in that tool's reply.
# ---------------------------------------------------------------------------

_OUTCOME: dict[str, Kept] = {
    "outcome": Kept("The call's verdict, on every envelope reply; never empty."),
}

_FINDING_OK: dict[str, Kept] = {
    "ok": Kept(
        "A verdict: false is what a finding, a check stage or a query reports, "
        "and its evidence or error says why."
    ),
}

_COMPARISON: dict[str, Kept] = {
    "equivalent": Kept(
        "The comparison's verdict: false is a mismatch and null is no verdict "
        "(a deck that could not be read), which an absent field could not tell apart."
    ),
    "structurally_equivalent": Kept(
        "The wiring-only verdict, kept beside an equivalent that is false or null "
        "so the caller sees which part held; left out beside equivalent: true, "
        "which gives it."
    ),
    "directives_equivalent": Kept(
        "The directives-only verdict, kept beside an equivalent that is false or "
        "null so the caller sees which part held; left out beside equivalent: "
        "true, which gives it."
    ),
}

_SHOWN: dict[str, Kept] = {
    "shown": Kept(
        "Whether LTspice shows what was asked: false is the news, and the reason "
        "beside it says why."
    ),
}

_MEASURED: dict[str, Kept] = {
    "value": Kept(
        "A recipe's measured value is data, kept as the recipe returns it: a null is "
        "a quantity with no number, which reductions and specs count in "
        "no_value_count, and a false is a measured fact, such as exact_match: false "
        "for a query point moved to the nearest sample.",
        data=True,
    ),
}

_RECEIPT: dict[str, Kept] = {
    **_OUTCOME,
    **_FINDING_OK,
    **_MEASURED,
    "staged": Kept(
        "An input reference that was not copied into the job: the run read it in "
        "place, or the circuit failed; its reason says which."
    ),
}

#: Per tool, the fields its replies keep even when empty, null or false.
ALWAYS_PRESENT: dict[str, dict[str, Kept]] = {
    "run_experiments": dict(_RECEIPT),
    "jobs": {
        **_RECEIPT,
        "exists": Kept("A listed circuit whose file is gone: false is the news."),
        "resumed": Kept(
            "A resume's answer: false is a resume that selected nothing to run, "
            "and the hint says what to read instead."
        ),
    },
    "analyze_results": {**_OUTCOME, **_MEASURED},
    "inspect": {
        **_OUTCOME,
        **_FINDING_OK,
        "available": Kept(
            "Whether a simulator, or the LTspice window sync, can be used here: "
            "false is the news, with its remediation or reason."
        ),
        "selectable": Kept(
            "Whether run_experiments may name a detected simulator: false comes with "
            "the refusal. Left out beside available: false, which gives it."
        ),
        "exporter_available": Kept("False: no LTspice, so no .asc can be exported or run."),
        "png": Kept("False: verify_circuit cannot draw a PNG here; missing and remedy say why."),
        "persist_jobs": Kept("False: job records are not kept on disk ([state] persist_jobs)."),
        "in_sandbox": Kept("False: a sandbox is set and this open document is outside it."),
        "instance": Kept(
            "A hierarchy row's instance path: [] is the top level, which names "
            "the row as any other path does."
        ),
        "reply": Kept(
            "A 'page' entry's page, sent as its own tool sends it: the fields that "
            "say nothing were left out under that tool's rule, which keeps fields "
            "this one would drop, such as a measured exact_match: false.",
            data=True,
        ),
        "allowed_paths": Kept(
            "The sandbox, null when none is set: asked for by name with "
            "fields=['allowed_paths'] after a config edit, where an absent key "
            "would leave the question unanswered."
        ),
    },
    "edit_schematic": {**_OUTCOME, **_FINDING_OK, **_COMPARISON, **_SHOWN},
    "verify_circuit": {
        **_OUTCOME,
        **_FINDING_OK,
        **_COMPARISON,
        **_SHOWN,
        "diff_vs_prior": Kept(
            "An export's delta from the previous one: empty is the answer that "
            "nothing changed, where an absent field means there was no previous "
            "export to compare with."
        ),
    },
    "plot_waveform": {
        **_SHOWN,
        "tied": Kept(
            "Whether the plot is tied to its sheet: false means clicking a net there "
            "does not plot it, and note says why."
        ),
    },
    "run_code": {
        "status": Kept("The snippet's outcome (ok, error, timeout, busy, reset); never empty."),
    },
}

#: Every tool's kept fields together: what a reply built outside any tool's
#: call keeps, so a field kept by any tool is never lost there.
ALL_KEPT: dict[str, Kept] = {
    name: kept for fields in ALWAYS_PRESENT.values() for name, kept in fields.items()
}
keep_when_no_tool_replies(ALL_KEPT)

_Sent = TypeVar("_Sent")


def as_sent(value: _Sent, tool: str) -> _Sent:
    """``value`` as ``tool``'s reply sends it: without the fields that say
    nothing. The Python API's results are passed through it, so they keep the
    tool's shape."""
    return omit_silent(value, ALWAYS_PRESENT[tool])


#: The tool whose replies are being built (:func:`replying_as`).
_REPLYING_TOOL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "replying_tool", default=None
)


@contextlib.contextmanager
def replying_as(tool: str) -> Iterator[None]:
    """Build the replies inside as ``tool``'s, keeping that tool's fields and
    stating the call's 8-bit readings (:func:`reply_payload`)."""
    token = _REPLYING_TOOL.set(tool)
    try:
        with replying_with(ALWAYS_PRESENT[tool]):
            yield
    finally:
        _REPLYING_TOOL.reset(token)


def first_seen(values: list[Any]) -> tuple[list[Any], list[Any]]:
    """``values`` without repeats, in first-seen order, and the repeats dropped."""
    seen: set[Any] = set()
    kept: list[Any] = []
    repeats: list[Any] = []
    for value in values:
        (repeats if value in seen else kept).append(value)
        seen.add(value)
    return kept, repeats


class NotedModel(StrictModel):
    """A request model that normalizes what it was given and keeps a note saying so.

    The notes ride beside the fields, so a request identity built from the
    fields names the normalized request while the response can still say what
    changed. :meth:`argument_notes` gathers a model's notes and those of every
    nested ``NotedModel`` under its field path.
    """

    _notes: list[str] = PrivateAttr(default_factory=list)

    def keep_first(self, name: str) -> None:
        """Drop repeated entries from list field ``name``, first-seen order kept, and note it."""
        kept, repeats = first_seen(getattr(self, name))
        if repeats:
            # Past validate_assignment, which would run the model's validators again.
            object.__setattr__(self, name, kept)
            listed = ", ".join(repr(value) for value in dict.fromkeys(repeats))
            self._notes.append(f"{name} repeated {listed}; each is read once.")

    def hold_to_cap(self, name: str, cap: float, unit: str = "") -> None:
        """Hold numeric field ``name`` at ``cap`` rather than refuse it, and note it.

        The rule of :func:`held_to_cap` (``lib/format.py``): a cap bounds one call's cost, so a
        larger value is served at the cap and said so. The model carries the
        held value, so whatever reads it serves what the note says. An unset
        (``None``) field is left alone.
        """
        value = getattr(self, name)
        if value is None:
            return
        held, note = held_to_cap(name, value, type(value)(cap), unit)
        if note is not None:
            # Past validate_assignment, which would run the model's validators again.
            object.__setattr__(self, name, held)
            self._notes.append(note)

    def argument_notes(self) -> list[str]:
        notes = list(self._notes)
        for name in type(self).model_fields:
            value = getattr(self, name)
            items = enumerate(value) if isinstance(value, list) else [(None, value)]
            for index, item in items:
                if isinstance(item, NotedModel):
                    path = name if index is None else f"{name}[{index}]"
                    notes.extend(f"{path}.{note}" for note in item.argument_notes())
        return notes


class CaseSelection(NotedModel):
    case_ids: list[str] = Field(
        min_length=1,
        description=(
            "Read only these cases, addressed by the stable case_id a "
            "run_experiments receipt reports. Experiment jobs only."
        ),
    )

    @model_validator(mode="after")
    def _unique_cases(self) -> "CaseSelection":
        self.keep_first("case_ids")
        return self


#: Which runs of a job a source reads: ``"all"``, a list of run indices, or
#: ``{case_ids: [...]}``. ``services.select_cases`` reads it.
RunsSelection = Literal["all"] | list[int] | CaseSelection


def check_runs(model: NotedModel, name: str = "runs") -> None:
    """Refuse a list of runs that names none or a negative index, and read a
    repeated index once (noted), for a model's ``RunsSelection`` field."""
    runs = getattr(model, name)
    if isinstance(runs, list):
        if not runs:
            raise ValueError("runs must be 'all' or a non-empty list")
        if any(index < 0 for index in runs):
            raise ValueError("run indices must be non-negative integers")
        model.keep_first(name)


def outcome_of(
    failures: Any,
    *,
    partial: bool = False,
    in_progress: bool = False,
    delivered: bool = True,
) -> CallOutcome:
    """The one call-level outcome rule.

    ``failures`` is anything truthy-when-non-empty (a list, a count, a bool).

    * ``in_progress`` — the work has not reached a terminal state, so nothing
      else is decided yet. It outranks every other signal.
    * ``failed`` — something failed AND nothing came back with it. Pass
      ``delivered=False`` from a surface where a failure means the whole call
      produced nothing; the default is the read/batch case, where a failed item
      sits beside items that answered.
    * ``partial`` — something failed, or the caller-visible shortfall in
      ``partial`` was recorded, but results came back too.
    * ``complete`` — nothing failed and nothing fell short.

    The shortfalls each tool counts as ``partial`` are its own — a finding of
    error severity, a comparison mismatch, a truncated page, a run that never
    produced — so they arrive as one already-decided flag rather than as a
    growing pile of tool-specific branches in here.
    """
    if in_progress:
        return "in_progress"
    has_failures = bool(failures)
    if has_failures and not delivered:
        return "failed"
    if has_failures or partial:
        return "partial"
    return "complete"


def comparison_mismatch(comparison: Mapping[str, Any] | None) -> bool:
    """Anything short of a positive match — a real difference OR no verdict at all.

    Deliberately not ``not equivalent``: only ``True`` is a clean result, so a null
    verdict (the compared side could not be exported or parsed) keeps the outcome
    off ``complete`` instead of falling through it. Shared, because
    ``verify_circuit`` and ``edit_schematic`` both compare against a reference and
    a caller cannot be told the same mismatch is a shortfall on one and a clean
    result on the other. ``None`` means no comparison was asked for, which is no
    shortfall.
    """
    if comparison is None:
        return False
    return comparison.get("equivalent") is not True


def outcome_schema(*outcomes: str) -> dict[str, Any]:
    """The ``outcome`` property, restricted to the outcomes a tool can reach.

    A read that cannot fail the whole call never returns ``failed``, and a tool
    with no durable job never returns ``in_progress``; declaring the values a
    tool can actually produce is what makes the enum worth reading. Every value
    must come from ``CONTRACT_OUTCOMES``.
    """
    chosen = outcomes or CONTRACT_OUTCOMES
    stray = [value for value in chosen if value not in CONTRACT_OUTCOMES]
    if stray:
        raise ValueError(f"outcome(s) {stray} are not in the ratified vocabulary")
    return {"type": "string", "enum": list(chosen)}


OUTCOME_SCHEMA: dict[str, Any] = outcome_schema()

#: The ``error`` object an envelope carries when the call failed: the shared
#: convention ``docs/design/mcp_surface.md`` gives every enveloped tool
#: (section 2, "Envelope"), declared once so the tools that report it cannot
#: drift apart.
ENVELOPE_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "message": {"type": "string"},
        "stage": {"type": "string"},
        "retryable": {"type": "boolean"},
        "commit_state": {
            "type": "string",
            "enum": ["not_started", "committed", "unknown"],
        },
        "item_id": {"type": "string"},
    },
    "required": ["code", "message", "stage", "retryable", "commit_state"],
}


def failures_schema(row: dict[str, Any]) -> dict[str, Any]:
    """The ``failures`` channel over one tool's failure-row shape."""
    return {"type": "array", "items": row, CUT: NEVER}


# One lint/check finding, wherever findings are reported. ``at`` locates it as
# precisely as the checked artifact allows: a netlist has a file and a line, a
# schematic also has coordinates, and only ``file`` is guaranteed.
FINDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rule_id": {"type": "string"},
        "severity": {"type": "string"},
        "ok": {"type": "boolean"},
        "evidence": {},
        "at": {
            "type": "object",
            "properties": {
                "file": {"type": "string"},
                "line": {"type": "integer"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
            },
            "required": ["file"],
        },
        "subject": {"type": "string"},
    },
    "required": ["rule_id", "severity", "ok", "evidence", "at", "subject"],
}

#: How a list of findings is cut: whole findings, from the end. Their fields
#: do not name one finding (one rule can report one subject at one place more
#: than once), so a finding is named by its place in the list.
FINDING_LIST_CUT: str = ITEMS

#: The keys every page of ``edit_schematic``'s views declares: its next page
#: is read with its own ``view_cursors``, named on the page.
PAGE_REQUIRED: list[str] = ["items", "total", "returned", "truncated", "next_cursor"]

#: The keys every page of a tool on the presenter declares
#: (``lib/pagination.page_of`` builds them): what a reply holds of a cut list
#: is said by its cut entry, and the page call reads on.
CUT_PAGE_REQUIRED: list[str] = ["items", "total", "returned"]


def page_schema(
    items: dict[str, Any] | None = None,
    *,
    with_cursor: bool = True,
    **extra_properties: dict[str, Any],
) -> dict[str, Any]:
    """The offset-page object: the shared keys plus a tool's own additions.

    ``items`` overrides the item-array schema (a tool with a narrower row
    passes its own fragment). ``extra_properties`` are declared but not
    required, so a reader of any page can rely on the shared keys without
    knowing which tool produced it. ``with_cursor`` False is the page of a
    tool on the presenter (:data:`CUT_PAGE_REQUIRED`); True, the page of an
    ``edit_schematic`` view, which says whether it was cut and gives its next
    view cursor.
    """
    properties: dict[str, Any] = {
        "items": items
        if items is not None
        else {"type": "array", "items": {"type": "object"}, CUT: ITEMS},
        "total": {"type": "integer"},
        "returned": {"type": "integer"},
    }
    if with_cursor:
        properties["truncated"] = {"type": "boolean"}
    properties.update(extra_properties)
    if with_cursor:
        properties["next_cursor"] = {"type": ["string", "null"]}
    return {
        "type": "object",
        "properties": properties,
        "required": list(PAGE_REQUIRED if with_cursor else CUT_PAGE_REQUIRED),
    }


# ---------------------------------------------------------------------------
# Shared argument models
#
# "Compare this against that netlist" is the same request wherever it is asked,
# so both tools that ask it take the same model. A tool that can do more than
# the shared model describes SUBCLASSES it (verify's compare also chooses
# between the two comparison modes) rather than growing a parallel spelling, so
# every field on the base means the same thing on every tool and a field a tool
# cannot honour is not advertised there at all.
#
# ``RenderPolicy`` is the base for the same reason even though verify_circuit is
# the only tool that draws today: it is the half of a render policy any renderer
# here can honour, and ``api/types.py`` exports it under that name.
# ---------------------------------------------------------------------------


#: The largest render scale drawn; a larger scale is drawn at it, not refused.
RENDER_SCALE_CAP = 4.0


class RenderPolicy(NotedModel):
    """How to draw a schematic: the choices any renderer here can honour."""

    format: Literal["png", "svg"] = Field(
        default="png",
        description=(
            "PNG (lossless, what a model looks at); where no rasterizer loads, as "
            "inspect capabilities reports, the render degrades to SVG and says why."
        ),
    )
    scale: float = Field(
        default=DEFAULT_SCALE,
        ge=0.5,
        description=(
            f"Render scale, held to {RENDER_SCALE_CAP:g}. Image token cost tracks "
            "pixel area, so halving the scale costs about a quarter as much."
        ),
    )
    max_pixels: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Cap the rendered pixel area. A PNG larger than this is re-rendered at "
            "a reduced scale that fits, and 'downscaled' is set. Bounds inline cost."
        ),
    )

    @model_validator(mode="after")
    def _hold_scale(self) -> "RenderPolicy":
        self.hold_to_cap("scale", RENDER_SCALE_CAP)
        return self


class CompareSpec(StrictModel):
    """What to compare a circuit against, and how closely."""

    reference: str = Field(
        description=(
            "A netlist or .asc path, or netlist text (anything with a newline). "
            "An .asc is compared as its LTspice export."
        ),
    )
    anchors: list[str] | None = Field(
        default=None,
        description=(
            "Named nets that must map by name between the reference and this "
            "circuit — ports, rails, outputs. A design that is isomorphic but "
            "puts 'vout' in the wrong place fails on these. Ground is implicit."
        ),
    )
    rtol: float = Field(
        default=SAME_VALUE_RTOL,
        description="Relative tolerance when comparing numeric values and parameters.",
    )


def render_spellings(policy: type[RenderPolicy]) -> str:
    """The refusal text for a bad ``render`` argument, listing what does work.

    Read off the policy's own fields — names, and for a closed choice its
    values — so a tool that adds a field (or has fewer) cannot advertise a
    spelling its model would reject, and a renamed value cannot leave the
    refusal naming the old one.
    """
    parts: list[str] = []
    for name in sorted(policy.model_fields):
        annotation = policy.model_fields[name].annotation
        choices = get_args(annotation) if get_origin(annotation) is Literal else ()
        parts.append(f"{name} {'|'.join(repr(c) for c in choices)}" if choices else name)
    return (
        "render takes true (draw with the default policy), false or omitted (do "
        f"not draw), or an object with any of: {', '.join(parts)}"
    )


def coerce_render_policy(value: Any, *, policy: type[RenderPolicy]) -> Any:
    """Accept the bare-boolean spellings of "just draw it" / "do not draw".

    Bind it into a tool's ``render`` field with ``BeforeValidator`` and a
    ``json_schema_input_type`` naming that tool's policy class; see the
    ``RenderArgument`` alias in verify.py. ``policy`` is required because the
    refusal text is read off it, and a default would let a tool advertise the
    base model's spellings while validating against its own.

    ``render=True`` is what a caller reaches for first, and rejecting it used to
    name the policy class — a type the message gave no way to reach — instead of
    the keys and values that actually work. The boolean is coerced here so the
    policy object stays the single source of truth for the defaults, and the
    refusal for anything else enumerates the accepted spellings inline.
    """
    if value is True:
        return {}
    if value is False:
        return None
    if value is None or isinstance(value, (Mapping, RenderPolicy)):
        return value
    raise ValueError(render_spellings(policy))


# The behaviour hints a client shows a person before it approves a call. Each
# constant names what the four flags MEAN together, so a tool declares the
# claim it is making rather than four booleans a reader has to re-derive.

#: Reads and reports; changes nothing, and the same call answers the same way.
RO_ANNOTATIONS = types.ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

#: Starts new work, leaving new artifacts beside whatever was already there.
#: Calling it again does the work again rather than returning the first answer,
#: and it reaches a simulator and a filesystem outside the server's own state.
NEW_WORK_ANNOTATIONS = types.ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)

#: Changes something that is already there — a running job, an exported file —
#: within the paths and records this server owns. Repeating the call settles on
#: the same state instead of changing more.
REPEATABLE_CHANGE_ANNOTATIONS = types.ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)


@dataclass(frozen=True)
class RegisteredTool:
    """Tool registration metadata used by the dispatch layer."""

    definition: types.Tool
    handler: Callable
    input_model: type[ToolInput] | None
    gate: str | None = None
    """The ``ServerConfig`` field that must be true for a session to serve the
    tool, or None for a tool every session serves. The one declaration the
    served surface, the reference table, the capabilities report and the
    instructions all derive from."""


def state_reading(payload: dict[str, Any], tool: str) -> dict[str, Any]:
    """``payload``, a reply of ``tool``, with what the call says of how it read
    in its ``observations``, each once: the statement of the call's 8-bit
    readings (``encoding.eight_bit_statement``), and that the status of each
    job whose record the call could not read is the last one read
    (``job_registry.unread_record_observations``).

    The one place a reply states either, whichever reader read the file or
    resolved the job and whether a tool call or the Python API asked: a string
    where the tool's observations are strings, else an observation (of kind
    ``provenance`` for the reading). A tool whose replies carry no
    observations states none; a statement the reply already carries
    (``edit_schematic`` places its own reading) is not repeated.
    """
    schema = registry.output_schema_of(tool)
    observations = ((schema or {}).get("properties") or {}).get("observations")
    if observations is None:
        return payload
    as_text = (observations.get("items") or {}).get("type") == "string"
    kept = list(payload.get("observations") or [])
    said = [note if isinstance(note, str) else str(note.get("detail")) for note in kept]
    statements: list[dict[str, Any]] = list(unread_record_observations())
    if (reading := eight_bit_statement()) is not None:
        statements.insert(0, reading_observation(reading))
    added = [
        note["detail"] if as_text else note
        for note in statements
        if not any(note["detail"] in text for text in said)
    ]
    if not added:
        return payload
    return {**payload, "observations": [*kept, *added]}


def call_statement() -> str | None:
    """What a refusal of the current call ends with (``errors.state_reading_on``):
    the observations :func:`state_reading` adds to its reply, as words."""
    parts = [part for part in (eight_bit_statement(), unread_record_statement()) if part]
    return " ".join(parts) if parts else None


def _declare_reply_schema(
    schema: dict[str, Any], kept: Mapping[str, Kept] | None = None
) -> dict[str, Any]:
    """Declare the ``warnings`` key any payload can grow, and mark optional
    every property a reply may leave out.

    A reply leaves out the fields that say nothing (:func:`reply_payload`), so
    a property that can be empty, null or false is not required unless the
    tool keeps it (``kept``, its ``ALWAYS_PRESENT`` entry; every tool's
    together for a handler that declares a schema of its own). Relaxed here,
    at the schema choke point, so no schema can require a field its replies
    leave out.

    ``sanitize_payload`` injects a top-level ``warnings`` list into ANY
    tool's payload the moment a float in it is non-finite — reachable
    through raw waveform samples on a diverged run. A schema that closes
    itself with ``additionalProperties: false`` and does not declare the key
    therefore rejects its own response exactly when a run went wrong, and a
    strict client rejects the whole ``tools/list`` over one such schema,
    disabling every tool on the server.

    Declared here because this is the schema choke point, mirroring the
    response choke point that adds the key: per-tool declarations put the
    two in different places and let each new tool omit it silently. Both
    schema entry points pass through it: ``@registry.tool`` and
    ``declare_output_schema``.

    Edits the schema in place and returns it, so a module's exported
    ``*_OUTPUT_SCHEMA`` constant IS the schema clients are served — a copy
    would leave the two able to disagree, which is the drift this exists to
    remove. A schema that already declares ``warnings`` is left alone.
    """
    properties = schema.setdefault("properties", {})
    properties.setdefault("warnings", WARNINGS_SCHEMA)
    relax_required(schema, ALL_KEPT if kept is None else kept)
    return schema


def _stamp_output_schema(fn: Callable, schema: dict[str, Any]) -> None:
    """Stamp a handler's structuredContent contract onto the handler itself.

    The single choke point for the "contract belongs to the handler" rule:
    both ``@registry.tool`` and ``declare_output_schema`` stamp through here.
    Written via ``__dict__`` because a plain attribute assignment on a function
    is a pyright error, and ruff auto-rewrites ``setattr()`` back into one.
    """
    fn.__dict__["__output_schema__"] = schema


#: The top-level request fields that name the circuit a call operates on.
#: A circuit named only inside a nested field (an ``inspect`` query's ``path``)
#: is not the call's circuit.
_CIRCUIT_PATH_KEYS: tuple[str, ...] = ("path", "netlist")


async def notice_circuit(request: BaseModel, state: SessionState) -> None:
    """Note the circuit file a validated request names, once per session.

    Both entries of a call pass here after validating its arguments: the
    registry wrapper of a tool call (``ToolRegistry.tool``) and the Python
    API's automatic mode (``api._methods._through_auto_door``). A circuit
    named through both in one session is read and indexed once: the job load
    is claimed once per session (``JobRegistry._claim_circuit_load``) and the
    recent-index write once per circuit (``SessionState.note_recent_circuit``).
    ``run_experiments`` names its circuits only inside ``circuits[]``, so
    neither entry notices them; its handler records them itself.

    The circuit's persisted jobs are loaded, so a job the handler is about to
    read is present; the store read is offloaded and awaited. The
    recent-index write is a session background task, not awaited:
    ``recent.touch`` can poll a contended cross-process lock for up to 10 s,
    and bookkeeping must not gate the call on it. ``state.settled()`` waits
    for it. Best-effort: a path refused or not a circuit file is skipped, and
    the handler reports it.
    """
    raw = next(
        (
            value
            for value in (getattr(request, key, None) for key in _CIRCUIT_PATH_KEYS)
            if isinstance(value, str) and value.strip()
        ),
        None,
    )
    if raw is None:
        return
    try:
        resolved = state.resolve_path(raw)
    except (PathSecurityError, OSError):
        return
    if resolved.suffix.lower() not in CIRCUIT_EXTENSIONS:
        return
    await state.ensure_jobs_loaded_for_async(resolved)
    state.background.spawn(state.note_recent_circuit(resolved))


def refused_by_its_code(tool: str, result: types.CallToolResult) -> types.CallToolResult:
    """``result`` as ``errors.decided_reply`` decides it, the decision the
    Python API makes too: refused exactly when its reply carries a call-level
    error code, for a tool of ``errors.ENVELOPED_OPERATIONS``, and a result
    marked an error with no code is replaced by an ``internal_error``
    refusal. A per-item failure, a dry run that reports a failing op and a
    check that did not run carry no call-level code, so they stay answers."""
    reply, refused = decided_reply(
        tool, result.structured_content, marked_error=bool(result.is_error)
    )
    if reply is not result.structured_content:
        return types.CallToolResult(content=[], structured_content=reply, is_error=refused)
    if bool(result.is_error) == refused:
        return result
    return result.model_copy(update={"is_error": refused})


class ToolRegistry:
    """Registry for tool definitions and handlers."""

    def __init__(self) -> None:
        self._registered: list[RegisteredTool] = []

    def tool(
        self,
        *,
        name: str,
        title: str,
        description: str,
        input_model: type[ToolInput] | None,
        annotations: types.ToolAnnotations,
        output_schema: dict[str, Any] | None = None,
        output_model: type | None = None,
        meta: dict[str, Any] | None = None,
        gate: str | None = None,
    ) -> Callable[[Callable], Callable]:
        """Register a tool and derive its schema from the input model.

        ``gate`` names the ``ServerConfig`` boolean that must be true for a
        session to serve the tool at all (advertise it, dispatch it, list it
        in the reference table, name it in the instructions). A tool is
        registered whether or not its gate is open, so its contract is gated
        with the rest of the surface.

        ``title`` is the short human-readable label a client shows in place of
        the wire name — a few words, no punctuation, readable by someone who
        does not know the tool. The description stays the contract; this is
        only what a person sees in a list.

        ``output_model`` (a TypedDict) is preferred over ``output_schema``
        (a hand-written dict): the schema is generated once at registration
        time from the same type the lib already returns, so the two can't
        drift. Only one of the two should be supplied.

        ``meta`` populates the tool definition's ``_meta`` object (e.g.
        ``{"ui": {"resourceUri": ...}}`` to declare an MCP Apps UI resource).
        """
        if output_model is not None and output_schema is not None:
            raise ValueError(
                f"Tool {name!r}: supply either output_model or output_schema, not both"
            )

        def decorator(handler: Callable) -> Callable:
            if any(rt.definition.name == name for rt in self._registered):
                raise ValueError(f"Tool already registered: {name}")

            @wraps(handler)
            async def wrapped(arguments: Any, state: SessionState) -> types.CallToolResult:
                if input_model is not None and not isinstance(arguments, input_model):
                    arguments = input_model.model_validate(arguments or {})
                if isinstance(arguments, BaseModel):
                    # The call's event names the fields it set (observability).
                    note_request(arguments)
                    await notice_circuit(arguments, state)
                # Every reply built inside keeps this tool's fields
                # (ALWAYS_PRESENT), whichever helper builds it, and states
                # once any circuit file the call read as 8-bit text and any
                # job whose status it read as last read.
                with (
                    pointers.collecting(),
                    replying_as(name),
                    recording_eight_bit_reads() as opened,
                    recording_unread_records() as unread_opened,
                ):
                    try:
                        result = await handler(arguments, state)
                    except LTSpiceMCPError as exc:
                        if opened or unread_opened:
                            state_reading_on(exc, call_statement())
                        raise
                    result = refused_by_its_code(name, result)
                    if not (opened or unread_opened) or not isinstance(
                        result.structured_content, dict
                    ):
                        return result
                    return result.model_copy(
                        update={
                            "structured_content": state_reading(result.structured_content, name)
                        }
                    )

            definition_kwargs: dict[str, Any] = {
                "name": name,
                "title": title,
                "description": description,
                "input_schema": (
                    build_input_schema(input_model)
                    if input_model is not None
                    else {"type": "object", "properties": {}, "additionalProperties": False}
                ),
                "annotations": annotations,
            }
            if name not in ALWAYS_PRESENT:
                raise ValueError(
                    f"Tool {name!r} has no entry in ALWAYS_PRESENT: list the fields its "
                    "replies keep when empty, null or false (an empty dict for none)"
                )
            schema = (
                schema_from_typeddict(output_model) if output_model is not None else output_schema
            )
            if schema is not None:
                definition_kwargs["output_schema"] = _declare_reply_schema(
                    schema, ALWAYS_PRESENT[name]
                )

            definition = types.Tool(**definition_kwargs)
            if meta is not None:
                # ``meta`` is the field name; serializes by alias to ``_meta``.
                definition.meta = meta

            # The structuredContent contract belongs to the handler, not to
            # its registration: stamp it on both the original handler (whose
            # code object is the emitting stack frame) and the returned
            # wrapper (the module-visible name), so the test suite's
            # conformance hook attributes emissions uniformly for registered
            # tools and unregistered adapters alike (see
            # declare_output_schema).
            if definition.output_schema is not None:
                _stamp_output_schema(handler, definition.output_schema)
                _stamp_output_schema(wrapped, definition.output_schema)

            self._registered.append(
                RegisteredTool(
                    definition=definition,
                    handler=wrapped,
                    input_model=input_model,
                    gate=gate,
                )
            )
            return wrapped

        return decorator

    def output_schema_of(self, name: str) -> dict[str, Any] | None:
        """The output schema a registered tool declares, or None if it has none."""
        for registered in self._registered:
            if registered.definition.name == name:
                return registered.definition.output_schema
        raise KeyError(name)

    def gate_of(self, name: str) -> str | None:
        """The config field gating a registered tool, or None if it has none."""
        for registered in self._registered:
            if registered.definition.name == name:
                return registered.gate
        raise KeyError(name)

    def field_owners(self) -> dict[str, tuple[str, ...]]:
        """Map each advertised top-level wire field to the tools that take it."""
        owners: dict[str, list[str]] = {}
        for registered in self._registered:
            properties = registered.definition.input_schema.get("properties", {})
            for field in properties:
                owners.setdefault(field, []).append(registered.definition.name)
        return {field: tuple(sorted(set(names))) for field, names in owners.items()}

    def get_tools(self) -> tuple[list[types.Tool], dict[str, RegisteredTool]]:
        """Return the advertised tool list and the dispatch map behind it."""
        tool_defs: list[types.Tool] = []
        tool_dispatch: dict[str, RegisteredTool] = {}
        for registered in self._registered:
            # The ADVERTISED definition is the registered one with its
            # outputSchema dropped, and nothing else changed. Every
            # description a model declares — the tool's own and each field's
            # — reaches the client verbatim, so reading the source tells you
            # exactly what a client is shown; the surface is kept small by
            # writing each description short, which the size pins in
            # tests/test_consolidated_contracts.py hold to. The outputSchema
            # is the one exception: it was the single largest schema block
            # (84% of `jobs`, -35% across the surface) and a response teaches
            # its own shape, so it stays on the registered definition — the
            # dispatch side, which the doc gates scan and the conformance hook
            # validates emissions against.
            definition = registered.definition.model_copy(update={"output_schema": None})
            tool_defs.append(definition)
            tool_dispatch[registered.definition.name] = registered
        if not tool_defs:
            # Zero tools would complete the MCP handshake while advertising
            # nothing — a working connection to an empty server, which every
            # client reads as "no capabilities" rather than "misconfigured".
            # Fail loudly instead.
            raise RuntimeError(
                "The tool registry resolved to zero tools — a module that "
                "registers one is no longer imported"
            )
        return tool_defs, tool_dispatch


def declare_output_schema(
    output_schema: dict[str, Any] | None = None,
    *,
    output_model: type | None = None,
) -> Callable[[Callable], Callable]:
    """Declare the structuredContent contract of an unregistered handler.

    ``@registry.tool`` stamps ``__output_schema__`` on the handler it
    registers; this decorator stamps the same attribute on an internal
    adapter — a de-registered tool handler that a consolidated tool delegates
    to. The test suite's conformance hook validates every structuredContent
    emission at the first stack frame carrying the attribute, so a delegated
    emission is checked against the ADAPTER's contract instead of falling
    through to the delegating tool's envelope. Re-exposing an adapter as an
    MCP tool is a decorator swap back to ``@registry.tool(...)``.

    Accepts either a hand-written schema dict or a TypedDict ``output_model``
    (mutually exclusive), resolved exactly as ``registry.tool`` resolves them,
    including the shared ``warnings``-key declaration.
    """
    if (output_schema is None) == (output_model is None):
        raise ValueError("supply exactly one of output_schema or output_model")
    schema = schema_from_typeddict(output_model) if output_model is not None else output_schema
    assert schema is not None
    resolved = _declare_reply_schema(schema)

    def decorator(handler: Callable) -> Callable:
        _stamp_output_schema(handler, resolved)
        return handler

    return decorator


registry = ToolRegistry()


class ResponseBudget(NamedTuple):
    """The budget one call's reply is presented to."""

    tokens: int | None


_AUTOMATIC_DOOR: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "automatic_door", default=False
)


@contextlib.contextmanager
def automatic_door() -> Iterator[None]:
    """Mark the handler calls inside as arriving through the API's automatic mode.

    Entered from inside the coroutine the API's event loop runs, so the flag lives in
    that one task's context: a co-resident MCP server sharing the process (and
    the same :class:`ServerConfig`) cannot see it, which a config field or a
    session attribute could not promise.
    """
    token = _AUTOMATIC_DOOR.set(True)
    try:
        yield
    finally:
        _AUTOMATIC_DOOR.reset(token)


def in_automatic_door() -> bool:
    """Whether this call arrived through the API's automatic mode, which
    returns every answer complete and in full."""
    return _AUTOMATIC_DOOR.get()


def resolve_response_budget(explicit: int | None, state: SessionState) -> ResponseBudget:
    """Resolve one call's budget: the caller's, else the server's default.

    An explicit budget is the caller's decision. Absent one, the server's
    ``[analysis] default_budget`` applies.

    The tools that advertise ``budget`` consult this, and so does a tool on the
    presenter that has none (:func:`reply_target`); ``0`` disables it and
    restores the fully undegraded default response.

    The API's automatic mode gets no default at all. That mode promises complete
    results and refuses ``budget`` outright, so a default target there would
    both contradict the promise and leave the caller no way to lift it — the
    reply's own route text would send them at the field the interface rejects.
    """
    if explicit is not None:
        return ResponseBudget(explicit)
    if _AUTOMATIC_DOOR.get():
        return ResponseBudget(None)
    default = state.config.default_budget
    if default <= 0:
        return ResponseBudget(None)
    return ResponseBudget(default)


# ---------------------------------------------------------------------------
# Simulation helpers — shared pre-checks
# ---------------------------------------------------------------------------


def require_simulator(state: SessionState) -> None:
    """Raise SimulationError if no simulator is available."""
    if state.default_simulator is None:
        raise SimulationError(no_simulator_message())


def resolve_run_simulator(requested: str | None, state: SessionState) -> type:
    """Resolve a run's ``execution.simulator`` to its simulator class, or fall
    back to the session default when ``requested`` is None.

    A family name (``"ltspice"``) is that family's detected executable; a
    selector (``"ltspice:xvii"``) is the named executable bound to it at
    startup, a class of its own. Shared by both routes into a run (a new
    submission and the replay lookup). Raises SimulationError if the request
    names neither, if no simulator is available at all (``require_simulator``),
    or if the resolved simulator's family is one this host cannot run
    (``family_refusal``) — a refusal here, before anything is staged, rather
    than a run handed paths the simulator cannot open.
    """
    if requested is not None:
        # A selector carries a ':' and a family name never does, so one lookup
        # through both tables cannot pick the wrong one.
        key = requested.lower()
        sim_cls = state.named_simulators.get(key) or state.available_simulators.get(key)
        if sim_cls is None:
            raise SimulationError(
                f"Simulator '{requested}' is not available on this server (detected: "
                f"{list(state.available_simulators)}, named: {sorted(state.named_simulators)}). "
                f"Named executables are read from {_SIM_SECTION}.{_SIM_EXECUTABLES_KEY} at "
                f"startup; {CAPABILITIES_CALL} lists them, and its diagnostics say "
                "why a configured one was skipped.",
                show_hint=False,
            )
    else:
        require_simulator(state)
        sim_cls = state.default_simulator
        assert sim_cls is not None  # guaranteed by require_simulator
    family = simulator_family(sim_cls)
    refusal = family_refusal(family)
    if refusal is not None:
        selectable = [
            key
            for key, cls in (*state.available_simulators.items(), *state.named_simulators.items())
            if family_refusal(simulator_family(cls)) is None
        ]
        role = "Simulator" if requested is not None else "The server's default simulator"
        raise SimulationError(
            f"{role} '{requested or family}' cannot run here: {refusal} Selectable here: "
            f"{selectable}; {CAPABILITIES_CALL} says which simulators a "
            "run can select.",
            show_hint=False,
        )
    return sim_cls


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def safe_path(user_path: str, state: SessionState) -> Path:
    """``user_path`` resolved for the tools: ``state.resolve_path``."""
    return state.resolve_path(user_path)


def sandboxed(user_path: str, state: SessionState) -> Path | None:
    """``user_path`` as a path this server may read and write, or None when it may not."""
    try:
        return safe_path(user_path, state)
    except (LTSpiceMCPError, OSError, ValueError):
        return None


def resolve_reference(reference: str, state: SessionState) -> str | Path:
    """A ``CompareSpec.reference`` is literal netlist text when it spans lines,
    else a path. A path the sandbox refuses is refused with the text
    alternative named, which reaches the same comparison from anywhere; a path
    that names no file is :class:`~ltspice_mcp.errors.CircuitNotFoundError`,
    as every argument naming a circuit reports it (``lib.circuit_file``)."""
    if "\n" in reference:
        return reference
    try:
        path = safe_path(reference, state)
    except PathSecurityError as exc:
        raise PathSecurityError(
            f"{exc} A reference may also be the netlist text itself: pass the "
            "deck's lines (with newlines) as compare.reference instead of a path."
        ) from None
    return existing_circuit(path, reference, state.relative_base(), "`compare.reference`")


# ---------------------------------------------------------------------------
# Concurrency contract
#
# The MCP SDK dispatches EVERY incoming request as its own asyncio task on
# one shared event loop (mcp.shared.jsonrpc_dispatcher.JSONRPCDispatcher.run
# start_soons a task per message; only `initialize` is served inline, so that
# a client pipelining it with the next request still sees an initialized
# connection), so tool handlers run concurrently. Anything that blocks the
# loop stalls every in-flight request — including cancel_job — and the
# transport's receive loop itself. Where work runs:
#
#   * Event loop (handler coroutines): argument validation, JobRegistry /
#     SessionState mutation, and ALL response building. format_response /
#     CallToolResult construction must stay in the handler
#     frame — the test suite's output-schema conformance hook attributes
#     emissions by walking the current thread's stack, so an emission from a
#     worker thread would silently skip schema validation. Offload
#     boundaries return plain data.
#   * asyncio.to_thread: heavy or potentially-slow filesystem work that is
#     read-only or atomic. The categories, one example each: result parsing
#     (services.load_raw), batch result/log loops (compute_batch_stats),
#     cross-process index writes (the recent-circuits touch: filelock poll
#     router behind server.read_resource). Offloaded functions must stay
#     effect-free or atomic under cancellation: the awaiting task sees
#     CancelledError, but a worker thread that has started runs to
#     completion (cancellation cannot interrupt it mid-write); work
#     cancelled before the executor picks it up never begins. Either way
#     shared state stays consistent.
#   * Runner threads: long-lived simulator processes are owned by the
#     runner layer (sim_runner, sweep_runner, montecarlo_runner).
#
# Submit ordering: no suspension point between job registration/persistence
# (state.add_job / add_batch_job) and the asyncio.create_task that advances
# the job — a request cancelled at such an await would orphan a persisted
# "running"/"queued" job with no task behind it. Acquire runners (which
# await output-folder resolution) BEFORE registering the job.
#
# Intentionally inline on the loop, with bounds: netlist/schematic editor
# parses, mutations, and their cache invalidation (cached editor instances
# are MUTABLE and entangled with per-session snapshots — concurrent edits
# would be last-writer-wins data loss; worst case is a cold .asc parse over
# /mnt/c, ~1 s), job sidecar JSON loads (small per-circuit files), config
# saves (durable=False), and log-file reads (KB scale). Library parses are
# offloaded instead: a search over the simulator's own libraries parses the
# whole install on first use, into thread-safe caches of immutable indexes.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Schematic include-resolver + symbol-resolver + scene render (shared)
# ---------------------------------------------------------------------------


def safe_library_path(
    user_path: str, state: SessionState, library_roots: Sequence[Path] | None = None
) -> Path:
    """``safe_path``, also admitting a file inside a detected simulator's own
    model library.

    That library is one trust class across the server: LTspice's ``.asc``
    netlister appends a ``.lib`` into the install's model library on every
    sheet carrying a MOSFET, so with only ``allowed_paths`` a reader would deny
    a file the run path stages. This is the answer for the readers no run is
    bound to (the include resolver behind ``verify_circuit``'s compare, and
    the model query's ``libs``), so they agree with each other and with the
    file a model search names; staging and the hierarchy reader narrow it to
    the one simulator they read for. A deck still may not RUN from one of
    these directories: staging checks the authored file against
    ``allowed_paths`` alone.

    ``library_roots`` is ``state.libraries.library_roots()``, for a caller
    resolving many paths; without it the roots are worked out only when the
    sandbox refuses. A path outside both is refused with the sandbox's error
    when there is no simulator library, else with one naming both.
    """
    try:
        return state.resolve_path(user_path)
    except PathSecurityError:
        roots = state.libraries.library_roots() if library_roots is None else library_roots
        if not roots:
            raise
    return state.resolve_path(user_path, *roots)


def make_include_resolver(state: SessionState) -> IncludeResolver:
    """An include resolver that routes every include/lib open through
    ``safe_library_path``.

    The netlist graph calls this before opening any include, so with a sandbox
    set an in-deck include that escapes it and the simulator's own library is
    denied and never read. The library roots are worked out once per resolver
    rather than per include.
    """
    roots = state.libraries.library_roots()

    def resolver(candidate: Path) -> Path | None:
        try:
            return safe_library_path(str(candidate), state, roots)
        except PathSecurityError:
            return None

    return resolver


def render_scene_artifact(
    scene: Scene,
    out_dir: Path,
    *,
    image_format: Literal["png", "svg"],
    scale: float,
    max_pixels: int | None = None,
) -> tuple[RenderedImage, Path, bool]:
    """Render a scene, bound its pixels, and write a content-hashed artifact.

    Rasterizes to ``image_format`` at ``scale``; when ``max_pixels`` is set and a
    raster exceeds it, re-renders at the largest scale that fits and flags
    ``downscaled``. Writes ``<source-stem>.<sha8>.<suffix>`` into ``out_dir``
    (created on demand). Returns ``(image, out_path, downscaled)``.
    """
    svg = render_svg(scene)
    image = render_image(svg, image_format=image_format, scale=scale)
    downscaled = False
    if (
        image.is_raster
        and max_pixels is not None
        and image.width
        and image.height
        and image.width * image.height > max_pixels
    ):
        factor = math.sqrt(max_pixels / (image.width * image.height))
        reduced = max(0.1, round(scale * factor, 3))
        if reduced < scale:
            image = render_image(svg, image_format=image_format, scale=reduced)
            downscaled = True

    suffix = "png" if image.is_raster else "svg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        out_dir / f"{scene.source.stem}.{hashlib.sha256(image.data).hexdigest()[:8]}.{suffix}"
    )
    atomic_write_bytes(out_path, image.data, durable=False)
    return image, out_path, downscaled
