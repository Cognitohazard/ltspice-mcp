"""MCP server instance with lifespan management and tool dispatch."""

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from typing import Any

from mcp import types
from mcp.server.caching import CacheHint
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError
from pydantic_core import to_json

from ltspice_mcp import __version__, prompts
from ltspice_mcp import errors as _err
from ltspice_mcp.api._session import acquire_session_lease, release_session_lease
from ltspice_mcp.config import ServerConfig, generate_default_config
from ltspice_mcp.engine import bootstrap_server_engine
from ltspice_mcp.errors import LTSpiceMCPError, PathSecurityError
from ltspice_mcp.lib import CIRCUIT_EXTENSIONS, presenter, progress, response_budget
from ltspice_mcp.lib.families import DISPLAY
from ltspice_mcp.lib.observability import (
    capturing_request,
    configure_stderr_logging,
    emit_read_event,
    emit_tool_event,
)
from ltspice_mcp.lib.simulator import no_simulator_message
from ltspice_mcp.lib.simulator_build import executable_path
from ltspice_mcp.resources import (
    get_resource_templates,
    get_static_resources,
    handle_read_resource,
    resource_template_of,
)
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import (
    RegisteredTool,
    failure_text,
    recovery_hint,
    reply_payload,
)
from ltspice_mcp.tools.reference_index import validation_error_detail

# Tool argument keys that carry a circuit file path.
_CIRCUIT_PATH_KEYS: tuple[str, ...] = ("path", "netlist")

logger = logging.getLogger(__name__)


def _get_state(ctx: ServerRequestContext) -> SessionState:
    """Extract session state from the request's lifespan context."""
    try:
        return ctx.lifespan_context["state"]
    except (AttributeError, KeyError, TypeError) as e:
        raise RuntimeError(f"Session state not available: {e}") from e


def _extract_circuit_path(arguments: dict | None) -> str | None:
    """Pull a circuit path from raw tool arguments, if one is present."""
    if not isinstance(arguments, dict):
        return None
    for key in _CIRCUIT_PATH_KEYS:
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


async def _notice_circuit(arguments: dict | None, state: SessionState) -> None:
    """Side effects for any tool call that references a circuit file.

    Loads the circuit's persisted jobs (once per session) and bumps it to
    the top of the recent-circuits index. Best-effort — failures don't
    break dispatch. Recent-index writes are debounced per session via
    ``SessionState._touched_recent`` so repeated tool calls on the same
    circuit don't rewrite the file each time.

    The sidecar job load's file read is offloaded (a glob + JSON reads on a
    wedged ``/mnt/c`` would otherwise freeze the whole loop from this common
    dispatch path); its registry mutation stays on the loop. It is awaited so
    a job the handler is about to read is present. The recent-index write is
    a session background task, not awaited here: ``recent.touch`` can poll a
    contended cross-process lock for up to 10 s, and a best-effort
    bookkeeping write must not gate tool dispatch on that. The debounce set is updated before the write's first
    await, so back-to-back calls cannot double-write. A touch still in flight
    at shutdown may be lost — acceptable for best-effort state, and the atomic
    write keeps ``recent.json`` consistent either way.
    """
    raw = _extract_circuit_path(arguments)
    if not raw:
        return
    try:
        resolved = state.resolve_path(raw)
    except (PathSecurityError, OSError):
        return
    if resolved.suffix.lower() not in CIRCUIT_EXTENSIONS:
        return
    await state.ensure_jobs_loaded_for_async(resolved)
    state.background.spawn(state.note_recent_circuit(resolved))


#: The recovery for an argument error: the tool's own argument table.
_ARGUMENT_HINT = (
    'Correct the call and send it again; inspect(queries=[{{"kind": "reference", '
    '"query": "{tool}"}}]) lists every argument {tool} takes.'
)


def _configure_server_logging(config: ServerConfig) -> None:
    """Install the server process's stderr logging configuration."""
    configure_stderr_logging(config.log_level)


@asynccontextmanager
async def server_lifespan(server: Server) -> AsyncIterator[dict]:
    """Initialize session state on startup, clean up on shutdown.

    Loads configuration, sets up logging, detects simulators, creates session state.
    Logs a verbose startup summary to stderr for diagnostics.

    Yields:
        dict containing "state" key with SessionState instance

    Raises:
        Various exceptions during config/simulator setup (allowed to propagate)
    """
    lease_owner = object()
    lease_pid = acquire_session_lease(lease_owner)
    # The instructions below name this session's simulators; the Server
    # outlives the session, so they are put back when it ends.
    instructions_before = server.instructions
    try:
        boot = await bootstrap_server_engine(
            on_config_loaded=_configure_server_logging,
            logger=logger,
        )
        state = boot.state
        config = state.config
        available = state.available_simulators
        config_file = config.config_path

        if config_file.exists():
            config_source = str(config_file)
        else:
            # No file: boot on built-in defaults. The default config is written
            # lazily on the first tool call instead of here (see call_tool), so the
            # server doesn't litter directories where its tools are never used.
            config_source = f"{config_file} (defaults; written on first tool use)"

        # Name the actually-detected simulators in the server instructions.
        # Both routes that publish them read this attribute per request — the
        # 2026-07-28 `server/discover` handler directly, and the older
        # `initialize` handshake through the initialization options the runner
        # builds when it answers — so setting it here, before the first request
        # is served, is what a client of either era reads.
        server.instructions = build_instructions(
            available, state.default_simulator, served=state.tool_dispatch
        )

        logger.info("=== LTSpice MCP Server Starting ===")
        logger.info(f"Server name: {server.name}")
        logger.info(f"Config source: {config_source}")
        logger.info(f"Working directory: {state.working_dir}")
        # The listing belongs on this line because it is the operator's answer
        # to "why did my argument descriptions vanish".
        logger.info(f"Tools: {len(state.tool_defs)}, listing: {config.tool_listing}")
        logger.info(f"Log level: {config.log_level}")

        logger.info("Detected simulators:")
        if available:
            for name, cls in available.items():
                is_default = cls == state.default_simulator
                default_marker = " (default)" if is_default else ""
                logger.info(f"  - {name}{default_marker}")
                # The simulator itself, not its launcher: under Wine the
                # launch command starts with "wine".
                exe_path = executable_path(cls)
                if exe_path is not None:
                    logger.info(f"    Executable: {exe_path}")
        else:
            logger.warning(
                "No simulators detected. Circuit editing will work but simulation tools will return errors."
            )
        for selector, cls in state.named_simulators.items():
            logger.info(f"  - {selector} (named): {executable_path(cls)}")

        logger.info(
            f"Default simulator: {state.default_simulator.__name__ if state.default_simulator else 'None'}"
        )

        if state.diagnostics:
            logger.warning("Startup diagnostics:")
            for diag in state.diagnostics:
                logger.warning(f"  - {diag}")

        sandbox = state.allowed_paths()
        if sandbox is None:
            logger.info("No sandbox: [security] allowed_paths is not set")
        else:
            logger.info("Sandbox ([security] allowed_paths):")
            for allowed_path in sandbox:
                logger.info(f"  - {allowed_path.resolve()}")
            if "run_code" in state.tool_dispatch:
                logger.warning(
                    "run_code is served, and allowed_paths does not confine it: a snippet "
                    "has this process's file access ([tools] run_code = false turns it off)"
                )

        if boot.preloaded_circuits:
            logger.info(
                "Preloaded persisted jobs for %d recent circuit(s)",
                boot.preloaded_circuits,
            )

        logger.info("Startup complete. Server ready for MCP connections.")

        try:
            yield {"state": state}
        finally:
            await state.shutdown()
            logger.info("Server shutdown complete")
    finally:
        server.instructions = instructions_before
        release_session_lease(lease_owner, lease_pid)


# Server-level guidance surfaced to the consuming LLM at the MCP initialize
# handshake (forwarded by ``create_initialization_options`` ->
# ``InitializationOptions.instructions``). It is the one text every client
# shows a model without being asked, so it does three things only: send the
# model to the guide (``lib/guide.py``), say when to use Python and when the
# tools, and carry the rules that cost a wrong answer when missed. Everything
# else lives in the guide, which is read on demand. Kept under
# _INSTRUCTIONS_BUDGET including the runtime simulator prefix: Claude Code
# silently truncates server instructions at 2048 chars, and the tail (the
# result-trust rule) is the part that must survive. They do not mention the
# sandbox: it is re-read from the config file on every call, so anything said
# of it here could be stale, and a refusal says what to change itself.
_INSTRUCTIONS_TEMPLATE = """\
SPICE simulation with LTspice and ngspice, and LTspice .asc schematic editing.

Read the guide first, every session: inspect(queries=[{{"kind": "guide"}}]) returns its core (how to work here, the Python API, the rules that cause silent errors) and an index of topic sections and task playbooks; add "section" to read one. Read the section for a task before starting it.

{python_door} Tools: one step per call, with structured, paged replies, charts (plot_waveform), and jobs the server owns. Use Python for anything past a single call; the guide's core compares the two. Ask an analyze_results recipe before your own numpy: tone or .four (amplitude, phase), transient_response, measurements (.meas values), stability (margins), time_steps (each run's smallest time step).

Write .cir/.net/.sp decks with your own file tools; change .asc schematics only through edit_schematic. LTspice's own MCP server (set_design_content, start_simulation) edits and runs only the copy open in its window: edit sheets with edit_schematic and run them with run_experiments. Runs are cheap: simulate instead of reasoning it out. A run can finish with status completed and still hold a degenerate result (a coerced value, a skipped .meas): read observations, warnings and failures.
"""

# Claude Code's client truncates MCP server instructions at 2048 characters;
# the runtime prefix (active-simulator line) must fit inside it too.
_INSTRUCTIONS_BUDGET = 2048


#: The Python door, in its two editions: run_code in front of the library when
#: the operator serves it, the library alone when ``[tools] run_code = false``.
_PYTHON_DOOR_TOOL = (
    "Python: run_code runs a snippet with api in scope (in your own Python, from "
    "ltspice_mcp.api import Api), so loops, decisions, trace math and complete results "
    "take one call and far fewer tokens than a tool call per step. run_code has the "
    "server's own file and process authority, and a job it owns stops if its worker "
    "restarts unless submitted with detach=True."
)
_PYTHON_DOOR_LIBRARY = (
    "Python: from ltspice_mcp.api import Api gives the same operations in your own "
    "Python, so loops, decisions, trace math and complete results take one call and far "
    "fewer tokens than a tool call per step. A job it owns stops when your process "
    "exits unless submitted with detach=True."
)


#: The instructions as the default configuration serves them (run_code on) —
#: the static default the Server is constructed with, and what the tests pin.
CONSOLIDATED_INSTRUCTIONS = _INSTRUCTIONS_TEMPLATE.format(python_door=_PYTHON_DOOR_TOOL)

#: Sent once, on the first tool reply of a server that no guide read has
#: reached. The instructions ask for the read up front, but a client is not
#: obliged to show them, and a model that skipped them meets this instead. A
#: restarted server has forgotten an earlier read, and a read inside run_code
#: does not reach it, so the reminder says what the server knows and no more.
GUIDE_REMINDER = (
    "This server has not been asked for the guide since it started. If you have not "
    'read it, read its core first: inspect(queries=[{"kind": "guide"}]), or api.guide() '
    "in Python. Its index names the section for this task."
)


def build_instructions(
    available: dict[str, type],
    default: type | None,
    *,
    served: Collection[str] = ("run_code",),
) -> str:
    """Prepend a line naming the actually-detected simulators to the static guide.

    The server is named for LTspice, so a client that only has ngspice would
    otherwise read the LTspice-centric name and the "symbols disabled" log as
    degradation. Stating the active simulator up front removes that ambiguity.
    ``served`` is the session's tool set (the default configuration's surface
    when not given); the Python clause names run_code only when it is in it.
    """
    instructions = _INSTRUCTIONS_TEMPLATE.format(
        python_door=_PYTHON_DOOR_TOOL if "run_code" in served else _PYTHON_DOOR_LIBRARY
    )
    if not available:
        # The short no-simulator form: the long one plus the guide would
        # overflow the client's 2 KB instruction truncation.
        active = no_simulator_message(short=True)
    else:

        def disp(name: str) -> str:
            return DISPLAY.get(name, name)

        if len(available) == 1:
            active = f"Active simulator: {disp(next(iter(available)))}."
        else:
            default_name = next((n for n, c in available.items() if c is default), None)
            parts = [f"{disp(n)} (default)" if n == default_name else disp(n) for n in available]
            active = f"Active simulators: {', '.join(parts)}."
        if "ltspice" not in available:
            active += (
                " (LTspice not detected; .asc editing needs its symbol files "
                "and may be unavailable — simulation and analysis run on the "
                "active simulator, unaffected.)"
            )
    return f"{active}\n\n{instructions}"


_client_capabilities: ContextVar[types.ClientCapabilities | None] = ContextVar(
    "mcp_client_capabilities", default=None
)
"""The calling client's capabilities, bound per tool call by ``call_tool``."""


def get_client_capabilities() -> types.ClientCapabilities | None:
    """The calling client's capabilities, or ``None`` if unavailable.

    Bound from the live request before the tool handler runs, so it reads the
    same value whether the client declared its capabilities in the ``initialize``
    handshake or in a 2026-07-28 per-request envelope. ``None`` outside a tool
    call, and when the client declared none. Used to pick the plot delivery
    channel (in-chat ``ui://`` widget vs local open).
    """
    return _client_capabilities.get()


#: The ``structuredContent`` of a failure the server raised and turned into a
#: result (:func:`_tool_error`): an argument refusal, a raised failure, or an
#: unclassified one. A failure an enveloped tool reports is its envelope's
#: ``error`` object instead, held to that tool's own output schema.
TOOL_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "error": {"type": "string", "minLength": 1, "description": "What went wrong."},
        "code": {
            "type": "string",
            "minLength": 1,
            "description": "The failure's code, which a client branches on.",
        },
        "hint": {
            "type": "string",
            "minLength": 1,
            "description": "The recovery step for this kind of failure.",
        },
        "suggestions": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "object"},
            "description": "Ranked candidates for what the call meant.",
        },
    },
    "required": ["error", "code"],
    "additionalProperties": False,
}


def _tool_error(
    error: str,
    *,
    code: str,
    hint: str | None = None,
    suggestions: list[dict[str, Any]] | None = None,
) -> types.CallToolResult:
    """A failed tool call: ``{error, code, suggestions?, hint?}``, ``is_error`` set.

    A tool that fails reports it in its result rather than as a JSON-RPC error,
    which is what lets the calling model read the message and correct itself.
    The SDK turned an exception into this shape for us until MCP SDK 2, which
    raises handler exceptions to the wire instead, so we build it here.

    The structured content carries what the caller acts on: the ``code`` a
    client branches on, the message, ranked ``suggestions`` to parse rather
    than regex, and the recovery ``hint`` (``TOOL_ERROR_SCHEMA``). It leaves
    out a field that says nothing, as every reply does (``reply_payload``).
    The text block is that content serialized (``_with_serialized_text``).
    """
    structured = reply_payload(
        {"error": error, "code": code, "suggestions": suggestions, "hint": hint}
    )
    return types.CallToolResult(content=[], structured_content=structured, is_error=True)


async def list_tools(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    """Return the advertised tool definitions."""
    return types.ListToolsResult(tools=_get_state(ctx).tool_defs)


async def call_tool(
    ctx: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    """Answer a tool call, and log one event for it however it ends, a call
    the client cancels included (``lib/observability.emit_tool_event``)."""
    started = time.monotonic()
    with capturing_request() as request:
        try:
            result = await _answer_tool_call(ctx, params)
        except BaseException as ended:
            emit_tool_event(
                _event_tool_name(params.name, ctx),
                time.monotonic() - started,
                ended,
                request[0] if request else None,
            )
            raise
    emit_tool_event(
        params.name, time.monotonic() - started, result, request[0] if request else None
    )
    return result


def _event_tool_name(name: str, ctx: ServerRequestContext) -> str | None:
    """``name`` if this server serves a tool by it, else None: an unknown
    name is the caller's text, which the event does not record. A call that
    failed before the session state could be read records None too, so the
    lookup never replaces the call's own exception."""
    try:
        served = _get_state(ctx).tool_dispatch
    except Exception:
        return None
    return name if name in served else None


async def _answer_tool_call(
    ctx: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    """Dispatch tool calls to registered handlers.

    All handlers return types.CallToolResult (the MCP protocol's canonical
    response type). Data-returning tools populate structuredContent.
    """
    state = _get_state(ctx)
    name = params.name
    arguments = params.arguments

    # Write a default config the first time a tool is actually used in this
    # directory — not at startup, which would litter every unrelated project
    # folder of anyone who has the plugin installed. Attempted at most once per
    # session: the flag also stops a read-only dir from rebuilding+rewriting the
    # config doc on every call. Best-effort — a write failure must not break the
    # tool call. ``write_config`` switches it off entirely.
    if not state.config_write_attempted:
        state.config_write_attempted = True
        cfg_path = state.config.config_path
        if state.config.write_config and not cfg_path.exists():
            with suppress(OSError):
                generate_default_config(cfg_path)

    registered = state.tool_dispatch.get(name)
    if registered is None:
        # A name this server does not serve is a lookup failure, not a tool
        # failure: there is no tool to attribute an error-flagged result to,
        # so it answers a JSON-RPC invalid-params error the way an unknown
        # resource URI does. The message names what the caller asked for and
        # the tools that do exist, which is the whole recovery.
        available = ", ".join(state.tool_dispatch)
        raise MCPError(
            types.INVALID_PARAMS,
            f"Unknown tool: {name}. Available tools: {available}.",
        )

    # Bind the caller's capabilities for the life of this request, so a
    # handler can pick its delivery channel (widget vs local open).
    _client_capabilities.set(ctx.session.client_capabilities)

    # Lazy-load persisted jobs for the circuit this tool is operating on,
    # and bump it in the recent-circuits index. Best-effort; errors swallowed;
    # the index write runs as a background task so it never gates dispatch.
    await _notice_circuit(arguments, state)

    # A wait that holds the call open reports its progress (``lib/progress``).
    # The reminder is in the reply the presenter measures, so a first reply
    # fits its target with it (``presenter.closing_note``).
    note = _claim_reminder(state)
    try:
        with (
            progress.reporting_to(ctx.session.report_progress),
            presenter.closing_note(note),
        ):
            answer = await _invoke(registered, name, arguments, state)
    except BaseException:
        # A call that ends with no reply (cancelled by its client) gives the
        # reminder it claimed back, for the session's next reply to carry.
        if note() is not None:
            state.guide_reminded = False
        raise
    return _with_serialized_text(_with_guide_reminder(answer, note()))


def _with_serialized_text(result: types.CallToolResult) -> types.CallToolResult:
    """Make the text block the serialized ``structuredContent``.

    The MCP specification: "For backwards compatibility, a tool that returns
    structured content SHOULD also return the serialized JSON in a
    TextContent block." A client that shows the model only the text, or only
    the text of a failed call (Claude Code does the latter), then reads the
    same data, error codes and recovery hints included, as one that reads
    ``structuredContent``. It is the reply's one text block, compact to spend
    as few tokens as the data allows, and it follows the other blocks: an
    image comes first, as Anthropic's vision guidance places images ahead of
    the text about them. A reply with no ``structuredContent`` keeps its
    text. Runs after the guide reminder, so the text carries the reminder's
    ``hint``.
    """
    if result.structured_content is None:
        return result
    # The SDK's own serializer, which writes structuredContent on the wire: the
    # text matches it exactly, and a large reply costs the shared loop a
    # fraction of what the json module's encoder does.
    serialized = types.TextContent(
        type="text", text=to_json(result.structured_content, fallback=str).decode()
    )
    others = [block for block in result.content if not isinstance(block, types.TextContent)]
    return result.model_copy(update={"content": [*others, serialized]})


def _claim_reminder(state: SessionState) -> Callable[[], str | None]:
    """The read-the-guide reminder this call owes, as a note read when its
    reply is written.

    The first call of a session that has not read the guide claims it here,
    on the loop before its handler runs, so of several first calls running
    at once only one carries it. A claimed reminder is dropped if the call
    itself reads the guide.
    """
    if state.guide_read or state.guide_reminded:
        return lambda: None
    state.guide_reminded = True
    return lambda: None if state.guide_read else GUIDE_REMINDER


def _with_guide_reminder(
    result: types.CallToolResult, reminder: str | None
) -> types.CallToolResult:
    """Give a reply the read-the-guide reminder its call claimed.

    A reply the presenter built holds it already, measured against its target
    (``presenter.closing_note``), and ``append_hint`` does not repeat it. Any
    other reply, an error among them, has no target and gets it here: in
    ``structuredContent["hint"]``, which the text block then carries
    serialized, or, with no ``structuredContent``, as a text block of its own.
    The result is copied, never edited in place: a replayed receipt's payload
    can be shared.
    """
    if reminder is None:
        return result
    structured = result.structured_content
    if structured is None:
        block = types.TextContent(type="text", text=reminder)
        return result.model_copy(update={"content": [*result.content, block]})
    noted = dict(structured)
    response_budget.append_hint(noted, reminder)
    return result.model_copy(update={"structured_content": noted})


async def _invoke(
    registered: RegisteredTool, name: str, arguments: dict[str, Any] | None, state: SessionState
) -> types.CallToolResult:
    """Run one tool's handler, turning every failure into an error result."""
    # Invoke handler — enrich known errors with actionable guidance, and report
    # every failure as an is_error result rather than a JSON-RPC error, so the
    # calling model reads the message and can act on it.
    # Input validation (Pydantic model_validate) is handled by the registry
    # wrapper in _base.py — no need to validate here.
    try:
        return await registered.handler(arguments or {}, state)
    except ValidationError as e:
        detail = validation_error_detail(name, e, field_owners=state.field_owners)
        message = f"Invalid arguments for {name}: {detail}"
        # The message names no tool but the one called; the hint names the
        # lookup route.
        return _tool_error(
            message, code="invalid_arguments", hint=_ARGUMENT_HINT.format(tool=name)
        )
    except LTSpiceMCPError as e:
        if isinstance(e, PathSecurityError):
            # The caller reads the refusal in the result; the operator reads it
            # on the server's stderr, which is the only channel left for it.
            logger.warning("Path security violation in %s: %s", name, e)
        # The step every surface gives this kind of failure (recovery_hint): a
        # refused path's sandbox guidance, else its type's in the hint table;
        # an error that carries precise guidance of its own takes none.
        message = _err.caller_message(e, state.tool_dispatch)
        return _tool_error(
            message, code=e.code, hint=recovery_hint(e, state), suggestions=e.suggestions
        )
    except Exception as e:
        # Surface the actual exception type + message in the response. A bare
        # "check server logs" is a dead end for an MCP client: the traceback
        # lands on the server's stderr, which the calling agent/user can't
        # reach. The concrete cause (e.g. "KeyError: 'PinName'") is what makes
        # an unexpected failure diagnosable. Full traceback still goes to logs.
        logger.exception(f"Unexpected error in tool {name}")
        message = f"Internal error in {name}: {type(e).__name__}: {e}"
        return _tool_error(message, code="internal_error")


async def list_resources(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListResourcesResult:
    """Return all static MCP resources."""
    return types.ListResourcesResult(resources=get_static_resources())


async def list_resource_templates(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListResourceTemplatesResult:
    """Return all dynamic MCP resource templates."""
    return types.ListResourceTemplatesResult(resource_templates=get_resource_templates())


def _resource_error(message: str, *, code: str | None = None, hint: str | None = None) -> MCPError:
    """The JSON-RPC error a failed resource read answers with.

    A read has no result to carry a message, so a failure has to be a protocol
    error. The 2026-07-28 revision dropped the separate resource-not-found code
    that earlier revisions used, so a URI that names nothing this server serves
    is an invalid parameter like any other.

    For failures the caller can act on only: an unknown URI, a denied path, a
    resource that refused the request. A server-side fault gets the
    internal-error code instead, so a client is not told to retry with
    different arguments when nothing it sends would help.

    A failure of a typed kind carries, in the error's ``data``, the ``code`` and
    recovery ``hint`` a tool that fails the same way returns, so a client can
    branch on the one and act on the other without reading the message.
    """
    data: dict[str, str] = {}
    if code is not None:
        data["code"] = code
    if hint is not None:
        data["hint"] = hint
    return MCPError(types.INVALID_PARAMS, message, data or None)


async def read_resource(
    ctx: ServerRequestContext, params: types.ReadResourceRequestParams
) -> types.ReadResourceResult:
    """Read a specific resource by URI.

    Dispatches to the appropriate handler based on URI scheme and path.

    Raises:
        MCPError: With the invalid-params code when the URI names no resource
            this server serves, or the resource cannot be read; with the
            internal-error code when the read raised something unexpected,
            which is a fault in this server rather than in the request.
    """
    started = time.monotonic()
    template = resource_template_of(params.uri)
    outcome, code = "raised", None
    try:
        result = await _read_resource(ctx, params)
    except MCPError as e:
        data = e.error.data
        code = data.get("code") if isinstance(data, dict) else None
        outcome = "error"
        raise
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    else:
        outcome = "ok"
        return result
    finally:
        emit_read_event("resource_read", template, time.monotonic() - started, outcome, code)


async def _read_resource(
    ctx: ServerRequestContext, params: types.ReadResourceRequestParams
) -> types.ReadResourceResult:
    """Answer one resource read (:func:`read_resource`)."""
    state = _get_state(ctx)
    uri = params.uri

    try:
        # Resource reads are synchronous and read-only but not cheap: the
        # results/{job}/signals route does a full RawRead parse and the
        # recent route polls a cross-process file lock (time.sleep), so the
        # whole router runs off the loop. It never touches loop-owned
        # mutable state (the editor cache and library sessions stay untouched).
        return await asyncio.to_thread(handle_read_resource, uri, state)
    except LTSpiceMCPError as e:
        # Reported as a tool reports the same failure: the same sandbox wall
        # (spice://netlists/{outside}) with its guidance, an unknown job
        # (spice://results/{job_id}/...) with the table's step for it.
        message = _err.caller_message(e, state.tool_dispatch)
        raise _resource_error(
            failure_text(e, state, message), code=e.code, hint=recovery_hint(e, state)
        ) from None
    except ValueError as e:
        # An unknown URI, or a file this resource does not serve: the message
        # names what it takes, and there is no failure kind to name.
        raise _resource_error(str(e)) from None
    except Exception as e:
        # Nothing above classified this, so it is a fault in the server, not in
        # the request. Saying invalid-params here tells a client to try other
        # arguments for a failure no argument can avoid.
        logger.exception(f"Unexpected error reading resource {uri}")
        raise MCPError(
            types.INTERNAL_ERROR, f"Internal error reading resource: {type(e).__name__}: {e}"
        ) from e


async def list_prompts(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListPromptsResult:
    """Return the workflow-starter prompts (registering this advertises the capability)."""
    del ctx, params
    return types.ListPromptsResult(prompts=prompts.list_prompts())


async def get_prompt(
    ctx: ServerRequestContext, params: types.GetPromptRequestParams
) -> types.GetPromptResult:
    """Return a prompt's messages with its arguments interpolated."""
    del ctx
    started = time.monotonic()
    name = params.name if params.name in prompts.prompt_names() else None
    outcome = "raised"
    try:
        result = prompts.get_prompt(params.name, params.arguments)
    except ValueError:
        outcome = "error"
        raise
    else:
        outcome = "ok"
        return result
    finally:
        emit_read_event("prompt_get", name, time.monotonic() - started, outcome)


# The tool, resource and prompt listings are all built once, during lifespan
# startup, and never change while the process runs — so a client may hold onto
# one instead of re-listing every turn. The scope is private: each listing is
# shaped by this server's own configuration, so it must not be
# served from a cache shared with another authorization context. An hour is
# well inside a session and well under any route by which the listings could
# change, since that needs a new server process and therefore a new connection.
_LISTING_CACHE_HINT = CacheHint(ttl_ms=3_600_000, scope="private")

# The name is overridable so the thin alias packages (circuit-mcp, ngspice-mcp)
# can self-identify in the handshake; it defaults to the canonical id. The env
# var must be set before this module is imported. See packaging/aliases/.
_SERVER_NAME = os.environ.get("LTSPICE_MCP_SERVER_NAME", "ltspice-mcp")

server: Server[dict] = Server(
    _SERVER_NAME,
    version=__version__,
    instructions=CONSOLIDATED_INSTRUCTIONS,
    lifespan=server_lifespan,
    cache_hints={
        "tools/list": _LISTING_CACHE_HINT,
        "resources/list": _LISTING_CACHE_HINT,
        "resources/templates/list": _LISTING_CACHE_HINT,
        "prompts/list": _LISTING_CACHE_HINT,
    },
    on_list_tools=list_tools,
    on_call_tool=call_tool,
    on_list_resources=list_resources,
    on_list_resource_templates=list_resource_templates,
    on_read_resource=read_resource,
    on_list_prompts=list_prompts,
    on_get_prompt=get_prompt,
)
