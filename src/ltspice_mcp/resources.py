"""MCP resource handlers for browsing netlists, results, models, and config.

Routes run in a worker thread via server.py's ``read_resource`` offload, so
they may block (RawRead parses, cross-process lock polls) but must not touch
loop-owned mutable state — in particular the editor cache.
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote

from mcp import types

from ltspice_mcp.lib import CIRCUIT_EXTENSIONS, capabilities, guide, services
from ltspice_mcp.lib.continuation import Unfilled, mcp_call
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.plot_html import (
    WIDGET_MIME_TYPE,
    WIDGET_RESOURCE_URI,
    build_widget_html,
)
from ltspice_mcp.lib.simulator import simulator_selector
from ltspice_mcp.state import SessionState

logger = logging.getLogger(__name__)

RouteHandler = Callable[[str, dict[str, str], SessionState], types.ReadResourceResult]


@dataclass(frozen=True)
class _Route:
    template: str
    pattern: re.Pattern[str]
    handler: RouteHandler


class ResourceRouter:
    """Simple URI-template router for MCP resources."""

    def __init__(self) -> None:
        self._routes: list[_Route] = []

    def route(self, template: str) -> Callable[[Callable], Callable]:
        """Register a URI template and convert it to a regex route."""
        pattern = self._compile_template(template)

        def decorator(handler: Callable) -> Callable:
            self._routes.append(_Route(template=template, pattern=pattern, handler=handler))
            return handler

        return decorator

    def _match(self, uri_str: str) -> tuple[_Route, re.Match[str]] | None:
        """The first route whose template matches ``uri_str``, with the match."""
        for route in self._routes:
            match = route.pattern.fullmatch(uri_str)
            if match is not None:
                return route, match
        return None

    def template_of(self, uri_str: str) -> str | None:
        """The template of the route :meth:`dispatch` sends ``uri_str`` to, or
        None when no route matches."""
        found = self._match(uri_str)
        return None if found is None else found[0].template

    def dispatch(self, uri_str: str, state: SessionState) -> types.ReadResourceResult:
        """Dispatch a URI to the first matching route.

        Captured template params are percent-decoded: a client that encodes
        spaces and non-ASCII sends "rc filter.cir" as "rc%20filter.cir", and
        the raw capture would never match a real filename on disk. A client
        that sends the name unencoded is unaffected — decoding a string with
        nothing to decode returns it unchanged.
        """
        found = self._match(uri_str)
        if found is None:
            raise ValueError(f"Unknown resource URI: {uri_str}")
        route, match = found
        params = {k: unquote(v) for k, v in match.groupdict().items()}
        return route.handler(uri_str, params, state)

    @staticmethod
    def _compile_template(template: str) -> re.Pattern[str]:
        parts = re.split(r"(\{[^}]+\})", template)
        pattern = ""
        for part in parts:
            if not part:
                continue
            if part.startswith("{") and part.endswith("}"):
                name = part[1:-1]
                pattern += f"(?P<{name}>[^/]+)"
            else:
                pattern += re.escape(part)
        return re.compile(pattern)


_router = ResourceRouter()


def get_static_resources() -> list[types.Resource]:
    """Return the static resources always present on this server.

    (netlists, results, config, recent, the guide, the capability table, and the
    plot_widget UI renderer.)
    """
    return [
        types.Resource(
            name="netlists",
            uri="spice://netlists/",
            description=(
                "List of netlist files in the folder a relative path is read from: "
                "the working directory, or the first allowed path when a sandbox leaves it out"
            ),
            mime_type="application/json",
        ),
        types.Resource(
            name="results",
            uri="spice://results/",
            description=(
                "List of all simulation jobs and their status. A job another process "
                "runs whose record could not be read now carries record_unread, why: "
                "its status is the last one read."
            ),
            mime_type="application/json",
        ),
        types.Resource(
            name="config",
            uri="spice://config",
            description="Server configuration and detected simulators",
            mime_type="application/json",
        ),
        types.Resource(
            name="plot_widget",
            uri=WIDGET_RESOURCE_URI,
            description=(
                "Interactive chart renderer (MCP Apps / SEP-1865). plot_waveform "
                "references this via _meta.ui.resourceUri; an apps-capable host "
                "fetches it and renders the chart inline."
            ),
            mime_type=WIDGET_MIME_TYPE,
        ),
        types.Resource(
            name="recent",
            uri="spice://recent",
            description=(
                "Recently-edited circuit files with persisted-job summary counts. "
                "The file list spans every directory worked in; the counts come "
                "from this working directory's store, so a circuit last run "
                "elsewhere reports none. Surfaces work from prior sessions, "
                "including interrupted jobs. A circuit's unreadable_jobs names each "
                "job whose record exists and could not be read now, {job_id, reason}; "
                "such a job is not in the counts."
            ),
            mime_type="application/json",
        ),
        types.Resource(
            name="guide",
            uri="spice://guide",
            mime_type="text/markdown",
            description=(
                "Read first: the guide's core (how to work with this server, Python or "
                "tools, the rules that cause silent errors) and an index of its topic "
                "sections and task playbooks, each readable as spice://guide/{section}."
            ),
        ),
        types.Resource(
            name="capabilities",
            uri=capabilities.RESOURCE_URI,
            mime_type="application/json",
            description=(
                "What each simulator family can do: every capability's status "
                "(supported, a declared gap, or unverified) with the evidence or the "
                "reason, for every family whether or not it is detected here. "
                f"{capabilities.CAPABILITIES_CALL} shows the detected families' statuses "
                "without the evidence."
            ),
        ),
    ]


def get_resource_templates() -> list[types.ResourceTemplate]:
    """Return the 5 dynamic resource templates."""
    return [
        types.ResourceTemplate(
            name="family_capabilities",
            uri_template=f"{capabilities.RESOURCE_URI}/{{family}}",
            description=(
                "One simulator family's capabilities with their evidence: ltspice, "
                "ngspice, qspice or xyce."
            ),
            mime_type="application/json",
        ),
        types.ResourceTemplate(
            name="guide_section",
            uri_template="spice://guide/{section}",
            description=(
                "One section of the guide, named as the core's index names it: a "
                "topic ('ltspice') or a task playbook ('bench-craft')."
            ),
            mime_type="text/markdown",
        ),
        types.ResourceTemplate(
            name="netlist_content",
            uri_template="spice://netlists/{filename}",
            description="Full text content of a specific netlist file",
            mime_type="text/plain",
        ),
        types.ResourceTemplate(
            name="job_signals",
            uri_template="spice://results/{job_id}/signals",
            description="List of signal/trace names in a simulation result",
            mime_type="application/json",
        ),
        types.ResourceTemplate(
            name="job_measurements",
            uri_template="spice://results/{job_id}/measurements",
            description="SPICE .MEAS measurement results for a simulation",
            mime_type="application/json",
        ),
    ]


def handle_read_resource(uri_str: str, state: SessionState) -> types.ReadResourceResult:
    """Dispatch read request to the appropriate handler based on URI.

    Args:
        uri_str: The resource URI string to read
        state: Current session state

    Returns:
        ReadResourceResult with resource contents

    Raises:
        ValueError: If the URI is unknown or resource cannot be loaded
    """
    return _router.dispatch(uri_str, state)


def resource_template_of(uri_str: str) -> str | None:
    """The URI template a read of ``uri_str`` is served by, or None when this
    server serves no such URI: what a read's event names in place of the URI,
    whose path is the caller's."""
    return _router.template_of(uri_str)


def _make_result(
    uri_str: str, text: str, mime: str = "application/json"
) -> types.ReadResourceResult:
    """Build a ReadResourceResult with a single TextResourceContents entry."""
    return types.ReadResourceResult(
        contents=[
            types.TextResourceContents(
                uri=uri_str,
                text=text,
                mime_type=mime,
            )
        ]
    )


@_router.route(WIDGET_RESOURCE_URI)
def _read_plot_widget(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Serve the generic interactive-plot renderer (MCP Apps widget template).

    Static HTML (uPlot + ext-apps runtime, no per-call data); the chart spec is
    piped in by the host at render time. Built once and cached in plot_html.
    """
    del params, state
    return _make_result(uri_str, build_widget_html(), mime=WIDGET_MIME_TYPE)


@_router.route("spice://guide")
def _read_guide(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Serve the guide's core and its index of sections."""
    del params
    text = guide.read()
    state.guide_read = True
    return _make_result(uri_str, text, mime="text/markdown")


@_router.route("spice://guide/{section}")
def _read_guide_section(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Serve one section of the guide by its index name."""
    text = guide.read(params["section"])
    state.guide_read = True
    return _make_result(uri_str, text, mime="text/markdown")


@_router.route(capabilities.RESOURCE_URI)
def _read_capabilities(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Serve the capability table with its evidence, for every family."""
    del params, state
    return _make_result(uri_str, json.dumps(capabilities.table_report(), indent=2))


@_router.route(f"{capabilities.RESOURCE_URI}/{{family}}")
def _read_family_capabilities(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Serve one family's capabilities with their evidence."""
    del state
    return _make_result(
        uri_str, json.dumps(capabilities.family_report(params["family"]), indent=2)
    )


@_router.route("spice://config")
def _read_config(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Return full server configuration and detected simulator info."""
    del params
    cfg = state.config
    data = {
        "working_dir": str(cfg.working_dir),
        "allowed_paths": state.sandbox_report(),
        "simulator": cfg.simulator,
        "simulator_exe": str(cfg.simulator_exe) if cfg.simulator_exe else None,
        "detected_simulators": list(state.available_simulators.keys()),
        "default_simulator": simulator_selector(
            state.default_simulator, state.offered_simulators
        ),
        "max_parallel_sims": cfg.max_parallel_sims,
        "default_timeout": cfg.default_timeout,
        "run_timeout": cfg.run_timeout,
        "max_points_returned": cfg.max_points_returned,
        "log_level": cfg.log_level,
    }
    return _make_result(uri_str, json.dumps(data, indent=2))


@_router.route("spice://netlists/")
def _read_netlists_list(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """List the netlist files in the folder a relative name is read from.

    That folder is the one ``spice://netlists/{filename}`` resolves a name
    in (``SessionState.relative_base``): the working directory, or the first
    allowed path when the sandbox leaves the working directory out. Listing
    any other folder would advertise URIs the read refuses.
    """
    del params
    folder = state.relative_base()
    # quote(): a listed URI must survive whatever normalization a client
    # applies to it and come back through dispatch's unquote — a raw space or
    # 'µ' here would list a resource the read path can never serve.
    netlists = [
        {"name": f.name, "uri": f"spice://netlists/{quote(f.name)}"}
        for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in CIRCUIT_EXTENSIONS
    ]
    netlists.sort(key=lambda x: x["name"])
    data = {"netlists": netlists, "count": len(netlists)}
    return _make_result(uri_str, json.dumps(data, indent=2))


# Netlists are text files; anything over this is not a netlist being browsed,
# it's a mis-aimed URI (e.g. a multi-GB .raw) being decoded wholesale into a
# Python string and flushed into the client's context window.
_NETLIST_RESOURCE_CAP_BYTES = 16 * 1024 * 1024


@_router.route("spice://netlists/{filename}")
def _read_netlist_content(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Read the full text of a specific netlist file.

    Decodes via ``read_spice_text`` — the same BOM-sniffing/UTF-16/cp1252
    path every tool-side netlist read uses (LTspice's library files, the log
    of a run XVII did not finish and a finished XVII log holding a character
    cp1252 lacks are UTF-16 LE; a hard-coded utf-8 read
    returned NUL-riddled mojibake for them, diverging from what the tool-side
    reads show for the same file).
    """
    filename = params["filename"]
    resolved = state.resolve_path(filename)
    if resolved.suffix.lower() not in CIRCUIT_EXTENSIONS:
        allowed = ", ".join(sorted(CIRCUIT_EXTENSIONS))
        raise ValueError(
            f"Not a netlist file: {filename!r}. This resource serves netlist "
            f"text ({allowed}); simulation artifacts are read via analyze_results "
            "(waveform / summary recipes), not as text resources."
        )
    try:
        size = resolved.stat().st_size
    except FileNotFoundError:
        raise ValueError(f"Netlist file not found: {filename!r}") from None
    if size > _NETLIST_RESOURCE_CAP_BYTES:
        raise ValueError(
            f"Netlist file too large to serve as a text resource: {filename!r} "
            f"exceeds {_NETLIST_RESOURCE_CAP_BYTES // (1024 * 1024)} MB."
        )
    try:
        text = read_spice_text(resolved)
    except FileNotFoundError:
        raise ValueError(f"Netlist file not found: {filename!r}") from None
    return _make_result(uri_str, text, mime="text/plain")


@_router.route("spice://results/")
def _read_results_list(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """List experiment jobs, and the records earlier releases left behind."""
    del params
    items: list[dict] = []

    # refreshed_jobs re-reads parallel sessions' live jobs. (Resource reads
    # run on a worker thread, where the refresh returns fresh views without
    # touching the loop-owned registry.)
    for job in state.job_registry.refreshed_jobs():
        items.append(
            {
                "job_id": job.job_id,
                "type": "experiment",
                "sources": [str(source.path) for source in job.sources],
                "status": job.status,
                "completeness": {
                    "declared": job.completeness.declared,
                    "expanded": job.completeness.expanded,
                    "submitted": job.completeness.submitted,
                    "produced": job.completeness.produced,
                    "failed": job.completeness.failed,
                    "cancelled": job.completeness.cancelled,
                    "skipped": job.completeness.skipped,
                },
                "started_at": job.started_at.isoformat(),
                "completed_at": (job.completed_at.isoformat() if job.completed_at else None),
                # The status above is the last one read when this is set.
                **({"record_unread": job.record_unread} if job.record_unread else {}),
            }
        )

    items.sort(key=lambda x: x.get("started_at") or "", reverse=True)
    data = {"jobs": items, "count": len(items)}
    return _make_result(uri_str, json.dumps(data, indent=2))


def _per_run_read_pointer(job_id: str, view: str, state: SessionState) -> str:
    """Why a per-job read has to go somewhere else, for this job.

    Both per-job result routes addressed a single run by job id. Every job is
    an experiment, and an experiment's runs are case-addressed, so the read
    goes to the query that takes a case: ``inspect``'s results query, in the
    route's own ``view``.
    """
    # Resolved and discarded: it raises JobNotFoundError for an id that names
    # nothing, so an unknown job never gets the authoritative-sounding answer
    # below.
    services.resolve_job(job_id, state)
    return (
        f"Job {job_id} is an experiment; its runs are case-addressed. Read one "
        f'with inspect(queries=[{{"kind": "results", "view": "{view}", '
        f'"job_id": "{job_id}", "case_id": ...}}]), or run_index in place of case_id.'
    )


@_router.route("spice://results/{job_id}/signals")
def _read_signals(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Explain where a job's trace names are read from."""
    job_id = params["job_id"]
    data = {
        "job_id": job_id,
        "signals": [],
        "note": _per_run_read_pointer(job_id, "signals", state),
    }
    return _make_result(uri_str, json.dumps(data, indent=2))


@_router.route("spice://results/{job_id}/measurements")
def _read_measurements(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Explain where a job's .MEAS results are read from."""
    job_id = params["job_id"]
    data: dict[str, Any] = {
        "job_id": job_id,
        "measurements": {},
        "note": _per_run_read_pointer(job_id, "measurements", state),
    }
    return _make_result(uri_str, json.dumps(data, indent=2))


@_router.route("spice://recent")
def _read_recent(
    uri_str: str, params: dict[str, str], state: SessionState
) -> types.ReadResourceResult:
    """Summary of recently-touched circuits + persisted job counts per circuit."""
    del params  # recent.json is user-global; the job counts are this store's
    circuits = services.collect_recent_circuits(state.working_dir)
    data = {
        "circuits": circuits,
        "count": len(circuits),
        "note": (
            f"{mcp_call('jobs', {'action': 'status', 'job_id': Unfilled('job_id')})} "
            f"or {mcp_call('jobs', {'action': 'runs', 'job_id': Unfilled('job_id')})} "
            "reads a specific job; interrupted jobs were running when the server last stopped."
        ),
    }
    return _make_result(uri_str, json.dumps(data, indent=2))
