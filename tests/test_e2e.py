"""End-to-end tests that start the real MCP server over stdio and exercise it
as a client would.

These tests launch the server as a subprocess via the MCP SDK's stdio_client,
then use ClientSession to send real MCP protocol messages.  Simulator
detection is disabled, so no simulator is needed — the consolidated tool
surface (schematic authoring, verification, inspection, job control, analysis)
is exercised in its degraded mode, which is where the error quality that an
agent depends on actually shows.

Symbol libraries come from the repo's ``.asy`` fixtures via
``LTSPICE_MCP_SYMBOL_PATHS`` so .asc authoring behaves the same on every host,
with or without LTspice installed.
"""

import asyncio
import json
import os
import sys
import textwrap
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from types import TracebackType
from typing import Any

import anyio
import pytest
import pytest_asyncio
from mcp import types as mcp_types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPDeprecationWarning, MCPError
from mcp.types.version import HANDSHAKE_PROTOCOL_VERSIONS, LATEST_MODERN_VERSION
from pydantic import BaseModel, ConfigDict

from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    REGISTERED_TOOLS,
    SERVED_WITHOUT_RUN_CODE,
    await_until,
    tool_text,
    written,
)
from tests.reply_check import check_mcp_reply, refused_reply

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SYMBOL_FIXTURES = FIXTURES_DIR / "symbols"


class _WireResult(BaseModel):
    """A result parsed with nothing dropped.

    The typed result models ignore fields their protocol revision does not
    declare, so they cannot tell a key the server left out from one the client
    discarded. This keeps whatever arrived, under ``model_extra``.
    """

    model_config = ConfigDict(extra="allow")


#: ``python -m ltspice_mcp``, started once the file its last argument names
#: exists: a server as slow to start as a test chooses.
_HELD_START = (
    "import pathlib, sys, time\n"
    "gate = pathlib.Path(sys.argv.pop())\n"
    "while not gate.exists():\n"
    "    time.sleep(0.01)\n"
    "from ltspice_mcp.main import main\n"
    "main()\n"
)


def _server_params(
    work_dir: Path,
    *,
    run_code: bool = False,
    config: bool = True,
    held_until: Path | None = None,
) -> StdioServerParameters:
    """Build StdioServerParameters that launch ltspice-mcp in *work_dir*
    with no real simulator.

    With ``config=False`` the server is given no config file and looks for
    ``ltspice-mcp.toml`` in *work_dir* itself. ``held_until`` holds the
    server's start until that file exists.
    """
    env = {
        **os.environ,
        "LTSPICE_MCP_WORKING_DIR": str(work_dir),
        "LTSPICE_MCP_ALLOWED_PATHS": str(work_dir),
        # Isolate from any global ``recent.json`` index left over from
        # the developer's local sessions; otherwise tests asserting an
        # empty results list pick up unrelated jobs.
        "LTSPICE_MCP_HOME": str(work_dir),
        # Force "no simulator" code paths regardless of host: this test
        # suite covers the degraded-mode behaviour, and a CI host with
        # ngspice on ``PATH`` would otherwise satisfy auto-detection.
        "LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION": "1",
        # .asc authoring needs symbols, not a simulator: point the server at
        # the fixture symbol set so schematic behaviour is host-independent.
        "LTSPICE_MCP_SYMBOL_PATHS": str(SYMBOL_FIXTURES),
    }
    env.pop("LTSPICE_MCP_CONFIG", None)
    if config:
        path = work_dir / "ltspice-mcp.toml"
        path.write_text(
            textwrap.dedent(f"""\
            [simulator]
            default = "ltspice"
            path = ""

            [security]
            allowed_paths = ["."]

            [simulation]
            max_parallel = 1
            timeout = 10.0

            [tools]
            run_code = {"true" if run_code else "false"}

            [logging]
            level = "DEBUG"
        """)
        )
        env["LTSPICE_MCP_CONFIG"] = str(path)
    args = ["-c", _HELD_START, str(held_until)] if held_until else ["-m", "ltspice_mcp"]
    return StdioServerParameters(command=sys.executable, args=args, env=env, cwd=str(work_dir))


class _CheckedSession(ClientSession):
    """A client session that holds every tool result it receives to the reply
    rules, as it arrived over the wire."""

    async def call_tool(self, name: str, *args: Any, **kwargs: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
        result = await super().call_tool(name, *args, **kwargs)
        if isinstance(result, mcp_types.CallToolResult):
            check_mcp_reply(name, result, door="wire")
        return result


@asynccontextmanager
async def _connect(
    params: StdioServerParameters, *, received: Callable[[Any], Any] = lambda stream: stream
) -> AsyncIterator[ClientSession]:
    """A client session to the server ``params`` starts, not yet negotiated,
    that checks each tool result it receives (:class:`_CheckedSession`).
    ``received`` wraps the stream the session reads, for a test that changes
    what arrives.

    Each request waits up to ``LIVENESS_S`` for its reply. The SDK waits with
    no limit by default, so a server that never answered would hold the test
    until the job's own timeout.
    """
    async with (
        stdio_client(params) as (read_stream, write_stream),
        _CheckedSession(
            received(read_stream), write_stream, read_timeout_seconds=LIVENESS_S
        ) as session,
    ):
        yield session


class _TextChangedOnTheWire:
    """A session's read stream that adds a space to the text block of each
    tool result as it arrives, so the text no longer is its data."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def last_context(self) -> Any:
        return getattr(self._inner, "last_context", None)

    async def receive(self) -> Any:
        item = await self._inner.receive()
        message = getattr(item, "message", None)
        result = getattr(message, "result", None)
        if isinstance(result, dict) and "structuredContent" in result:
            content = result.get("content") or []
            if content and content[-1].get("type") == "text":
                content[-1]["text"] += " "
        return item

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __aiter__(self) -> "_TextChangedOnTheWire":
        return self

    async def __anext__(self) -> Any:
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def __aenter__(self) -> "_TextChangedOnTheWire":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


async def test_a_tool_result_whose_text_is_not_its_data_on_the_wire_is_refused(work_dir: Path):
    """The session every end-to-end test connects with checks each tool
    result as it arrived: a real server's reply, its text block changed on
    the way, is refused."""
    async with _connect(_server_params(work_dir), received=_TextChangedOnTheWire) as session:
        await session.initialize()
        with refused_reply("not its structuredContent serialized"):
            await session.call_tool("inspect", {"queries": [{"kind": "guide"}]})


async def _discover(session: ClientSession) -> mcp_types.DiscoverResult:
    """``session.discover()``, waiting up to ``LIVENESS_S`` for the reply.

    The SDK gives up on ``server/discover`` after a fixed time of its own,
    which a server still starting on a loaded machine can take longer than.
    The server still answers a probe the SDK gave up on, so asking again
    waits on the same server.
    """
    async with asyncio.timeout(LIVENESS_S):
        while True:
            try:
                return await session.discover()
            except MCPError as exc:
                if exc.code != mcp_types.REQUEST_TIMEOUT:
                    raise


@asynccontextmanager
async def mcp_session(work_dir: Path, *, run_code: bool = False) -> AsyncIterator[ClientSession]:
    """Open a live MCP client session connected to the server."""
    params = _server_params(work_dir, run_code=run_code)
    async with _connect(params) as session:
        init = await session.initialize()
        assert init.server_info.name == "ltspice-mcp"
        yield session


# Every test in this module runs on one module-scoped event loop, because a
# module-scoped async fixture may not outlive the loop its consumers run on.
pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture(scope="module")
def shared_work_dir(tmp_path_factory) -> Path:
    """One working directory behind the shared sessions below.

    Booting ``python -m ltspice_mcp`` over stdio is essentially the whole cost
    of this module, so a test shares a server unless it cannot: one may write a
    file of its own name here and read it back, but a test that asserts what
    else the directory or the server holds, edits sheets, starts a job, or
    needs another configuration keeps its own ``tmp_path`` and its own session.
    """
    return tmp_path_factory.mktemp("e2e-shared")


@asynccontextmanager
async def _held_open(
    open_session: Callable[[], AbstractAsyncContextManager[ClientSession]],
) -> AsyncIterator[ClientSession]:
    """Hold one client session open for a whole module.

    The connection's cancel scope has to be entered and left in the SAME task,
    and a module-scoped fixture is resumed in whichever test's task happens to
    finalize it. So the connection is owned by a task of its own that lives
    exactly as long as the fixture; the fixture only hands out the session and
    then asks that task to finish.
    """
    ready: asyncio.Future[ClientSession] = asyncio.get_running_loop().create_future()
    finish = asyncio.Event()

    async def own() -> None:
        try:
            async with open_session() as session:
                ready.set_result(session)
                await finish.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise

    task = asyncio.create_task(own())
    try:
        yield await ready
    finally:
        finish.set()
        await task


@asynccontextmanager
async def _modern_session(
    work_dir: Path, *, held_until: Path | None = None
) -> AsyncIterator[ClientSession]:
    """A 2026-07-28 connection: ``server/discover``, no handshake."""
    params = _server_params(work_dir, held_until=held_until)
    async with _connect(params) as session:
        await _discover(session)
        yield session


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared_session(shared_work_dir: Path) -> AsyncIterator[ClientSession]:
    """One handshake connection for the read-only protocol assertions."""
    async with _held_open(lambda: mcp_session(shared_work_dir)) as session:
        yield session


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def shared_modern_session(shared_work_dir: Path) -> AsyncIterator[ClientSession]:
    """The same, on a 2026-07-28 connection."""
    async with _held_open(lambda: _modern_session(shared_work_dir)) as session:
        yield session


def _data(result) -> dict:
    """Extract structuredContent, asserting the tool actually emitted one."""
    assert result.structured_content is not None, (
        f"no structuredContent: {tool_text(result)[:200]}"
    )
    return result.structured_content


def _assert_tool_error(result, expected_substring: str):
    """Assert the tool returned an error with is_error=True containing expected_substring.

    Every tool failure — a rejected argument, a sandbox violation, an
    unexpected exception — comes back in the result with is_error set, not as
    a JSON-RPC error, so the calling model can read it and correct itself.
    """
    assert result.is_error, f"Expected is_error=True but got success: {tool_text(result)[:200]}"
    text = tool_text(result)
    assert expected_substring.lower() in text.lower(), (
        f"Expected '{expected_substring}' in error text: {text[:200]}"
    )


# Standard netlist content — valid for spicelib (must have * title line)
RC_NETLIST = (
    "* RC Low-Pass Filter\nR1 in out 1k\nC1 out 0 100n\nV1 in 0 AC 1\n.ac dec 100 1 1Meg\n"
)

# Two resistors in series, wired at the top, the lower R2 pin grounded — the
# smallest batch that exercises placement, routing and labelling in one call.
DIVIDER_OPS = [
    {"op": "add_component", "reference": "R1", "symbol": "res", "x": 400, "y": 300},
    {"op": "add_component", "reference": "R2", "symbol": "res", "x": 700, "y": 300},
    {
        "op": "wire_pins",
        "from_pin": "R1.1",
        "to_pin": "R2.1",
        "waypoints": [{"x": 400, "y": 200}, {"x": 700, "y": 200}],
    },
    {"op": "add_net_label", "net": "0", "pin": "R2.2"},
]


# ---------------------------------------------------------------------------
# 1. Server lifecycle & discovery
# ---------------------------------------------------------------------------


class TestServerLifecycle:
    async def test_initialize_reports_capabilities(self, shared_session: ClientSession):
        caps = shared_session.server_capabilities
        assert caps is not None
        assert caps.tools is not None
        assert caps.resources is not None
        assert caps.prompts is not None  # workflow-starter prompts
        # The logging capability is deprecated as of 2026-07-28 and this
        # server does not serve it, so it must not be advertised either.
        assert caps.logging is None

    async def test_set_logging_level_is_not_served(self, shared_session: ClientSession):
        # Dropping the capability means dropping the request that went with
        # it: a client that asks anyway gets method-not-found, not silence.
        with pytest.warns(MCPDeprecationWarning), pytest.raises(MCPError) as excinfo:
            await shared_session.set_logging_level("info")
        assert excinfo.value.code == mcp_types.METHOD_NOT_FOUND

    async def test_initialize_reports_package_version_and_active_simulator(
        self, shared_session: ClientSession
    ):
        # A real handshake must carry the ltspice-mcp package version (not the
        # mcp SDK version), and instructions naming the detected simulators.
        from importlib.metadata import version as pkg_version

        init = await shared_session.initialize()  # the session keeps the handshake's result
        assert init.server_info.version == pkg_version("ltspice-mcp")
        # Detection is disabled in this harness -> the no-simulator line.
        assert init.instructions is not None
        assert "No SPICE simulator detected" in init.instructions

    async def test_discover_reports_capabilities_and_active_simulator(
        self, shared_modern_session: ClientSession
    ):
        # The 2026-07-28 revision has no initialize handshake: a client asks
        # server/discover instead, and the instructions must be built from the
        # same live state the handshake reads — not from a snapshot taken
        # before the server detected its simulators.
        result = await shared_modern_session.discover()
        assert LATEST_MODERN_VERSION in result.supported_versions
        assert result.capabilities.tools is not None
        assert result.capabilities.resources is not None
        assert result.capabilities.prompts is not None
        assert result.capabilities.logging is None
        assert result.instructions is not None
        # Detection is disabled in this harness -> the no-simulator line.
        assert "No SPICE simulator detected" in result.instructions

    async def test_discover_waits_for_a_server_still_starting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # On a loaded machine the server can take longer to start than the SDK
        # waits for server/discover. Here the server starts only once the SDK
        # has given up on a probe, and the session still connects.
        gate = tmp_path / "start"
        send_discover = ClientSession.send_discover

        async def opening_the_gate(self: ClientSession, version: str) -> dict[str, Any]:
            try:
                return await send_discover(self, version)
            except MCPError:
                gate.touch()
                raise

        monkeypatch.setattr(ClientSession, "send_discover", opening_the_gate)
        # timing: the SDK's own limit on one probe, shortened so that a probe
        # is given up on while the server is held
        monkeypatch.setattr("mcp.client.session.DISCOVER_TIMEOUT_SECONDS", 0.2)
        async with _modern_session(tmp_path, held_until=gate) as session:
            result = await session.discover()
        assert LATEST_MODERN_VERSION in result.supported_versions

    async def test_server_name_override_via_env(self, tmp_path):
        # The alias packages (circuit-mcp/ngspice-mcp) set LTSPICE_MCP_SERVER_NAME
        # so the handshake identifies as the alias, not the canonical name.
        params = _server_params(tmp_path)
        assert params.env is not None
        params.env["LTSPICE_MCP_SERVER_NAME"] = "circuit-mcp"
        async with _connect(params) as session:
            init = await session.initialize()
            assert init.server_info.name == "circuit-mcp"

    async def test_config_written_lazily_on_first_tool_call(self, tmp_path):
        # The server boots in whatever directory the MCP client launched it
        # from, so it must NOT drop a config file there just for starting up
        # (that litters every unrelated project folder of plugin users). The
        # default config appears only once a tool is actually used.
        params = _server_params(tmp_path, config=False)
        config_file = tmp_path / "ltspice-mcp.toml"
        async with _connect(params) as session:
            await session.initialize()
            assert not config_file.exists(), "startup must not write a config file"
            await session.call_tool("inspect", {"queries": [{"kind": "capabilities"}]})
            assert config_file.exists(), "first tool call should write the default config"

    async def test_prompts_list_and_get(self, shared_session: ClientSession):
        listed = await shared_session.list_prompts()
        names = {p.name for p in listed.prompts}
        assert {"characterize_filter", "run_and_plot", "step_response"} <= names
        got = await shared_session.get_prompt("characterize_filter", {"path": "rc.cir"})
        assert got.messages
        content = got.messages[0].content
        assert isinstance(content, mcp_types.TextContent)
        assert "rc.cir" in content.text

    async def test_list_tools_is_exactly_the_consolidated_surface(
        self, shared_session: ClientSession
    ):
        """With run_code switched off (as these sessions run), the wire answers
        every other registered tool and nothing else."""
        result = await shared_session.list_tools()
        names = {t.name for t in result.tools}
        assert names == set(SERVED_WITHOUT_RUN_CODE)
        # Each carries a display title, and none of them is the wire name.
        for tool in result.tools:
            assert tool.title and tool.title != tool.name

    async def test_listings_advertise_how_long_they_stay_fresh(
        self, shared_modern_session: ClientSession
    ):
        """The tool, resource and prompt listings are built once at startup and
        never change while the process runs, so the server tells the client how
        long it may hold onto one instead of re-listing every turn.

        Sent on a 2026-07-28 connection, where the freshness fields exist. The
        older handshake has nowhere to carry them, so it is unaffected.
        """
        for result in (
            await shared_modern_session.list_tools(),
            await shared_modern_session.list_resources(),
            await shared_modern_session.list_resource_templates(),
            await shared_modern_session.list_prompts(),
        ):
            assert result.ttl_ms > 0, f"{type(result).__name__} is advertised as never fresh"
            # Every listing is shaped by this server's own sandbox and
            # configuration, so it must not be served from a shared cache.
            assert result.cache_scope == "private"
        # One of them off the raw result as well. This is what makes the
        # handshake-era test below discriminating: the same unparsed read
        # finds the key here and must not find it there.
        wire = await shared_modern_session.send_request(
            mcp_types.ListToolsRequest(params=None), _WireResult
        )
        assert (wire.model_extra or {}).get("ttlMs")

    async def test_the_freshness_hint_stays_off_a_handshake_connection(
        self, shared_session: ClientSession
    ):
        """A client on an older revision has no field to read it from, so the
        hint must not reach the wire there.

        Read off the raw result rather than the parsed one: ``ttl_ms`` defaults
        to 0 client-side and ``ListToolsResult`` ignores fields it does not
        know, so a parsed 0 says nothing about whether the server sent the key
        or the client dropped it.
        """
        assert shared_session.protocol_version in HANDSHAKE_PROTOCOL_VERSIONS
        wire = await shared_session.send_request(
            mcp_types.ListToolsRequest(params=None),
            _WireResult,
        )
        sent = wire.model_extra or {}
        assert sent.get("tools"), "the raw result did not carry the tool list"
        assert "ttlMs" not in sent
        assert "cacheScope" not in sent

    async def test_reading_a_resource_is_not_advertised_as_cacheable(
        self, shared_modern_session: ClientSession, shared_work_dir: Path
    ):
        """A resource's content changes under the client — a netlist is edited,
        a job finishes — so a read is stale the moment it is answered."""
        (shared_work_dir / "circuit.cir").write_text("* Test\nR1 a b 1k\n.END\n")
        result = await shared_modern_session.read_resource("spice://netlists/circuit.cir")
        assert result.ttl_ms == 0

    async def test_plot_waveform_declares_ui_resource_over_protocol(
        self, shared_session: ClientSession
    ):
        # The MCP Apps UI link must survive the wire as _meta on the tool
        # declaration (serialized by alias), or an apps host never fetches the
        # renderer. Verify the round-tripped tool carries it.
        result = await shared_session.list_tools()
        plot = next(t for t in result.tools if t.name == "plot_waveform")
        assert plot.meta == {"ui": {"resourceUri": "ui://ltspice-mcp/plot"}}

    async def test_ping(self, shared_session: ClientSession):
        result = await shared_session.send_ping()
        assert result is not None


# ---------------------------------------------------------------------------
# 2. Schematic authoring — edit_schematic / verify_circuit round trip
# ---------------------------------------------------------------------------


class TestSchematicTools:
    async def test_blank_build_commits_and_reports_geometry(self, tmp_path):
        """A base:"blank" op batch writes the sheet and returns the geometry
        the model acts on: sha, wiring metric, touched pins."""
        async with mcp_session(tmp_path) as session:
            result = await session.call_tool(
                "edit_schematic",
                {"path": "divider.asc", "base": "blank", "ops": DIVIDER_OPS},
            )
            assert not result.is_error, tool_text(result)
            data = _data(result)
            assert data["outcome"] == "complete"
            assert data["commit_state"] == "committed"
            assert (tmp_path / "divider.asc").exists()
            # Only a stage that did not complete is listed.
            assert "stages" not in data
            # The counts are in 'wiring'; the hint does not restate them.
            assert data["hint"].startswith("Committed.")
            assert "pins" not in data["hint"]

            wiring = data["wiring"]
            assert wiring["pins_total"] == 4
            assert wiring["pins_wired"] == 2
            assert wiring["pins_label_only"] == 1
            assert wiring["label_only_pins"]["items"][0]["net"] == "0"

            touched = {item["ref"] for item in data["views"]["touched"]["items"]}
            assert touched == {"R1", "R2"}

    async def test_edit_requires_the_revision_it_was_written_against(self, tmp_path):
        """An existing sheet needs expected_sha256; a stale one is refused and
        nothing is written."""
        async with mcp_session(tmp_path) as session:
            first = _data(
                await session.call_tool(
                    "edit_schematic",
                    {"path": "guarded.asc", "base": "blank", "ops": DIVIDER_OPS},
                )
            )
            committed = (tmp_path / "guarded.asc").read_bytes()
            add_c1 = [
                {"op": "add_component", "reference": "C1", "symbol": "cap", "x": 900, "y": 300}
            ]

            stale = await session.call_tool(
                "edit_schematic",
                {
                    "path": "guarded.asc",
                    "ops": add_c1,
                    "expected_sha256": "0" * 64,
                },
            )
            assert _data(stale)["error"]["code"] == "revision_conflict"
            assert (tmp_path / "guarded.asc").read_bytes() == committed

            fresh = await session.call_tool(
                "edit_schematic",
                {
                    "path": "guarded.asc",
                    "ops": add_c1,
                    "expected_sha256": first["sha256"],
                },
            )
            assert _data(fresh)["commit_state"] == "committed"

    async def test_unresolvable_symbol_aborts_the_transaction_structurally(self, tmp_path):
        """A symbol the library cannot supply fails as structured op output —
        named op, named symbol, nothing written — not as a bare exception."""
        async with mcp_session(tmp_path) as session:
            result = await session.call_tool(
                "edit_schematic",
                {
                    "path": "nosym.asc",
                    "base": "blank",
                    "ops": [
                        {
                            "op": "add_component",
                            "reference": "U1",
                            "symbol": "definitely_not_a_symbol",
                            "x": 400,
                            "y": 300,
                        }
                    ],
                },
            )
            data = _data(result)
            assert data["outcome"] == "failed"
            assert data["commit_state"] == "not_committed"
            assert data["error"]["code"] == "op_failed"
            assert data["failures"][0]["op"] == "add_component"
            assert "definitely_not_a_symbol" in data["failures"][0]["error"]
            assert not (tmp_path / "nosym.asc").exists()

    async def test_verify_circuit_reports_schematic_findings_and_scene(self, tmp_path):
        """verify_circuit over the wire names the layout facts of the sheet it
        was given, and says which checks it could not run."""
        async with mcp_session(tmp_path) as session:
            await session.call_tool(
                "edit_schematic",
                {"path": "checked.asc", "base": "blank", "ops": DIVIDER_OPS},
            )
            result = await session.call_tool("verify_circuit", {"path": "checked.asc"})
            assert not result.is_error, tool_text(result)
            data = _data(result)
            assert data["kind"] == "asc"
            assert "symbols" in data["checks_run"]
            # R1.2 is deliberately left dangling by DIVIDER_OPS.
            assert [f["rule_id"] for f in data["findings"]] == ["floating_pin"]
            assert data["findings"][0]["subject"] == "R1"
            assert data["scene"]["symbols"] == 2
            # No LTspice in this harness -> the exporter-backed check is skipped
            # with a reason rather than silently passing.
            skipped = {item["check"]: item["reason"] for item in data["checks_skipped"]}
            assert "export" in skipped

    async def test_verify_circuit_lints_a_netlist(self, tmp_path):
        (tmp_path / "rc.cir").write_text(RC_NETLIST)
        async with mcp_session(tmp_path) as session:
            result = await session.call_tool("verify_circuit", {"path": "rc.cir"})
            assert not result.is_error, tool_text(result)
            data = _data(result)
            assert data["kind"] == "netlist"
            # The preflight runs where a simulator is detected; with none, a
            # run is refused and its row says so.
            skipped = {item["check"]: item["reason"] for item in data["checks_skipped"]}
            ran_preflight = "preflight" not in skipped
            assert data["checks_run"] == ["syntax", "quality"] + (
                ["preflight"] if ran_preflight else []
            )
            assert data["outcome"] == "complete"


# ---------------------------------------------------------------------------
# 3. Security — path escape
# ---------------------------------------------------------------------------


class TestSecurity:
    async def test_path_traversal_blocked(self, shared_session: ClientSession):
        result = await shared_session.call_tool("verify_circuit", {"path": "../../../etc/passwd"})
        _assert_tool_error(result, "outside allowed directories")
        finding = _data(result)["findings"][0]
        assert finding["rule_id"] == "path_denied"

    async def test_absolute_path_outside_sandbox_blocked(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        result = await shared_session.call_tool("verify_circuit", {"path": "/etc/passwd"})
        _assert_tool_error(result, "outside allowed directories")
        # The guidance must name the roots that ARE allowed, or the caller
        # cannot tell where to put the file instead. Read the structured
        # hint: the text block is JSON, which escapes a Windows path's
        # backslashes.
        assert str(shared_work_dir) in _data(result)["hint"]

    async def test_analyze_results_source_outside_sandbox_blocked(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        """A raw path is a path: the batched read plane enforces the sandbox and
        reports the refusal per source rather than reading the file."""
        result = await shared_session.call_tool(
            "analyze_results",
            {
                "sources": [{"path": "/etc/passwd", "label": "outside"}],
                "recipes": [{"key": "s", "metric": "summary"}],
            },
        )
        data = _data(result)
        assert data["coverage"]["runs_analyzed"] == 0
        missing = data["coverage"]["missing_cases"]["items"][0]
        assert missing["label"] == "outside"
        assert missing["code"] == "path_denied"
        assert "outside allowed directories" in missing["detail"]
        assert str(shared_work_dir) in missing["detail"]
        assert "[security] allowed_paths" in missing["hint"]

    async def test_verify_nonexistent_file_errors(self, shared_session: ClientSession):
        result = await shared_session.call_tool("verify_circuit", {"path": "does_not_exist.cir"})
        _assert_tool_error(result, "Circuit file not found")
        assert _data(result)["error"]["code"] == "circuit_not_found"


# ---------------------------------------------------------------------------
# 4. Execute plane (degraded mode — no simulator)
# ---------------------------------------------------------------------------


class TestSimulationDegraded:
    async def test_run_experiments_reports_no_simulator_with_recovery(self, tmp_path):
        (tmp_path / "sim.cir").write_text("* Test\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n")
        async with mcp_session(tmp_path) as session:
            result = await session.call_tool(
                "run_experiments",
                {
                    "request_id": "e2e-no-sim",
                    "circuits": [{"path": "sim.cir", "id": "dut"}],
                    "execution": {"wait_s": 0},
                },
            )
            _assert_tool_error(result, "No SPICE simulator detected")
            # Naming the knob is the whole value of the degraded-mode error: an
            # agent that only learns "it failed" installs nothing and retries.
            text = tool_text(result)
            assert "LTSPICE_MCP_SIMULATOR_EXE" in text
            assert "restart" in text.lower()
            data = _data(result)
            assert data["outcome"] == "failed"
            assert data["error"]["code"] == "submission_failed"
            assert data["error"]["commit_state"] == "not_started"
            assert data["completeness"]["submitted"] == 0

    async def test_jobs_list_empty(self, tmp_path):
        # Its own server: the list also names the circuits other calls touched.
        async with mcp_session(tmp_path) as session:
            result = await session.call_tool("jobs", {"action": "list"})
            assert not result.is_error
            data = _data(result)
            assert data["action"] == "list"
            assert data["outcome"] == "complete"
            assert "items" not in data["circuits"]
            assert data["circuits"]["total"] == 0

    async def test_jobs_status_nonexistent_returns_job_not_found(
        self, shared_session: ClientSession
    ):
        result = await shared_session.call_tool(
            "jobs", {"action": "status", "job_id": "nonexistent-123"}
        )
        _assert_tool_error(result, "Job not found: nonexistent-123")
        data = _data(result)
        assert data["action"] == "status"
        assert data["error"]["code"] == "job_not_found"
        assert "retryable" not in data["error"]
        assert "nonexistent-123" in data["error"]["message"]
        assert "nonexistent-123" not in data["hint"]

    async def test_jobs_cancel_nonexistent_returns_job_not_found(
        self, shared_session: ClientSession
    ):
        result = await shared_session.call_tool(
            "jobs", {"action": "cancel", "job_id": "nonexistent-456"}
        )
        _assert_tool_error(result, "Job not found: nonexistent-456")
        assert _data(result)["error"]["code"] == "job_not_found"


# ---------------------------------------------------------------------------
# 5. Analysis plane — verify specific error messages
# ---------------------------------------------------------------------------


class TestAnalysisDegraded:
    async def test_missing_raw_file_is_reported_as_missing_coverage(
        self, shared_session: ClientSession
    ):
        """A path with no file names nothing to read: a coverage row naming the
        file, coded and hinted as every tool reports a missing result, not a
        silent empty result."""
        result = await shared_session.call_tool(
            "analyze_results",
            {
                "sources": [{"path": "missing.raw", "label": "dut"}],
                "recipes": [{"key": "s", "metric": "summary"}],
            },
        )
        assert not result.is_error
        data = _data(result)
        assert data["outcome"] == "partial"
        assert data["coverage"]["runs_analyzed"] == 0
        assert data.get("failures", []) == []
        missing = data["coverage"]["missing_cases"]["items"][0]
        assert missing["code"] == "result_file_not_found"
        assert "missing.raw" in missing["detail"]
        assert missing["hint"]

    async def test_missing_job_source_is_reported_as_missing_coverage(
        self, shared_session: ClientSession
    ):
        result = await shared_session.call_tool(
            "analyze_results",
            {
                "sources": [{"job_id": "no-such-job", "label": "j"}],
                "recipes": [{"key": "s", "metric": "summary"}],
            },
        )
        data = _data(result)
        missing = data["coverage"]["missing_cases"]["items"][0]
        assert missing["label"] == "j"
        # The id it could not resolve is the fact; the sentence is not.
        assert "no-such-job" in missing["detail"]
        assert "not found" in missing["detail"]


# ---------------------------------------------------------------------------
# 6. Inspect — capabilities report (the degraded-mode status surface)
# ---------------------------------------------------------------------------


class TestInspectCapabilities:
    async def test_capabilities_reports_degraded_simulator_state(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        result = await shared_session.call_tool("inspect", {"queries": [{"kind": "capabilities"}]})
        assert not result.is_error, tool_text(result)
        data = _data(result)
        assert data["ok_count"] == 1
        caps = data["results"][0]["data"]
        # Degraded mode is no longer an empty map: every known simulator
        # appears as unavailable WITH the remediation naming the exact
        # config key that would turn it on — the self-diagnosis surface
        # this state exists for.
        assert caps["simulators"], "degraded state must still list known simulators"
        for name, info in caps["simulators"].items():
            assert info["available"] is False, name
            # Not selectable either, which available: false already says.
            assert "selectable" not in info, name
            assert info["remediation"]["config_key"] == "simulator.path"
            # A family this host cannot run says so in place of a restart.
            expected = info.get("refusal") or "restart"
            assert expected in info["remediation"]["action"], name
        assert caps["config_path"].endswith("ltspice-mcp.toml")
        assert caps["python"]["executable"]
        # No simulator was detected, so there is no default to name.
        assert "default_simulator" not in caps
        assert caps["tool_profile"] == "consolidated"
        assert caps["python_api"]["open"] == f"Api(working_dir={str(shared_work_dir)!r})"
        assert caps["allowed_paths"] == [str(shared_work_dir)]
        assert caps["limits"]["max_parallel_sims"] == 1
        assert caps["limits"]["export_timeout_s"] == 10.0
        # No [simulation] run_timeout: a case without its own bound is unbounded,
        # and the report names no bound.
        assert "run_timeout_s" not in caps["limits"]


# ---------------------------------------------------------------------------
# 6b. run_code — the exec tool, served only when the operator turned it on
# ---------------------------------------------------------------------------


#: A run_code call may first start the worker, which imports the Python API.
_RUN_CODE_S = 2 * LIVENESS_S


class TestRunCode:
    async def test_switched_off_the_name_is_unknown(self, shared_session: ClientSession):
        # Not a tool result flagged as an error: a name the session does not
        # serve is a lookup failure, answered as an invalid-params error.
        with pytest.raises(MCPError, match="Unknown tool: run_code"):
            await shared_session.call_tool("run_code", {"code": "1"})

    async def test_on_the_tool_is_advertised_last_and_runs_with_the_engine(self, tmp_path):
        async with mcp_session(tmp_path, run_code=True) as session:
            names = [t.name for t in (await session.list_tools()).tools]
            assert set(names) == set(REGISTERED_TOOLS)
            assert names[-1] == "run_code"
            caps = _data(
                await session.call_tool("inspect", {"queries": [{"kind": "capabilities"}]})
            )["results"][0]["data"]
            assert caps["python_api"]["run_code"]["enabled"] is True
            result = await session.call_tool(
                "run_code",
                {
                    "code": "print(api.inspect(queries=[{'kind': 'capabilities'}])['ok_count'])\n6 * 7"
                },
                read_timeout_seconds=_RUN_CODE_S,
            )
            assert not result.is_error, tool_text(result)
            reply = _data(result)
            assert reply["status"] == "ok"
            assert reply["stdout"] == "1\n"
            assert reply["result"] == "42"

    @pytest.mark.skipif(os.name == "nt", reason="the graceful interrupt is POSIX-only")
    async def test_a_cancelled_call_leaves_the_worker_usable(self, tmp_path):
        async with mcp_session(tmp_path, run_code=True) as session:
            warm = await session.call_tool(
                "run_code", {"code": "1"}, read_timeout_seconds=_RUN_CODE_S
            )
            assert _data(warm)["status"] == "ok"
            pid = _data(warm)["worker_pid"]
            started = tmp_path / "started"
            snippet = (
                f"import pathlib, time\npathlib.Path({str(started)!r}).write_text('1')\n"
                "time.sleep(30)"
            )
            task = asyncio.ensure_future(
                session.call_tool("run_code", {"code": snippet}, read_timeout_seconds=_RUN_CODE_S)
            )
            # The cancel must interrupt the snippet's sleep, not arrive before it.
            await await_until(written(started, str.strip), what="the snippet to start")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Abandoning the request sent notifications/cancelled; the server
            # interrupted the snippet. A call inside that window is busy.
            async def served() -> dict | None:
                reply = _data(
                    await session.call_tool(
                        "run_code", {"code": "2 + 2"}, read_timeout_seconds=_RUN_CODE_S
                    )
                )
                return None if reply["status"] == "busy" else reply

            reply = await await_until(
                served, what="the interrupted worker to be served", interval_s=0.05
            )
            assert reply["status"] == "ok"
            assert reply["result"] == "4"
            assert reply["worker_pid"] == pid


# ---------------------------------------------------------------------------
# 7. Resources — verify data content
# ---------------------------------------------------------------------------


class TestResources:
    async def test_list_resources_returns_static_set(self, shared_session: ClientSession):
        result = await shared_session.list_resources()
        resources = {r.name: r for r in result.resources}
        assert len(resources) == 7
        assert set(resources.keys()) == {
            "netlists",
            "results",
            "config",
            "recent",
            "plot_widget",
            "guide",
            "capabilities",
        }
        assert str(resources["config"].uri) == "spice://config"
        assert str(resources["recent"].uri) == "spice://recent"
        assert str(resources["guide"].uri) == "spice://guide"
        assert str(resources["capabilities"].uri) == "spice://capabilities"

    async def test_list_resource_templates_returns_five(self, shared_session: ClientSession):
        result = await shared_session.list_resource_templates()
        templates = {t.name for t in result.resource_templates}
        assert templates == {
            "family_capabilities",
            "guide_section",
            "netlist_content",
            "job_signals",
            "job_measurements",
        }

    async def test_read_ui_widget_resource_over_protocol(self, shared_session: ClientSession):
        # The MCP Apps renderer is served under the ui:// scheme — exercise the
        # full SDK read path for a non-ltspice scheme end to end.
        result = await shared_session.read_resource("ui://ltspice-mcp/plot")
        entry = result.contents[0]
        assert entry.mime_type == "text/html;profile=mcp-app"
        assert "globalThis.ExtApps" in entry.text  # type: ignore[union-attr]

    async def test_read_config_resource_has_correct_fields(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        result = await shared_session.read_resource("spice://config")
        data = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        assert data["working_dir"] == str(shared_work_dir)
        assert isinstance(data["allowed_paths"], list)
        assert data["detected_simulators"] == []
        assert data["default_simulator"] is None
        assert data["max_parallel_sims"] == 1
        assert data["default_timeout"] == 10.0
        assert data["run_timeout"] is None
        assert data["log_level"] == "DEBUG"

    async def test_read_netlists_lists_cir_files_only(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        (shared_work_dir / "listed.cir").write_text("* Test\nR1 a b 1k\n.END\n")
        (shared_work_dir / "notes.txt").write_text("not a netlist")
        result = await shared_session.read_resource("spice://netlists/")
        data = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        names = [n["name"] for n in data["netlists"]]
        assert "listed.cir" in names
        assert "notes.txt" not in names
        assert "ltspice-mcp.toml" not in names
        assert data["count"] == len(data["netlists"])

    async def test_read_netlist_content_via_resource_template(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        netlist_text = "* My Circuit\nR1 a b 1k\nC1 b 0 10n\n.END\n"
        (shared_work_dir / "mycirc.cir").write_text(netlist_text, newline="\n")
        result = await shared_session.read_resource("spice://netlists/mycirc.cir")
        content = result.contents[0].text  # type: ignore[union-attr]
        assert content == netlist_text

    async def test_read_results_empty(self, shared_session: ClientSession):
        result = await shared_session.read_resource("spice://results/")
        data = json.loads(result.contents[0].text)  # type: ignore[union-attr]
        assert data == {"count": 0, "jobs": []}

    async def test_unknown_resource_uri_is_an_invalid_parameter(
        self, shared_session: ClientSession
    ):
        # A URI naming no resource this server serves is a protocol error, not
        # empty contents. 2026-07-28 dropped the separate resource-not-found
        # code that earlier revisions used, so it is an invalid parameter.
        with pytest.raises(MCPError) as excinfo:
            await shared_session.read_resource("spice://no-such-resource")
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        assert "Unknown resource URI" in excinfo.value.message

    async def test_reading_a_netlist_outside_the_sandbox_is_refused(
        self, shared_session: ClientSession
    ):
        # The sandbox wall applies to resource reads too, and the refusal must
        # carry the same recovery guidance the tool path gives.
        with pytest.raises(MCPError) as excinfo:
            await shared_session.read_resource("spice://netlists/..%2F..%2Fetc%2Fpasswd")
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        assert "LTSPICE_MCP_ALLOWED_PATHS" in excinfo.value.message


# ---------------------------------------------------------------------------
# 8. Error handling — precise error classification
# ---------------------------------------------------------------------------


class TestErrorHandling:
    async def test_unknown_tool_raises_invalid_params(self, shared_session: ClientSession):
        """Calling a name the server does not have is a lookup failure, so it
        comes back as a JSON-RPC invalid-params error naming the available
        tools — not as an error-flagged result from a tool that does not
        exist."""
        with pytest.raises(MCPError) as excinfo:
            await shared_session.call_tool("totally_fake_tool", {})
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        message = excinfo.value.message
        assert "totally_fake_tool" in message
        for tool in (await shared_session.list_tools()).tools:
            assert tool.name in message

    async def test_missing_required_arg_returns_validation_error(
        self, shared_session: ClientSession
    ):
        result = await shared_session.call_tool(
            "run_experiments", {"request_id": "e2e-no-circuits"}
        )
        assert result.is_error
        text = tool_text(result)
        assert text.startswith("Invalid arguments for run_experiments:")
        assert "circuits" in text

    async def test_unknown_op_kind_rejected_by_schema(
        self, shared_session: ClientSession, shared_work_dir: Path
    ):
        result = await shared_session.call_tool(
            "edit_schematic",
            {"path": "bad.asc", "base": "blank", "ops": [{"op": "not_an_op"}]},
        )
        assert result.is_error
        assert tool_text(result).startswith("Invalid arguments for edit_schematic:")
        assert not (shared_work_dir / "bad.asc").exists()

    async def test_a_bad_field_inside_a_known_op_gets_that_ops_reference(
        self, shared_session: ClientSession
    ):
        op = {
            "op": "add_component",
            "reference": "R1",
            "symbol": "res",
            "x": 0,
            "y": 0,
            "bogus": 1,
        }
        result = await shared_session.call_tool(
            "edit_schematic", {"path": "bad.asc", "base": "blank", "ops": [op]}
        )
        assert result.is_error
        text = tool_text(result)
        assert "bogus" in text
        assert "Reference for add_component:" in text

    async def test_unknown_jobs_action_names_the_legal_set(self, shared_session: ClientSession):
        result = await shared_session.call_tool("jobs", {"action": "frobnicate"})
        assert result.is_error
        text = tool_text(result)
        assert text.startswith("Invalid arguments for jobs:")
        for action in ("status", "wait", "cancel", "list", "runs"):
            assert action in text

    async def test_jobs_status_without_an_identifier_errors(self, shared_session: ClientSession):
        result = await shared_session.call_tool("jobs", {"action": "status"})
        _assert_tool_error(result, "requires job_id or request_id")
