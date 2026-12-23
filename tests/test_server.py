"""Tests for server.py — error hints, asc editor configuration, and dispatch."""

import io
import re
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mcp import types as mcp_types
from mcp.shared.exceptions import MCPError

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.engine import configure_asc_editor
from ltspice_mcp.errors import (
    LibraryError,
    LTSpiceMCPError,
    NetlistError,
    PathSecurityError,
    hint_for_type,
)
from ltspice_mcp.server import (
    CONSOLIDATED_INSTRUCTIONS,
    GUIDE_REMINDER,
    _invoke,
    _with_serialized_text,
    build_instructions,
    call_tool,
    list_resources,
    list_tools,
    read_resource,
    server,
)
from ltspice_mcp.state import SessionState
from tests._text import names, says
from tests.conftest import (
    REGISTERED_TOOLS,
    SERVED_WITHOUT_RUN_CODE,
    call_tool_params,
    fake_request_context,
    removed_tools_named_in,
    text_json,
    tool_text,
)


def _read_params(uri: str) -> mcp_types.ReadResourceRequestParams:
    """The ``resources/read`` params a dispatch-level test hands to the handler."""
    return mcp_types.ReadResourceRequestParams(uri=uri)


class TestGetErrorHint:
    def test_known_types_have_hints(self):
        hint = hint_for_type(NetlistError)
        assert hint is not None
        assert "verify_circuit" in hint
        assert hint_for_type(LibraryError) is not None

    def test_unknown_returns_none(self):
        class FakeErr(LTSpiceMCPError):
            pass

        assert hint_for_type(FakeErr) is None


class TestServerInstructions:
    def test_instructions_forwarded_to_init_options(self):
        """The block must reach the client at the MCP initialize handshake.

        The lifespan rewrites ``server.instructions`` after the Server was
        constructed, to name the simulators it detected. So the options have to
        be built off the live attribute every time; a snapshot taken at
        construction would hand every client the pre-boot default. Rewrite the
        attribute the way the lifespan does and check the change comes through
        — comparing the options against the attribute as it stands proves
        nothing, because before a boot the two agree either way.
        """
        original = server.instructions
        rewritten = f"{original}\n\nDetected simulators: none."
        try:
            server.instructions = rewritten
            opts = server.create_initialization_options()
        finally:
            server.instructions = original
        assert opts.instructions == rewritten
        assert CONSOLIDATED_INSTRUCTIONS in (opts.instructions or "")
        assert server.create_initialization_options().instructions == original

    def test_instructions_name_no_removed_tool(self):
        # What the instructions must name (the guide, the result-trust warning)
        # is pinned in test_guide_delivery.py; this is the other half.
        named = removed_tools_named_in(CONSOLIDATED_INSTRUCTIONS)
        assert not named, f"the instructions name removed tools: {named}"

    def test_instructions_keep_sheets_off_ltspice_own_server(self):
        """A client may connect LTspice's own MCP server beside this one, and
        its instructions send sheet edits to its set_design_content. Its edits
        and runs reach only the copy open in the window, so the rule is in the
        text every client shows, not only in the guide."""
        assert says(
            CONSOLIDATED_INSTRUCTIONS,
            "LTspice's own MCP server",
            "set_design_content",
            "edit sheets with edit_schematic and run them with run_experiments",
        )


# The Python API's import line: the discovery route every instruction edition
# carries, whatever the sentence around it says.
_API_IMPORT = re.compile(r"from\s+ltspice_mcp\.api\s+import\s+Api\b")


class _LT:
    pass


class _NG:
    pass


class TestBuildInstructions:
    """The runtime-prepended line must name the actually-detected simulators."""

    def test_includes_static_body(self):
        assert CONSOLIDATED_INSTRUCTIONS in build_instructions({"ngspice": _NG}, _NG)

    def test_none_detected(self):
        from ltspice_mcp.lib.simulator import no_simulator_message

        text = build_instructions({}, None)
        assert no_simulator_message(short=True) in text
        # actionable, not a dead end: how to get a simulator + the restart caveat
        assert says(text, "ngspice", "restart")

    def test_ngspice_only_notes_ltspice_absence(self):
        text = build_instructions({"ngspice": _NG}, _NG)
        assert says(text, "ngspice", "LTspice not detected")
        # Accurate: .asc editing depends on LTspice symbol files, not the
        # executable — don't over-claim a flat "unavailable".
        assert says(text, ".asc", "symbol")
        assert not says(text, "(default)")  # no default marker for a single simulator

    def test_ltspice_only(self):
        text = build_instructions({"ltspice": _LT}, _LT)
        assert says(text, "LTspice")
        assert not says(text, "not detected")

    def test_both_marks_default(self):
        text = build_instructions({"ltspice": _LT, "ngspice": _NG}, _LT)
        # Both simulators named, and the default marker on the one that is it.
        assert says(text, "LTspice (default)", "ngspice")
        assert not says(text, "ngspice (default)")
        assert not says(text, "not detected")

    def test_the_instructions_fit_the_client_budget(self):
        """Claude Code truncates server instructions at 2048 chars; the tail
        (the result-trust guidance) must survive under every prefix shape — a
        prefix left out of this list ships silently truncated."""
        from ltspice_mcp.server import _INSTRUCTIONS_BUDGET

        worst_cases = [
            build_instructions({}, None),
            build_instructions({"ngspice": _NG}, _NG),
            build_instructions({"ltspice": _LT, "ngspice": _NG, "qspice": _LT, "xyce": _NG}, _LT),
            # Multiple simulators WITHOUT LTspice: the longest active-line list
            # PLUS the LTspice-not-detected note stack on the same edition — the
            # one combination the three cases above never form, and the branch
            # that shipped truncated in v0.5.0.
            build_instructions({"ngspice": _NG, "qspice": _LT, "xyce": _NG}, _NG),
            # The run_code edition swaps the Python clause for a longer one.
            build_instructions(
                {"ngspice": _NG, "qspice": _LT, "xyce": _NG}, _NG, served={"run_code"}
            ),
            build_instructions(
                {"ltspice": _LT, "ngspice": _NG, "qspice": _LT, "xyce": _NG},
                _LT,
                served={"run_code"},
            ),
        ]
        # The no-simulator prefix embeds a platform-specific install hint, and
        # the longest of those is not the one this test happens to run on.
        from ltspice_mcp.lib import simulator as simulator_module

        for wsl, system in (
            (True, "Linux"),
            (False, "Linux"),
            (False, "Darwin"),
            (False, "Windows"),
        ):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(simulator_module, "is_wsl", lambda wsl=wsl: wsl)
                mp.setattr(simulator_module.platform, "system", lambda system=system: system)
                worst_cases.append(build_instructions({}, None))
        for text in worst_cases:
            assert len(text) <= _INSTRUCTIONS_BUDGET, (
                f"instructions {len(text)} chars > {_INSTRUCTIONS_BUDGET} client truncation budget"
            )
            # The Python API discovery pointer must ride every shape: the
            # instructions are the one surface an agent sees without asking,
            # and an agent that never learns the API exists can never choose it
            # (the Python API has no other advertised definition at handshake time).
            assert _API_IMPORT.search(text), (
                "an instruction shape lost the Python API discovery line"
            )

    def test_run_code_is_named_only_when_it_is_served(self):
        default = build_instructions({"ltspice": _LT}, _LT)
        silent = build_instructions({"ltspice": _LT}, _LT, served=())
        assert names(default, "run_code")
        assert not names(silent, "run_code")
        # Both editions keep the library door, and route trace math to code.
        for text in (default, silent):
            assert _API_IMPORT.search(text)
            assert says(text, "trace math")


class TestConfigureAscEditor:
    """The session's symbol library, and the search paths spicelib's editor is
    given from it. Each test runs off WSL unless it says otherwise, with an
    empty user profile, so no LTspice the machine has is found, and puts the
    editor's class attributes back afterwards."""

    @pytest.fixture(autouse=True)
    def empty_profile(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        from spicelib.editor.asc_editor import AscEditor

        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr("ltspice_mcp.lib.wsl.is_wsl", lambda: False)
        monkeypatch.setattr(AscEditor, "custom_lib_paths", [])
        monkeypatch.setattr(AscEditor, "simulator_lib_paths", [])
        return home

    def test_configured_folders_are_given_as_they_are(self, config: ServerConfig, tmp_path: Path):
        from spicelib.editor.asc_editor import AscEditor

        symdir = tmp_path / "syms"
        symdir.mkdir()
        library = configure_asc_editor(replace(config, symbol_paths=[symdir]), available={})
        assert library.configured == (symdir,)
        assert AscEditor.custom_lib_paths == [str(symdir)]

    def test_a_configured_folder_that_does_not_exist_is_left_out(
        self, config: ServerConfig, tmp_path: Path
    ):
        from spicelib.editor.asc_editor import AscEditor

        missing = tmp_path / "nonexistent"
        library = configure_asc_editor(replace(config, symbol_paths=[missing]), available={})
        assert library.roots == ()
        assert (AscEditor.custom_lib_paths, AscEditor.simulator_lib_paths) == ([], [])

    def test_with_no_library_anywhere_nothing_is_searched(self, config: ServerConfig):
        from spicelib.editor.asc_editor import AscEditor

        library = configure_asc_editor(replace(config, symbol_paths=[]), available={})
        assert library.roots == ()
        assert (AscEditor.custom_lib_paths, AscEditor.simulator_lib_paths) == ([], [])

    def test_on_wsl_with_no_simulator_detected_the_symbols_still_resolve(
        self, config: ServerConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Schematic editing needs the symbol library, not the simulator."""
        from spicelib.editor.asc_editor import AscEditor

        lib = tmp_path / "wsl" / "LTspice" / "lib"
        (lib / "sym").mkdir(parents=True)
        monkeypatch.setattr("ltspice_mcp.lib.wsl.is_wsl", lambda: True)
        monkeypatch.setattr(
            "ltspice_mcp.lib.wsl.get_ltspice_lib_paths",
            lambda generation=None: [str(lib), str(lib / "sym")],
        )
        library = configure_asc_editor(replace(config, symbol_paths=[]), available={})
        assert library.stock == (lib.resolve() / "sym",)
        # spicelib appends ``sym`` to a simulator path itself.
        assert AscEditor.simulator_lib_paths == [str(lib.resolve())]
        assert AscEditor.custom_lib_paths == []

    def test_on_wsl_with_no_library_found_nothing_is_searched(
        self, config: ServerConfig, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr("ltspice_mcp.lib.wsl.is_wsl", lambda: True)
        monkeypatch.setattr(
            "ltspice_mcp.lib.wsl.get_ltspice_lib_paths", lambda generation=None: []
        )
        library = configure_asc_editor(replace(config, symbol_paths=[]), available={})
        assert library.roots == ()


@pytest.mark.asyncio
class TestServerDispatch:
    """Test list_tools / call_tool / list_resources / read_resource via patched server."""

    @pytest.mark.parametrize(
        ("run_code", "served"),
        [(True, REGISTERED_TOOLS), (False, SERVED_WITHOUT_RUN_CODE)],
        ids=["run_code-on", "run_code-off"],
    )
    async def test_every_listed_tool_is_callable_and_nothing_else_is(
        self, config: ServerConfig, run_code: bool, served: tuple[str, ...]
    ):
        """What tools/list advertises is exactly what tools/call answers to.

        Each listed name reaches its own handler (a strict input model rejects
        the stray argument and names the tool), and the tool a session turned
        off is neither listed nor callable.
        """
        state = SessionState.create(
            replace(config, run_code=run_code, write_config=False), available={}
        )
        ctx = fake_request_context(state)
        listed = [tool.name for tool in (await list_tools(ctx, None)).tools]
        assert set(listed) == set(served)
        for name in listed:
            result = await call_tool(ctx, call_tool_params(name, {"__not_an_argument__": 1}))
            assert result.is_error
            assert tool_text(result).startswith(f"Invalid arguments for {name}:")
        for name in set(REGISTERED_TOOLS) - set(listed):
            with pytest.raises(MCPError, match=f"Unknown tool: {name}"):
                await call_tool(ctx, call_tool_params(name, {}))

    async def test_call_unknown_tool(self, state_no_sim: SessionState):
        """A name the server does not serve is a protocol error, not a tool
        result: there is no tool to attribute a result to, so the lookup
        failure answers invalid-params the way an unknown resource URI does.
        The message lists the names that do exist."""
        with pytest.raises(MCPError) as excinfo:
            await call_tool(
                fake_request_context(state_no_sim), call_tool_params("ltspice_nonexistent", {})
            )
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        message = excinfo.value.message
        assert "ltspice_nonexistent" in message
        for name in state_no_sim.tool_dispatch:
            assert name in message

    async def test_call_removed_tool_is_unknown(self, state_no_sim: SessionState):
        """A 0.5-era tool name is gone from the registry entirely — the wire
        answers the same invalid-params error as any other unknown name
        (migration guidance lives in the config warning and the docs)."""
        with pytest.raises(MCPError) as excinfo:
            await call_tool(
                fake_request_context(state_no_sim),
                call_tool_params("run_simulation", {"netlist": "x.cir"}),
            )
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        assert "run_simulation" in excinfo.value.message

    async def test_call_validation_error(self, state_no_sim: SessionState):
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("run_experiments", {"missing": "field"}),
        )
        assert result.is_error
        assert "Invalid arguments" in tool_text(result)

    @pytest.mark.parametrize(
        ("tool", "arguments", "old"),
        [
            ("plot_waveform", {"raw_file": "run.raw"}, "raw_file"),
            (
                "analyze_results",
                {
                    "sources": [{"raw_path": "run.raw"}],
                    "recipes": [{"metric": "summary", "key": "s"}],
                },
                "raw_path",
            ),
            (
                "analyze_results",
                {
                    "sources": [{"log_path": "run.log"}],
                    "recipes": [{"metric": "summary", "key": "s"}],
                },
                "log_path",
            ),
            ("edit_schematic", {"target": "sheet.asc", "ops": []}, "target"),
        ],
    )
    async def test_a_retired_file_argument_names_its_replacement(
        self, state_no_sim: SessionState, tool: str, arguments: dict[str, Any], old: str
    ):
        result = await call_tool(
            fake_request_context(state_no_sim), call_tool_params(tool, arguments)
        )
        assert result.is_error
        assert f"{old!r} is now 'path'." in tool_text(result)
        # A client that checks a call against its own copy of the tool's
        # arguments would refuse 'path' while that copy lists the old name, so
        # the refusal says where the fault is and how to clear it.
        assert says(
            tool_text(result),
            f"If your copy of this tool's arguments still lists {old!r}, it is out of date",
            "reload the tool's definition or reconnect this server",
        )

    async def test_save_open_window_names_open_window(self, state_no_sim: SessionState):
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params(
                "edit_schematic", {"path": "sheet.asc", "ops": [], "save_open_window": True}
            ),
        )
        assert result.is_error
        assert "'save_open_window' is now 'open_window'." in tool_text(result)

    async def test_call_path_security_error(self, state_no_sim: SessionState):
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("plot_waveform", {"path": "/etc/passwd"}),
        )
        assert result.is_error
        data = result.structured_content
        assert data is not None
        assert data["code"] == "path_denied"
        assert "outside allowed directories" in data["error"]
        # The hint names the config line that widens the sandbox and says the
        # file is re-read on the next call, so the agent can act on it itself.
        hint = data["hint"]
        assert "Allowed paths" in hint
        assert "[security] allowed_paths" in hint
        assert "next call" in hint
        assert "LTSPICE_MCP_ALLOWED_PATHS" in hint
        assert str(state_no_sim.config.config_path) in hint

    async def test_invalid_arguments_carry_a_stable_code(self, state_no_sim: SessionState):
        """An argument error was text alone, with no code to branch on, and a
        branch name sent as an object read as pydantic's 'Input tag ... found
        using ... does not match any of the expected tags'."""
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("jobs", {"action": {"action": "status", "job_id": "j"}}),
        )
        assert result.is_error
        data = result.structured_content
        assert data is not None
        assert data["code"] == "invalid_arguments"
        assert "action: must be one of 'status', 'wait'" in data["error"]
        assert "Input tag" not in data["error"]
        assert '"kind": "reference"' in data["hint"] and '"query": "jobs"' in data["hint"]

    async def test_a_tool_error_carries_its_code(self, state_no_sim: SessionState):
        """A typed failure kept its code off the wire unless it also had
        suggestions to send; and its text, all a client that shows the model
        only an error's text (as Claude Code does) passes on, held the
        message without the code or the recovery hint."""
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("plot_waveform", {"path": "missing.raw"}),
        )
        assert result.is_error
        data = result.structured_content
        assert data is not None
        assert data["code"] == "result_file_not_found"
        assert data["hint"]
        assert text_json(result) == data

    async def test_a_raised_failure_with_no_suggestions_leaves_the_field_out(
        self, state_no_sim: SessionState
    ):
        """Guards the error result against keeping ``suggestions: []``: a
        failure raised with no ranked suggestions sends no such field, since
        an empty list says nothing."""
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("plot_waveform", {"path": "missing.raw"}),
        )
        data = result.structured_content
        assert data is not None
        assert data["code"] == "result_file_not_found"
        assert set(data) == {"error", "code", "hint"}

    async def test_an_unclassified_failure_carries_the_internal_error_code(
        self, state_no_sim: SessionState
    ):
        async def boom(arguments: dict[str, Any], state: SessionState) -> Any:
            raise KeyError("PinName")

        registered = replace(state_no_sim.tool_dispatch["inspect"], handler=boom)
        result = await _invoke(registered, "inspect", {}, state_no_sim)
        assert result.is_error
        assert result.structured_content == {
            "error": "Internal error in inspect: KeyError: 'PinName'",
            "code": "internal_error",
        }

    async def test_call_ltspice_error_with_hint(self, state_no_sim: SessionState):
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params("plot_waveform", {"path": "missing.raw"}),
        )
        assert result.is_error
        data = result.structured_content
        assert data is not None
        # The recovery hint names only exposed tools.
        assert "jobs" in data["hint"] or "analyze_results" in data["hint"]

    async def test_list_resources(self, state_no_sim: SessionState):
        result = await list_resources(fake_request_context(state_no_sim), None)
        assert len(result.resources) > 0

    async def test_read_resource_path_security_enriched(self, state_no_sim: SessionState):
        # The resource-read boundary must enrich a sandbox rejection with the
        # same recovery guidance as the tool-call path (covers spice://netlists
        # /{outside} etc.), not leak a bare "outside allowed directories".
        boom = PathSecurityError("Path /etc/x.cir is outside allowed directories [/work]")
        with (
            patch("ltspice_mcp.server.handle_read_resource", side_effect=boom),
            pytest.raises(MCPError) as excinfo,
        ):
            await read_resource(
                fake_request_context(state_no_sim), _read_params("spice://netlists/x.cir")
            )
        msg = excinfo.value.message
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        assert "outside allowed directories" in msg
        assert "LTSPICE_MCP_ALLOWED_PATHS" in msg
        assert "[security] allowed_paths" in msg
        assert "next call" in msg

    async def test_read_resource_invalid_uri(self, state_no_sim: SessionState):
        # 2026-07-28 dropped the resource-not-found code; an unserved URI is an
        # invalid parameter, which is what a client keys its recovery on.
        with pytest.raises(MCPError) as excinfo:
            await read_resource(
                fake_request_context(state_no_sim), _read_params("spice://nonexistent")
            )
        assert excinfo.value.code == mcp_types.INVALID_PARAMS
        assert "Unknown" in excinfo.value.message

    async def test_read_resource_crash_is_reported_as_a_server_fault(
        self, state_no_sim: SessionState
    ):
        """An unhandled exception in a resource handler is this server's bug.

        Reported as invalid-params it would tell a client that keys recovery on
        that code to keep trying other URIs, when no URI it can send avoids a
        fault in the router.
        """
        with (
            patch("ltspice_mcp.server.handle_read_resource", side_effect=TypeError("boom")),
            pytest.raises(MCPError) as excinfo,
        ):
            await read_resource(fake_request_context(state_no_sim), _read_params("spice://config"))
        assert excinfo.value.code == mcp_types.INTERNAL_ERROR
        assert "TypeError" in excinfo.value.message

    async def test_read_resource_valid(self, state_no_sim: SessionState):
        result = await read_resource(
            fake_request_context(state_no_sim), _read_params("spice://config")
        )
        assert len(result.contents) > 0


def _capabilities_call() -> mcp_types.CallToolRequestParams:
    return call_tool_params("inspect", {"queries": [{"kind": "capabilities"}]})


def test_the_serialized_text_follows_the_other_blocks():
    """A reply's picture comes ahead of its one text block, as Anthropic's
    vision guidance places images ahead of the text about them, and any text
    block a reply was built with gives way to the serialized data."""
    image = mcp_types.ImageContent(type="image", data="aGk=", mime_type="image/png")
    result = mcp_types.CallToolResult(
        content=[
            mcp_types.TextContent(type="text", text="a summary"),
            image,
            mcp_types.TextContent(type="text", text="more text"),
        ],
        structured_content={"value": 1.5},
    )
    image_block, text_block = _with_serialized_text(result).content
    assert image_block == image
    assert isinstance(text_block, mcp_types.TextContent)
    assert text_block.text == '{"value":1.5}'


@pytest.mark.asyncio
async def test_the_text_block_is_the_serialized_structured_content(state_no_sim: SessionState):
    """As the MCP specification recommends: a client that passes a reply's
    text alone to the model read one summary line, '[0] capabilities: ok',
    and none of the data. The first reply's guide reminder is in it too."""
    result = await call_tool(fake_request_context(state_no_sim), _capabilities_call())
    assert not result.is_error
    data = result.structured_content
    assert data is not None
    assert len(result.content) == 1
    assert text_json(result) == data
    assert GUIDE_REMINDER in data["hint"]


@pytest.mark.asyncio
@pytest.mark.parametrize("write_config", [True, False])
async def test_the_first_tool_call_writes_a_default_config_unless_switched_off(
    config: ServerConfig, work_dir: Path, write_config: bool
):
    """Switched off, a server leaves the directory it was started in untouched."""
    config_path = work_dir / "ltspice-mcp.toml"
    state = SessionState.create(
        replace(config, config_path=config_path, write_config=write_config), available={}
    )
    result = await call_tool(fake_request_context(state), _capabilities_call())
    assert not result.is_error
    written = [p.name for p in work_dir.iterdir()]  # noqa: ASYNC240
    assert written == (["ltspice-mcp.toml"] if write_config else [])


class TestLoggingCapabilityDropped:
    """The 2026-07-28 revision deprecates the whole logging capability — the
    `logging/setLevel` request, the `logging` capability, and the
    server-to-client `notifications/message` delivery — with no replacement.
    The server serves none of it, so nothing is advertised and nothing is
    sent."""

    def test_no_set_level_handler_and_no_capability(self):
        from ltspice_mcp.server import server

        assert server.get_request_handler("logging/setLevel") is None
        assert server.get_capabilities().logging is None

    def test_no_protocol_log_delivery_module(self):
        # The delivery itself is gone, not just its advertisement: no module
        # for it, and no import of one left behind.
        import importlib

        import ltspice_mcp.server as server_module

        assert not hasattr(server_module, "mcp_log")
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("ltspice_mcp.lib.mcp_logging")


class TestStderrIsQuietByDefault:
    """The server's stderr is the caller's stderr on the in-process and
    per-script doors. A startup banner there gets answered with a blanket
    2>/dev/null, which then hides the tracebacks that mattered — measured, that
    cost two turns in one session. So INFO is opt-in, not the default."""

    @staticmethod
    def _emit(level: str | None) -> str:
        import logging as stdlib_logging

        from ltspice_mcp.server import _configure_server_logging

        config = ServerConfig() if level is None else ServerConfig(log_level=level)
        stream = io.StringIO()
        _configure_server_logging(config)
        for handler in stdlib_logging.getLogger().handlers:
            if isinstance(handler, stdlib_logging.StreamHandler):
                handler.setStream(stream)  # type: ignore[attr-defined]
        stdlib_logging.getLogger("ltspice_mcp.server").info("=== LTSpice MCP Server Starting ===")
        stdlib_logging.getLogger("ltspice_mcp.server").warning("a real problem")
        return stream.getvalue()

    def test_the_default_config_keeps_info_off_stderr(self):
        emitted = self._emit(None)
        assert "Server Starting" not in emitted
        assert "a real problem" in emitted

    def test_an_explicit_info_level_brings_the_banner_back(self):
        emitted = self._emit("INFO")
        assert "Server Starting" in emitted
