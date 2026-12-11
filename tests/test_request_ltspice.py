"""Which LTspice serves a request that names none, and which build a
``[simulator] default`` that names one leaves as the default.

``services.request_ltspice`` is the one answer for every route that needs an
LTspice the request did not name: a run's sheet export, ``edit_schematic``'s
export, and ``verify_circuit``'s exports and cp1252 reader. While the default
takes a family only, it is the detected LTspice; a session whose default is
another LTspice class (a stand-in no startup builds) shows that each route
asks it rather than reading the family table itself.

``[simulator] default`` takes a family: a selector there leaves the default on
the selector's own family and says how to pin a build.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import deck_prep
from ltspice_mcp.lib.simulator import bind_named_executable, select_default_simulator
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import verify as vc
from tests._source_scan import modules, scopes
from tests.conftest import capabilities_report, dispatched, stand_in_program
from tests.test_named_executables import RecordingLTspice

_SHEET = (
    "Version 4.1\nSHEET 1 880 680\nSYMBOL res 400 300 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
)


def _ltspice(program: Path) -> type:
    """An LTspice class launching ``program``, whose export says which
    program exported it (``RecordingLTspice.create_netlist``)."""
    return type("LTspice", (RecordingLTspice,), {"spice_exe": [str(program)]})


@pytest.fixture
def two_ltspices(config: ServerConfig, work_dir: Path) -> tuple[SessionState, type, type]:
    """A session whose detected LTspice is one class and whose default is
    another, so a route that reads the family table itself exports with the
    first and one that asks ``request_ltspice`` with the second."""
    detected = _ltspice(stand_in_program(work_dir / "programs" / "detected.exe", b"detected"))
    default = _ltspice(stand_in_program(work_dir / "programs" / "default.exe", b"default"))
    state = SessionState.create(config, available={"ltspice": detected})
    state.default_simulator = default
    return state, detected, default


def test_request_ltspice_answers_in_its_order(
    two_ltspices: tuple[SessionState, type, type], work_dir: Path
):
    from ltspice_mcp.lib.services import request_ltspice

    state, detected, default = two_ltspices
    xvii = stand_in_program(work_dir / "programs" / "XVIIx64.exe", b"17")
    named = bind_named_executable(detected, "ltspice:xvii", xvii)

    assert request_ltspice(state, named) is named
    assert request_ltspice(state, None) is default
    assert request_ltspice(state, NGspiceSimulator) is default
    state.default_simulator = NGspiceSimulator
    assert request_ltspice(state, None) is detected
    state.available_simulators.clear()
    assert request_ltspice(state, None) is None


@pytest.mark.asyncio
async def test_a_sheet_export_for_edit_schematic_and_for_a_run_on_ngspice_ask_it(
    two_ltspices: tuple[SessionState, type, type], work_dir: Path, asc_symbols: Path
):
    state, _detected, _default = two_ltspices
    sheet = work_dir / "amp.asc"
    sheet.write_text(_SHEET)

    edited = await deck_prep.export_netlist_text(sheet, state)
    run = await deck_prep.resolve_runnable_netlist(sheet, state, NGspiceSimulator)

    assert edited.splitlines()[0] == "* exported by default.exe"
    assert run.path.read_text().splitlines()[0] == "* exported by default.exe"


@pytest.mark.asyncio
async def test_verify_circuit_exports_and_reads_with_it(
    two_ltspices: tuple[SessionState, type, type],
    work_dir: Path,
    asc_symbols: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    state, _detected, default = two_ltspices
    exported: list[type] = []
    identified: list[Any] = []
    create_netlist, executable_identity = vc._create_netlist, vc.executable_identity

    def recording_export(simulator_cls: Any, asc_path: Path, timeout: float) -> Path:
        exported.append(simulator_cls)
        return create_netlist(simulator_cls, asc_path, timeout)

    def recording_identity(simulator_cls: Any) -> Any:
        identified.append(simulator_cls)
        return executable_identity(simulator_cls)

    monkeypatch.setattr(vc, "_create_netlist", recording_export)
    monkeypatch.setattr(vc, "executable_identity", recording_identity)
    sheet = work_dir / "amp.asc"
    sheet.write_text(_SHEET)
    reference = work_dir / "ref.asc"
    reference.write_text(_SHEET)

    await dispatched(
        state,
        "verify_circuit",
        path=str(sheet),
        checks=["export", "compare"],
        compare={"reference": str(reference)},
    )

    # The sheet's export and the reference's.
    assert exported == [default, default]
    assert identified == [default]


def test_no_route_reads_the_detected_ltspice_itself():
    """A session's LTspice is read from its family table in one place,
    ``request_ltspice``: a route that reads ``available_simulators["ltspice"]``
    itself answers "which LTspice serves this request" a second time. The
    symbol library, built before a session exists, reads the detected table
    (``engine.session_symbol_library``, ``SessionState.create``)."""

    def reads_it(node: ast.AST) -> bool:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
        ):
            target, key = node.func.value, node.args[0] if node.args else None
        elif isinstance(node, ast.Subscript):
            target, key = node.value, node.slice
        else:
            return False
        return (
            isinstance(target, ast.Attribute)
            and target.attr == "available_simulators"
            and isinstance(key, ast.Constant)
            and key.value == "ltspice"
        )

    readers = [
        f"{module}:{scope}"
        for module, tree in modules().items()
        for scope, nodes in scopes(tree)
        if any(reads_it(node) for node in nodes)
    ]
    assert readers == ["lib/services.py:request_ltspice"]


# ---------------------------------------------------------------------------
# [simulator] default naming a build
# ---------------------------------------------------------------------------


def _family(program: Path) -> type:
    return type("NGspiceSimulator", (NGspiceSimulator,), {"spice_exe": [str(program)]})


@pytest.mark.asyncio
async def test_a_default_naming_a_bound_build_runs_its_family_and_says_how_to_pin_it(
    config: ServerConfig, work_dir: Path
):
    family_program = stand_in_program(work_dir / "programs" / "ngspice", b"ngspice-42")
    other = stand_in_program(work_dir / "programs" / "other-ngspice", b"another build")
    family = _family(family_program)
    config.simulator = "ngspice:other"

    state = SessionState.create(
        config,
        available={"ngspice": family},
        named={"ngspice:other": bind_named_executable(family, "ngspice:other", other)},
    )

    assert state.default_simulator is family
    note = (
        "[simulator] default (LTSPICE_MCP_SIMULATOR) is 'ngspice:other', a named "
        "executable; default takes a simulator family (ngspice), so a request without "
        f"execution.simulator runs 'ngspice' ({family_program}). "
        "execution.simulator='ngspice:other' runs that build per request. To make it "
        f"the build every request uses, set [simulator] path (LTSPICE_MCP_SIMULATOR_EXE) "
        f"to {other}."
    )
    assert state.diagnostics == [note]
    assert note in (await capabilities_report(state))["diagnostics"]


def test_a_default_naming_a_bound_ltspice_build_says_what_else_the_path_sets(
    config: ServerConfig, work_dir: Path
):
    family_program = stand_in_program(work_dir / "programs" / "LTspice.exe", b"26")
    xvii = stand_in_program(work_dir / "programs" / "XVIIx64.exe", b"17")
    family = _ltspice(family_program)
    config.simulator = "ltspice:xvii"
    diagnostics: list[str] = []

    default = select_default_simulator(
        {"ltspice": family},
        config,
        diagnostics,
        named={"ltspice:xvii": bind_named_executable(family, "ltspice:xvii", xvii)},
    )

    assert default is family
    assert diagnostics == [
        "[simulator] default (LTSPICE_MCP_SIMULATOR) is 'ltspice:xvii', a named "
        "executable; default takes a simulator family (ltspice), so a request without "
        f"execution.simulator runs 'ltspice' ({family_program}). "
        "execution.simulator='ltspice:xvii' runs that build per request. To make it "
        "the build every request uses, and the LTspice that exports sheets for "
        "edit_schematic and verify_circuit, set [simulator] path "
        f"(LTSPICE_MCP_SIMULATOR_EXE) to {xvii} and default to 'ltspice'; to keep the "
        "other build selectable, name it in [simulator.executables]."
    ]


def test_a_default_naming_an_unbound_build_says_none_is_bound(
    config: ServerConfig, work_dir: Path
):
    family = _ltspice(stand_in_program(work_dir / "programs" / "LTspice.exe", b"26"))
    config.simulator = "ltspice:xvii"
    diagnostics: list[str] = []

    default = select_default_simulator({"ltspice": family}, config, diagnostics, named={})

    assert default is family
    assert diagnostics == [
        "[simulator] default (LTSPICE_MCP_SIMULATOR) is 'ltspice:xvii', which names no "
        "executable this server bound (named: []; a skipped [simulator.executables] "
        "entry has its own startup note). default takes a simulator family (ltspice); a "
        "request without execution.simulator runs 'ltspice'. To make a build the "
        "default, set [simulator] path (LTSPICE_MCP_SIMULATOR_EXE) to its executable."
    ]


def test_a_default_naming_a_build_of_another_family_keeps_that_family(
    config: ServerConfig, work_dir: Path
):
    ltspice = _ltspice(stand_in_program(work_dir / "programs" / "LTspice.exe", b"26"))
    ngspice = _family(stand_in_program(work_dir / "programs" / "ngspice", b"ngspice-42"))
    other = stand_in_program(work_dir / "programs" / "other-ngspice", b"another build")
    config.simulator = "ngspice:other"
    diagnostics: list[str] = []

    default = select_default_simulator(
        {"ltspice": ltspice, "ngspice": ngspice},
        config,
        diagnostics,
        named={"ngspice:other": bind_named_executable(ngspice, "ngspice:other", other)},
    )

    assert default is ngspice
    assert diagnostics == [
        "[simulator] default (LTSPICE_MCP_SIMULATOR) is 'ngspice:other', a named "
        "executable; default takes a simulator family (ltspice, ngspice), so a request "
        f"without execution.simulator runs 'ngspice' ({ngspice.spice_exe[-1]}). "
        "execution.simulator='ngspice:other' runs that build per request. To make it "
        f"the build every request uses, set [simulator] path (LTSPICE_MCP_SIMULATOR_EXE) "
        f"to {other}."
    ]


# ---------------------------------------------------------------------------
# [simulator] path under a default that names a build
# ---------------------------------------------------------------------------


def _start(config: ServerConfig) -> SessionState:
    """A session as startup builds one: the path override and detection, the
    named executables, then the default."""
    from ltspice_mcp.lib.simulator import detect_named_simulators, detect_simulators

    diagnostics: list[str] = []
    available = detect_simulators(config, diagnostics)
    named = detect_named_simulators(config, diagnostics)
    return SessionState.create(config, available, diagnostics, named=named)


@pytest.fixture
def fresh_ltspice(monkeypatch: pytest.MonkeyPatch) -> type:
    """The LTspice family as a class of this test's own, which the path
    override binds, with WSL interop off."""
    import ltspice_mcp.lib.wsl as wsl_mod
    from ltspice_mcp.lib import simulator as simulator_mod

    family = type("LTspice", (RecordingLTspice,), {"spice_exe": []})
    monkeypatch.setitem(simulator_mod.SIMULATORS, "ltspice", family)
    monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)
    monkeypatch.setattr(simulator_mod, "is_wsl", lambda: False)
    return family


def test_a_path_of_the_named_builds_family_is_applied(
    config: ServerConfig, work_dir: Path, fresh_ltspice: type
):
    pinned = stand_in_program(work_dir / "programs" / "LTC" / "XVIIx64.exe", b"17")
    config.simulator = "ltspice:xvii"
    config.simulator_exe = pinned
    config.enabled_simulators = ["ltspice"]

    state = _start(config)

    assert state.available_simulators == {"ltspice": fresh_ltspice}
    assert state.default_simulator is fresh_ltspice
    assert Path(fresh_ltspice.spice_exe[-1]) == pinned
    # Only the note that the default names no bound build.
    (note,) = state.diagnostics
    assert note.startswith("[simulator] default (LTSPICE_MCP_SIMULATOR) is 'ltspice:xvii', which")


def test_a_path_of_another_family_is_refused_naming_the_family(
    config: ServerConfig, work_dir: Path, fresh_ltspice: type
):
    other = stand_in_program(work_dir / "programs" / "ngspice", b"ngspice-42")
    config.simulator = "ltspice:xvii"
    config.simulator_exe = other
    config.enabled_simulators = ["ltspice"]

    state = _start(config)

    assert fresh_ltspice.spice_exe == []
    assert state.diagnostics[0] == (
        f"Configured simulator path {other} looks like a ngspice executable, but "
        "[simulator] default is 'ltspice:xvii', of the ltspice family. Ignoring the path "
        "to avoid binding the wrong binary — set the correct path or change "
        "[simulator] default."
    )
