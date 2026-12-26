"""A test answers the same whichever simulators the machine that runs it has.

spicelib looks for the installed programs as it is imported, and the suite
hides what it found from every test (``conftest._no_installed_simulator``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.lib.simulator import SIMULATORS
from ltspice_mcp.lib.simulator_build import executable_identity, executable_path
from tests._source_scan import parsed
from tests.conftest import (
    fake_simulator,
    hide_installed_simulators,
    library_folder,
    stand_in_program,
)


@pytest.mark.parametrize("family", ["ltspice", "qspice", "xyce"])
def test_a_test_sees_no_program_and_no_library_installed_here(family: str):
    assert executable_path(SIMULATORS[family]) is None
    assert SIMULATORS[family].get_default_library_paths() == []


def test_what_is_installed_is_hidden_and_what_a_test_supplies_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The same on a machine that has no LTspice, with one put there first."""
    installed, supplied = tmp_path / "installed", tmp_path / "supplied"
    for folder in (installed, supplied):
        folder.mkdir()
    program = stand_in_program(tmp_path / "LTspice.exe", b"an installed build")
    monkeypatch.setattr(LTspice, "spice_exe", [str(program)])
    monkeypatch.setattr(LTspice, "_default_lib_paths", [installed.as_posix(), supplied.as_posix()])
    ltspice = SIMULATORS["ltspice"]
    assert executable_path(ltspice) == str(program)
    assert ltspice.get_default_library_paths() == [installed.as_posix(), supplied.as_posix()]

    hide_installed_simulators(monkeypatch, frozenset({library_folder(str(installed))}))

    assert executable_path(ltspice) is None
    assert ltspice.get_default_library_paths() == [supplied.as_posix()]

    monkeypatch.setattr(LTspice, "spice_exe", [str(program)])
    assert executable_path(ltspice) == str(program)


def test_a_replaced_run_has_an_ngspice_to_name_where_none_is_installed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(NGspiceSimulator, "spice_exe", [])
    assert executable_identity(NGspiceSimulator) is None

    fake_simulator(monkeypatch)

    identity = executable_identity(NGspiceSimulator)
    assert identity is not None
    assert identity.sha256 is not None


#: What a test names to find a build that is installed on this machine.
_BUILD_FINDERS = {
    "installed_counterpart",
    "discover_builds",
    "LTSPICE_MCP_RUN_LTSPICE_INTEGRATION",
}


def _named(node: ast.AST) -> set[object]:
    """Every name, attribute and constant in ``node``, a function's decorators included."""
    fields = ("id", "attr", "value")
    return {getattr(part, field, None) for part in ast.walk(node) for field in fields}


def test_a_test_that_looks_for_an_installed_build_is_marked():
    """Without the mark, what it finds is hidden from it, and only a run with the
    opt-in variable set on a machine with LTspice would show that."""
    marked: dict[str, bool] = {}
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        source = path.read_text(encoding="utf-8")
        if not any(finder in source for finder in _BUILD_FINDERS):
            continue
        tree = parsed(path)
        module = any(
            isinstance(node, ast.Assign) and {"pytestmark", "installed_simulators"} <= _named(node)
            for node in tree.body
        )
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                named = _named(node)
                if named & _BUILD_FINDERS:
                    marked[f"{path.name}::{node.name}"] = module or "installed_simulators" in named
    assert "test_a_device_open_pins.py::test_the_stock_and_gate_against_the_build" in marked
    assert [test for test, has_mark in marked.items() if not has_mark] == []
