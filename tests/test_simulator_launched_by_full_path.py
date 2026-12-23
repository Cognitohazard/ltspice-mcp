"""A simulator found only on PATH is started by the full path PATH names.

spicelib keeps an ngspice (or Xyce) it found on PATH as its bare name, and
ngspice on Windows looks for its ``spinit`` relative to the folder of the name
it was started by: a bare name puts that folder in the server's working folder,
and without ``spinit`` ngspice loads no code model. ``detect_simulators``
answers which executable the server starts, so the full path is decided there.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path, PurePath

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator
from spicelib.simulators.xyce_simulator import XyceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import simulator as simulator_mod
from ltspice_mcp.lib.proc_kill import simulator_executable_names
from ltspice_mcp.lib.simulator import detect_simulators, simulator_selector
from ltspice_mcp.lib.simulator_build import executable_identity, executable_path

#: The file name each family's program has on this platform, and the bare name
#: spicelib records for it when it finds it only on PATH.
_EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
_FAMILIES = {
    "ngspice": (NGspiceSimulator, "ngspice"),
    "xyce": (XyceSimulator, "xyce"),
}


def _program_on_path(folder: Path, bare: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An executable file named ``bare`` (``bare.exe`` on Windows) in a folder
    with a space in its name, which is the only folder on PATH."""
    folder.mkdir(parents=True)
    program = folder / f"{bare}{_EXE_SUFFIX}"
    program.write_bytes(b"stand-in simulator\n")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder))
    return program


def _held_by_bare_name(family: str, monkeypatch: pytest.MonkeyPatch) -> type:
    """spicelib's class as it is when it found the program only on PATH: a
    subclass, so the test leaves spicelib's own class as it found it."""
    base, bare = _FAMILIES[family]
    held = type(base.__name__, (base,), {"spice_exe": [bare], "process_name": bare})
    monkeypatch.setitem(simulator_mod.SIMULATORS, family, held)
    return held


def _detect(tmp_path: Path, family: str) -> dict[str, type]:
    config = ServerConfig(
        working_dir=tmp_path, allowed_paths=[tmp_path], enabled_simulators=[family]
    )
    return detect_simulators(config, [])


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_a_simulator_found_on_path_is_started_by_its_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
):
    program = _program_on_path(
        tmp_path / "Program Files" / "bin", _FAMILIES[family][1], monkeypatch
    )
    _held_by_bare_name(family, monkeypatch)

    detected = _detect(tmp_path, family)[family]

    launched = Path(detected.spice_exe[-1])
    assert launched.is_absolute(), detected.spice_exe
    assert os.path.samefile(launched, program)
    assert simulator_selector(detected) == family


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_detection_does_not_write_on_spicelibs_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str
):
    """Guard: ``create_from`` writes on the class it is called on (Bug 18), so
    binding the found file to spicelib's class itself would retarget every
    holder of that class, and the next detection would find no bare name."""
    _program_on_path(tmp_path / "bin", _FAMILIES[family][1], monkeypatch)
    held = _held_by_bare_name(family, monkeypatch)
    spicelib_own = _FAMILIES[family][0]
    before = (list(spicelib_own.spice_exe), spicelib_own.process_name)

    _detect(tmp_path, family)

    assert held.spice_exe == [_FAMILIES[family][1]]
    assert held.process_name == _FAMILIES[family][1]
    assert (list(spicelib_own.spice_exe), spicelib_own.process_name) == before


def test_a_run_records_the_same_executable_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guard: what a run records about its ngspice (the class name a job
    keeps, its selector, the executable and its digest) do not change when the
    class holds the full path in place of the bare name, and the names a
    cancel kills by still include the launched file's name. A record that changed would tell an old job from a new one as
    two builds; a kill name that missed the launched file would leave a
    cancelled run alive."""
    program = _program_on_path(tmp_path / "bin", "ngspice", monkeypatch)
    held = _held_by_bare_name("ngspice", monkeypatch)
    before = (
        held.__name__,
        simulator_selector(held),
        executable_path(held),
        executable_identity(held),
    )

    detected = _detect(tmp_path, "ngspice")["ngspice"]

    after = (
        detected.__name__,
        simulator_selector(detected),
        executable_path(detected),
        executable_identity(detected),
    )
    assert after == before
    # The process a launch by full path starts is named by the file itself.
    assert PurePath(program).name.lower() in simulator_executable_names(detected)


def test_with_no_ngspice_installed_none_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guard: spicelib's class as it is when it found no ngspice names no
    program; detection reports no ngspice, as before, rather than failing on
    the empty command or binding whatever ngspice PATH holds."""
    _program_on_path(tmp_path / "bin", "ngspice", monkeypatch)
    absent = type("NGspiceSimulator", (NGspiceSimulator,), {"spice_exe": [], "process_name": None})
    monkeypatch.setitem(simulator_mod.SIMULATORS, "ngspice", absent)

    assert "ngspice" not in _detect(tmp_path, "ngspice")
    assert absent.spice_exe == []
