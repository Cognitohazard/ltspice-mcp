"""Work a test's session started is finished when the test ends.

A job's launch runs on a thread of its own. When a test returns while that
thread is still running, the test's event loop closes and cancels the job's
coroutine but not the thread, which then submits the run and parses its log
inside the next test, after the first test's patches are undone. The suite's
``_settle_sessions`` fixture stops and settles each session an async test
created before its loop closes.

These run a small suite of their own in a separate pytest process, because
what is checked is what happens between two tests: a held launch is left
running by the first test, and the second looks at what it left.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import LIVENESS_S

TESTS = Path(__file__).parent

_INNER_RUN_TIMEOUT_S = 10 * LIVENESS_S
"""A cap on a hang of the inner pytest process, which imports the server."""

_INNER_INI = "[pytest]\nasyncio_mode = auto\nasyncio_default_fixture_loop_scope = function\n"

_INNER_CONFTEST = 'pytest_plugins = ["tests.conftest"]\n'

_INNER_TESTS = """\
import asyncio
import threading
from typing import Any

from spicelib.simulators.ltspice_simulator import LTspice

from ltspice_mcp.lib import parser_service
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
from tests.conftest import LIVENESS_S

# Installed for the whole inner run, not with monkeypatch, so they outlive the
# first test's patches as the stray work does.
HELD = threading.Event()
RELEASE = threading.Event()
RETURNED = threading.Event()
SUBMITTED = threading.Event()
PARSED = threading.Event()
PARSES: list[object] = []

_gate = ExperimentRunner._submit_case_under_cancel_gate


def _held_gate(self, *args: Any, **kwargs: Any) -> bool:
    HELD.set()
    RELEASE.wait()
    try:
        return _gate(self, *args, **kwargs)
    finally:
        RETURNED.set()


ExperimentRunner._submit_case_under_cancel_gate = _held_gate

_stop = ExperimentRunner._request_stop


def _releasing_stop(self, *args: Any, **kwargs: Any) -> None:
    # A stop is what lets a held launch go on: the gate then refuses it.
    _stop(self, *args, **kwargs)
    RELEASE.set()


ExperimentRunner._request_stop = _releasing_stop

_submit = ExperimentRunner.submit_netlist


def _seen_submit(self, *args: Any, **kwargs: Any) -> Any:
    SUBMITTED.set()
    return _submit(self, *args, **kwargs)


ExperimentRunner.submit_netlist = _seen_submit

_parse = parser_service.run_parser_sync


def _seen_parse(*args: Any, **kwargs: Any) -> Any:
    PARSES.append(args)
    try:
        return _parse(*args, **kwargs)
    finally:
        PARSED.set()


parser_service.run_parser_sync = _seen_parse


async def test_first(config, work_dir, monkeypatch):
    # As a test that fakes the simulator and returns while its job launches.
    monkeypatch.setattr(ExperimentRunner, "submit_netlist", lambda *a, **k: object())
    deck = work_dir / "deck.cir"
    deck.write_text("V1 1 0 1\\nR1 1 0 1k\\n.op\\n.end\\n", encoding="utf-8")
    launcher = type(LTspice.__name__, (LTspice,), {"spice_exe": ["C:/tools/lt.exe"]})
    state = SessionState.create(config, available={"ltspice": launcher})
    args = RunExperimentsInput.model_validate(
        {
            "request_id": "first",
            "circuits": [{"path": str(deck)}],
            "execution": {"wait_s": 0},
            "lint": "off",
        }
    )
    await handle_run_experiments(args, state)
    assert await asyncio.to_thread(HELD.wait, LIVENESS_S)


def test_launch_ended_before_this_test():
    returned = RETURNED.is_set()
    RELEASE.set()  # so the process can exit when the earlier test left it held
    assert returned, "the earlier test's launch was still held when this test began"


def test_no_parse_from_the_earlier_test():
    RELEASE.set()
    assert RETURNED.wait(LIVENESS_S)
    if SUBMITTED.is_set():
        assert PARSED.wait(LIVENESS_S)
    assert not SUBMITTED.is_set(), "the earlier test's launch submitted a run in this test"
    assert PARSES == [], "the earlier test's run was parsed in this test"
"""


def _run_inner(folder: Path, selection: str) -> subprocess.CompletedProcess[str]:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pytest.ini").write_text(_INNER_INI, encoding="utf-8")
    (folder / "conftest.py").write_text(_INNER_CONFTEST, encoding="utf-8")
    (folder / "test_inner.py").write_text(_INNER_TESTS, encoding="utf-8")
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("PYTEST_", "COV_CORE_"))
    }
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(TESTS.parent), os.environ.get("PYTHONPATH")])
    )
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            "-p",
            "no:xdist",
            "-k",
            selection,
            "-v",
        ],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_INNER_RUN_TIMEOUT_S,
        check=False,
    )


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param("test_first or test_launch_ended", id="launch ended at teardown"),
        pytest.param("test_first or test_no_parse", id="no parse in the next test"),
    ],
)
def test_a_held_launch_is_finished_before_the_next_test(tmp_path: Path, selection: str) -> None:
    ran = _run_inner(tmp_path / "inner", selection)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "2 passed" in ran.stdout, ran.stdout
