"""The ``run_code`` tool: a Python snippet in a warm worker that holds the Python API.

Every test here drives a REAL worker process with a real ``Api`` on a
temporary working directory (no simulator), through the tool handler or the
supervisor it uses. One worker serves the module: starting the session is the
whole cost, and what these tests pin — output caps, interrupts, busy,
reset, death, respawn — is exactly the behaviour of one long-lived worker.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path

import psutil
import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import run_code as run_code_module
from ltspice_mcp.tools.run_code import (
    CodeWorker,
    RunCodeInput,
    handle_run_code,
    run_code_memory_limit,
    worker_for,
)
from tests.conftest import (
    LIVENESS_S,
    await_until,
    identify,
    persist_experiment_record,
    process_running,
    start_when,
    wait_until,
    written,
)

# The worker's pipes belong to one event loop: every async test here shares
# the module's loop, and the sync tests carry no mark.
ASYNC = pytest.mark.asyncio(loop_scope="module")

POSIX = os.name != "nt"


@pytest.fixture(scope="module")
def code_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("run-code")


@pytest.fixture(scope="module")
def no_detection() -> Iterator[None]:
    """The worker inherits the environment: keep its session host-independent."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION", "1")
        yield


def _serving_state(work_dir: Path) -> SessionState:
    config = ServerConfig(
        working_dir=work_dir, allowed_paths=[work_dir], log_level="DEBUG", run_code=True
    )
    return SessionState.create(config, available={})


@pytest.fixture(scope="module")
async def state(code_dir: Path, no_detection: None) -> AsyncIterator[SessionState]:
    state = _serving_state(code_dir)
    yield state
    await state.shutdown()


async def run(state: SessionState, code: str, **fields) -> dict:
    result = await handle_run_code(RunCodeInput(code=code, **fields), state)
    assert result.structured_content is not None
    return result.structured_content


def worker_of(reply: dict) -> psutil.Process:
    """The worker that sent ``reply``, by pid and start time.

    Taken while the worker runs. The module's worker was not started by the
    test that kills it, so ``process_running`` has no record of it, and once
    it is gone Windows can give its pid to another process.
    """
    worker = identify(reply["worker_pid"])
    assert worker is not None, reply
    return worker


def _start_timeout_when_written(monkeypatch: pytest.MonkeyPatch, started: Path) -> None:
    """Start the snippet's timeout once the snippet wrote ``started``, so the
    interrupt lands inside it however late the worker starts it."""
    snippet_started = written(started, str.strip)
    start_when(
        monkeypatch,
        CodeWorker,
        "_await_reply",
        lambda *_: snippet_started(),
        what="the snippet to start",
    )


#: A snippet blocked in each wait a timeout has to end; ``hold`` outlasts the test.
_BLOCKING_WAITS = {
    "sleep": "time.sleep({hold})",
    "event": "threading.Event().wait()",
    "lock": "held = threading.Lock()\nheld.acquire()\nheld.acquire()",
    "subprocess": (
        "subprocess.run([sys.executable, '-c', 'import time; time.sleep({hold})'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
    ),
}

#: The waits the Windows interrupt (``_thread.interrupt_main`` in the worker)
#: ends. A wait not listed does not see it, so the worker is killed after the
#: grace; the Windows job of CI holds the list to what Windows does. On POSIX,
#: SIGINT ends every one.
_ENDED_BY_THE_WINDOWS_INTERRUPT: frozenset[str] = frozenset()


# ---------------------------------------------------------------------------
# The surface: registered always, served only when the operator turned it on
# ---------------------------------------------------------------------------


class TestSurface:
    def test_off_takes_it_off_the_surface(self, config: ServerConfig):
        assert config.run_code is True, "the default is on"
        silent = SessionState.create(replace(config, run_code=False), available={})
        assert "run_code" not in {d.name for d in silent.tool_defs}
        assert "run_code" not in silent.tool_dispatch
        # Its arguments do not claim ownership of any wire field either.
        assert "code" not in silent.field_owners

    def test_the_memory_limit_is_the_setting_or_half_the_machine(self, config: ServerConfig):
        assert run_code_memory_limit(512) == 512 * 1024 * 1024
        assert run_code_memory_limit(None) == psutil.virtual_memory().total // 2
        configured = SessionState.create(replace(config, run_code_memory_mb=300), available={})
        assert worker_for(configured).memory_limit_bytes == 300 * 1024 * 1024

    def test_on_puts_it_last_on_the_surface(self, state: SessionState):
        names = [d.name for d in state.tool_defs]
        assert names[-1] == "run_code"
        assert "run_code" in state.tool_dispatch
        assert state.field_owners["code"] == ("run_code",)

    def test_the_gate_is_declared_on_the_registration(self):
        """One declaration: the served surface, the reference table, the
        capabilities entry and the instructions all read it from here."""
        from ltspice_mcp.config import ServerConfig, config_key
        from ltspice_mcp.tools._base import registry

        assert registry.gate_of("run_code") == "run_code"
        assert config_key("run_code") == "tools.run_code"
        # Every gate names a real boolean field, fail-closed at listing time.
        for registered in registry._registered:  # pyright: ignore[reportPrivateUsage]
            if registered.gate is not None:
                assert isinstance(getattr(ServerConfig(), registered.gate), bool)

    def test_empty_code_without_reset_is_refused(self):
        with pytest.raises(ValueError, match="code is empty"):
            RunCodeInput(code="   ")

    def test_the_description_states_the_authority_first(self, state: SessionState):
        definition = {d.name: d for d in state.tool_defs}["run_code"]
        assert definition.description
        first_sentence, second_sentence = definition.description.split(". ")[:2]
        assert "warm worker" in first_sentence
        assert "authority" in second_sentence
        assert definition.annotations is not None
        assert definition.annotations.destructive_hint is True
        assert definition.annotations.read_only_hint is False

    def test_the_descriptions_list_exactly_the_namespace(self, state: SessionState):
        """An advertised name missing from scope is a NameError; a name in scope
        but never advertised goes unused. Both lists come from SNIPPET_NAMES."""
        from types import SimpleNamespace

        from ltspice_mcp.code_worker import (
            SNIPPET_NAMES,
            _namespace,  # pyright: ignore[reportPrivateUsage]
        )

        stub = SimpleNamespace(load_raw=None, measurements=None, reference=None)
        assert set(_namespace(stub)) - {"__name__"} == set(SNIPPET_NAMES)
        definition = {d.name: d for d in state.tool_defs}["run_code"]
        field = RunCodeInput.model_fields["code"].description or ""
        for name in SNIPPET_NAMES:
            assert name in (definition.description or ""), name
            assert name in field, name


# ---------------------------------------------------------------------------
# Running code
# ---------------------------------------------------------------------------


@ASYNC
class TestExecution:
    async def test_reported_worker_pid_is_the_executing_process(self, state: SessionState):
        reply = await run(
            state,
            "import json, os, sys\n"
            "print(json.dumps({'pid': os.getpid(), 'prefix': sys.prefix, "
            "'executable': sys.executable}))",
        )
        assert reply["status"] == "ok", reply
        reported = json.loads(reply["stdout"])
        assert reported == {
            "pid": reply["worker_pid"],
            "prefix": sys.prefix,
            "executable": sys.executable,
        }

    async def test_print_and_trailing_expression(self, state: SessionState):
        reply = await run(state, "print('hi')\n40 + 2")
        assert reply["status"] == "ok"
        assert reply["stdout"] == "hi\n"
        assert reply["result"] == "42"
        assert "error" not in reply
        assert reply["worker_pid"] and reply["worker_pid"] != os.getpid()
        assert reply["exec_seq"] >= 1

    async def test_what_a_snippet_writes_is_not_read_for_calls(self, state: SessionState):
        """A snippet's own text names whatever it likes: its output, its
        result and its error are not the server's words, so the reply check
        does not hold the calls they name to the tools."""
        reply = await run(
            state,
            "print('jobs(status)')\nimport sys\nprint('jobs(wait)', file=sys.stderr)\n'jobs(list)'",
        )
        assert reply["status"] == "ok", reply
        assert reply["stdout"] == "jobs(status)\n"
        failed = await run(state, "raise RuntimeError('try jobs(status)')")
        assert failed["status"] == "error"
        assert "jobs(status)" in failed["error"]["message"]

    async def test_the_namespace_holds_the_engine(self, state: SessionState):
        code = (
            "ops = [n for n in ('run_experiments', 'analyze_results', 'jobs', 'inspect',"
            " 'edit_schematic', 'verify_circuit') if callable(getattr(api, n, None))]\n"
            "print(np.__name__, callable(load_raw), callable(measurements),"
            " callable(window_and_clean), callable(compute_signal_stats),"
            " callable(time_weighted_quantiles))\n"
            "(len(ops), reference('jobs')[:6])"
        )
        reply = await run(state, code)
        assert reply["status"] == "ok", reply
        assert reply["stdout"] == "numpy True True True True True\n"
        assert reply["result"].startswith("(6, ")

    async def test_a_name_set_in_one_snippet_is_there_in_the_next(self, state: SessionState):
        await run(state, "x = 41")
        reply = await run(state, "x + 1")
        assert reply["status"] == "ok", reply
        assert reply["result"] == "42"

    async def test_a_name_never_set_is_not_said_to_be_lost(self, state: SessionState):
        """A NameError on a name no snippet set has nothing to explain: the
        hint neither says that calls start fresh nor that the name was lost."""
        reply = await run(state, "never_set_by_any_snippet")
        assert reply["status"] == "error"
        assert reply["error"]["type"] == "NameError"
        assert "never_set_by_any_snippet" not in reply.get("hint", "")
        assert "fresh" not in reply.get("hint", "")

    async def test_a_snippet_that_rebinds_a_starting_name_does_not_break_the_next(
        self, state: SessionState
    ):
        """Guards the starting names being set again before each snippet:
        without that, one snippet's ``np = None`` breaks every later one."""
        rebound = await run(state, "np = None\napi = None\nreference = 3")
        assert rebound["status"] == "ok", rebound
        reply = await run(state, "(np.__name__, callable(api.jobs), callable(reference))")
        assert reply["result"] == "('numpy', True, True)", reply

    async def test_stdout_keeps_head_and_tail_and_counts_the_rest(self, state: SessionState):
        reply = await run(state, "print('x' * 30000)")
        assert reply["status"] == "ok"
        assert reply["truncated"] is True
        assert reply["chars_dropped"] == 30001 - 16000
        assert "characters elided" in reply["stdout"]
        assert reply["stdout"].startswith("x" * 100)
        assert reply["stdout"].endswith("x" * 100 + "\n")
        assert "capped" in reply["hint"]

    async def test_an_error_is_reported_and_the_worker_survives(self, state: SessionState):
        before = (await run(state, "1"))["worker_pid"]
        reply = await run(state, "print('before')\n1 / 0")
        assert reply["status"] == "error"
        assert reply["error"]["type"] == "ZeroDivisionError"
        assert "ZeroDivisionError" in reply["error"]["traceback_tail"]
        assert reply["stdout"] == "before\n"
        assert reply["worker_pid"] == before
        assert (await run(state, "2 + 2"))["result"] == "4"

    async def test_system_exit_does_not_take_the_worker_down(self, state: SessionState):
        before = (await run(state, "1"))["worker_pid"]
        reply = await run(state, "raise SystemExit(0)")
        assert reply["status"] == "error"
        assert reply["error"]["type"] == "SystemExit"
        assert (await run(state, "1"))["worker_pid"] == before

    async def test_a_reply_of_non_ascii_output_fits_the_pipe(self, state: SessionState):
        """Escaped to six bytes a character, 16k of µ overran the reader's
        default 64 KiB line; the reply is UTF-8 and the reader's line limit
        is sized to the caps."""
        reply = await run(state, "print('µ' * 30000)")
        assert reply["status"] == "ok", reply
        assert reply["truncated"] is True
        assert reply["stdout"].startswith("µ" * 100)

    async def test_a_raw_fd_write_cannot_forge_a_reply(self, state: SessionState):
        forged = json.dumps({"op": "reply", "seq": 1, "status": "ok", "result": "forged"})
        reply = await run(
            state, f"import os\nos.write(1, {(forged + chr(10)).encode()!r})\nprint('clean')"
        )
        assert reply["status"] == "ok"
        assert reply["stdout"] == "clean\n"
        assert "result" not in reply


# ---------------------------------------------------------------------------
# Names kept between snippets, and lost with the worker
# ---------------------------------------------------------------------------


@ASYNC
class TestNamesLost:
    async def test_a_reset_names_what_it_lost_and_a_lost_name_says_so(self, state: SessionState):
        await run(state, "", reset=True)
        held = await run(state, "import json\n_hidden = 1\nx = 41")
        assert held["status"] == "ok", held
        reset = await run(state, "", reset=True)
        # Every name the snippets set, an import's and one with an underscore
        # included, in the order they were set.
        assert reset["worker_restarted"]["names_lost"] == ["json", "_hidden", "x"]
        assert "names_lost_count" not in reset["worker_restarted"]

        lost = await run(state, "x")
        assert lost["error"]["type"] == "NameError"
        # Reported once, on the reset's reply; the NameError names this one name.
        assert "worker_restarted" not in lost
        assert "'x'" in lost["hint"] and "reset requested" in lost["hint"]
        assert "_hidden" not in lost["hint"]

        # A name set again leaves the list: its later NameError is the snippet's own.
        await run(state, "x = 1")
        again = await run(state, "del x\nx")
        assert again["error"]["type"] == "NameError"
        assert "reset requested" not in again.get("hint", "")

    async def test_names_lost_holds_the_fifty_set_last_and_counts_the_rest(
        self, state: SessionState
    ):
        await run(state, "", reset=True)
        held = await run(
            state, "import json\n_hidden = 1\nfor i in range(60):\n    globals()[f'n{i}'] = i"
        )
        assert held["status"] == "ok", held
        reset = await run(state, "", reset=True)
        # json, _hidden, i and n0..n59: 63 names, of which the last 50 are n10..n59.
        assert reset["worker_restarted"]["names_lost"] == [f"n{i}" for i in range(10, 60)]
        assert reset["worker_restarted"]["names_lost_count"] == 63


# ---------------------------------------------------------------------------
# A module of the user's that changed on disk
# ---------------------------------------------------------------------------


def _write_module(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


async def _fresh(state: SessionState) -> None:
    """A worker that holds no module of an earlier test: one change reads
    every module of the user's again."""
    await run(state, "", reset=True)


@ASYNC
class TestModulesReread:
    async def test_a_module_that_changed_on_disk_is_read_again(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "reread_lib.py"
        _write_module(lib, "VALUE = 1\n\ndef f():\n    return 1\n\nclass C:\n    n = 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import reread_lib\nfrom reread_lib import f, VALUE, C\nreread_lib.f()",
        )
        assert first["result"] == "1", first
        assert "modules_reread" not in first
        # A different size, so the change is seen whatever the clock's resolution.
        _write_module(lib, "VALUE = 2\n\ndef f():\n    return 2\n\nclass C:\n    n = 2\n# two\n")
        second = await run(state, "import reread_lib\n(reread_lib.f(), f(), C.n, VALUE)")
        # The module, a function and a class taken from it are the new code; a
        # value taken with from-import keeps the value it had.
        assert second["result"] == "(2, 2, 2, 1)", second
        assert second["modules_reread"] == [{"module": "reread_lib"}]
        unchanged = await run(state, "reread_lib.f()")
        assert unchanged["result"] == "2"
        assert "modules_reread" not in unchanged

    async def test_a_changed_package_is_dropped_with_its_submodules(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        package = tmp_path / "reread_pkg"
        package.mkdir()
        _write_module(package / "__init__.py", "from . import sub\nTOP = 1\n")
        _write_module(package / "sub.py", "def g():\n    return 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import reread_pkg\n(reread_pkg.TOP, reread_pkg.sub.g())",
        )
        assert first["result"] == "(1, 1)", first
        _write_module(package / "__init__.py", "from . import sub\nTOP = 2\n# two\n")
        second = await run(state, "(reread_pkg.TOP, reread_pkg.sub.g())")
        assert second["result"] == "(2, 1)", second
        assert second["modules_reread"] == [{"module": "reread_pkg"}, {"module": "reread_pkg.sub"}]

    async def test_a_changed_submodule_is_read_again_through_its_package(
        self, state: SessionState, tmp_path: Path
    ):
        """``import pkg.sub`` binds the package, not the submodule: the package
        has to hold the new submodule for ``pkg.sub`` to run the new code."""
        await _fresh(state)
        package = tmp_path / "reread_subpkg"
        package.mkdir()
        _write_module(package / "__init__.py", "")
        _write_module(package / "sub.py", "def g():\n    return 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import reread_subpkg.sub\nreread_subpkg.sub.g()",
        )
        assert first["result"] == "1", first
        _write_module(package / "sub.py", "def g():\n    return 2\n# two\n")
        second = await run(state, "reread_subpkg.sub.g()")
        assert second["result"] == "2", second
        assert second["modules_reread"] == [
            {"module": "reread_subpkg"},
            {"module": "reread_subpkg.sub"},
        ]

    @pytest.mark.parametrize("reached", ["directly", "through a link"])
    async def test_a_module_changed_within_its_second_to_the_same_size_is_read_again(
        self, state: SessionState, tmp_path: Path, reached: str
    ):
        """Python's bytecode cache keeps a source's time in whole seconds and
        its size, so such a change imported as the old code while the reply
        said it was read again. Through a link, the cache sits beside the
        link, not beside the file it points to."""
        await _fresh(state)
        module = "same_size_lib" if reached == "directly" else "linked_same_size_lib"
        lib = tmp_path / f"{module}.py"
        if reached != "directly":
            if sys.platform == "win32":
                pytest.skip("a symlink needs a privilege on Windows")
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            target = elsewhere / "target.py"
            target.touch()
            lib.symlink_to(target)
        second = 1_700_000_000 * 10**9
        _write_module(lib, "VALUE = 1\n")
        os.utime(lib, ns=(second + 1_000, second + 1_000))
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            f"import {module}\n{module}.VALUE",
        )
        assert first["result"] == "1", first
        _write_module(lib, "VALUE = 2\n")
        os.utime(lib, ns=(second + 2_000, second + 2_000))
        reply = await run(state, f"{module}.VALUE")
        assert reply["result"] == "2", reply
        assert reply["modules_reread"] == [{"module": module}]

    async def test_a_module_shipped_as_bytecode_alone_is_read_again_not_removed(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        import py_compile

        source = tmp_path / "pyc_only_src.py"
        compiled = tmp_path / "pyc_only_lib.pyc"
        _write_module(source, "VALUE = 1\n")
        py_compile.compile(str(source), cfile=str(compiled), doraise=True)
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import pyc_only_lib\npyc_only_lib.VALUE",
        )
        assert first["result"] == "1", first
        _write_module(source, "VALUE = 22\n")
        py_compile.compile(str(source), cfile=str(compiled), doraise=True)
        reply = await run(state, "pyc_only_lib.VALUE")
        assert reply["result"] == "22", reply
        assert reply["modules_reread"] == [{"module": "pyc_only_lib"}]
        assert compiled.exists()

    async def test_a_changed_module_no_name_holds_is_left_to_the_snippets_own_import(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "unheld_lib.py"
        _write_module(lib, "VALUE = 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import unheld_lib\ndel unheld_lib",
        )
        assert first["status"] == "ok", first
        _write_module(lib, "VALUE = (\n# no longer imports\n")
        reply = await run(state, "1")
        assert "modules_reread" not in reply
        assert "modules_not_reread" not in reply
        imported = await run(state, "import unheld_lib")
        assert imported["error"]["type"] == "SyntaxError"

    @pytest.mark.parametrize(
        ("change", "error"),
        [("broken", "SyntaxError"), ("deleted", "ModuleNotFoundError")],
    )
    async def test_a_module_that_cannot_be_read_again_unbinds_its_names(
        self, state: SessionState, tmp_path: Path, change: str, error: str
    ):
        """No snippet runs against code its file no longer holds: the names
        bound to the module and to its functions are unbound, the reply says
        which and why, and a later use of one says the same."""
        await _fresh(state)
        module = f"unread_{change}"
        lib = tmp_path / f"{module}.py"
        _write_module(lib, "def g():\n    return 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            f"import {module}\nfrom {module} import g as g_{change}\ng_{change}()",
        )
        assert first["result"] == "1", first
        if change == "broken":
            _write_module(lib, "def g(:\n    return 2\n")
        else:
            lib.unlink()
        reply = await run(state, "1")
        assert "modules_reread" not in reply
        [entry] = reply["modules_not_reread"]
        assert entry["module"] == module
        assert entry["error"].startswith(f"{error}: ")
        assert "\n" not in entry["error"]
        assert entry["names_unbound"] == [module, f"g_{change}"]

        unbound = await run(state, f"g_{change}")
        assert unbound["error"]["type"] == "NameError"
        assert module in unbound["hint"] and error in unbound["hint"]
        # The snippet's own import raises the real error.
        imported = await run(state, f"import {module}")
        assert imported["error"]["type"] == error

    async def test_a_name_the_changed_module_no_longer_defines_is_unbound(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "shrunk_lib.py"
        _write_module(lib, "def f():\n    return 1\n\ndef g():\n    return 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "from shrunk_lib import f, g\n(f(), g())",
        )
        assert first["result"] == "(1, 1)", first
        _write_module(lib, "def g():\n    return 2\n")
        reply = await run(state, "g()")
        assert reply["result"] == "2", reply
        assert reply["modules_reread"] == [{"module": "shrunk_lib", "names_unbound": ["f"]}]
        gone = await run(state, "f()")
        assert gone["error"]["type"] == "NameError"
        assert "'shrunk_lib'" in gone["hint"] and "no longer defines" in gone["hint"]

    async def test_a_closure_or_lambda_of_a_changed_module_keeps_its_value(
        self, state: SessionState, tmp_path: Path
    ):
        """Only what the module defines at a name is bound to the new code;
        a lambda or a function a factory made is no name of the module's,
        so it keeps its old value, as an instance does."""
        await _fresh(state)
        lib = tmp_path / "made_lib.py"
        _write_module(
            lib,
            "square = lambda x: x * x\n\ndef make(n):\n    def g():\n        return n\n"
            "    return g\n",
        )
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import made_lib\nsq = made_lib.square\ng3 = made_lib.make(3)\n(sq(2), g3())",
        )
        assert first["result"] == "(4, 3)", first
        _write_module(lib, lib.read_text(encoding="utf-8") + "# two\n")
        reply = await run(state, "(sq(2), g3())")
        assert reply["result"] == "(4, 3)", reply
        assert reply["modules_reread"] == [{"module": "made_lib"}]

    async def test_a_change_reads_again_the_modules_that_import_the_changed_one(
        self, state: SessionState, tmp_path: Path
    ):
        """A module that holds another module's object, here ``s3a`` holding
        ``s3b``, runs the new code only when it is read again too."""
        await _fresh(state)
        _write_module(tmp_path / "chain_b.py", "VALUE = 1\n")
        _write_module(
            tmp_path / "chain_a.py", "import chain_b\n\ndef h():\n    return chain_b.VALUE\n"
        )
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\nfrom chain_a import h\nh()",
        )
        assert first["result"] == "1", first
        _write_module(tmp_path / "chain_b.py", "VALUE = 2\n# two\n")
        reply = await run(state, "h()")
        assert reply["result"] == "2", reply
        assert reply["modules_reread"] == [{"module": "chain_a"}, {"module": "chain_b"}]

        _write_module(tmp_path / "chain_b.py", "VALUE = (\n")
        broken = await run(state, "1")
        assert "modules_reread" not in broken
        entries = {e["module"]: e for e in broken["modules_not_reread"]}
        assert sorted(entries) == ["chain_a", "chain_b"], broken
        assert entries["chain_a"]["names_unbound"] == ["h"]
        assert "names_unbound" not in entries["chain_b"]
        assert all(e["error"].startswith("SyntaxError: ") for e in entries.values())
        unbound = await run(state, "h()")
        assert unbound["error"]["type"] == "NameError"
        assert "'chain_a'" in unbound["hint"]

    async def test_a_module_changed_by_the_snippet_that_imported_it_is_read_again(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "rewritten_lib.py"
        _write_module(lib, "VALUE = 1\n")
        first = await run(
            state,
            f"import sys, pathlib\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import rewritten_lib\nseen = rewritten_lib.VALUE\n"
            f"pathlib.Path({str(lib)!r}).write_text('VALUE = 2\\n# two\\n')\nseen",
        )
        assert first["result"] == "1", first
        reply = await run(state, "rewritten_lib.VALUE")
        assert reply["result"] == "2", reply
        assert reply["modules_reread"] == [{"module": "rewritten_lib"}]

    async def test_a_reread_the_timeout_ends_leaves_the_module_to_the_next_import(
        self, state: SessionState, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """No name is left on the old code: the names the module held are
        unbound until an import of it completes."""
        await _fresh(state)
        lib = tmp_path / "slow_reread_lib.py"
        started, release = tmp_path / "started", tmp_path / "release"
        _write_module(lib, "VALUE = 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import slow_reread_lib\nslow_reread_lib.VALUE",
        )
        assert first["result"] == "1", first
        _write_module(
            lib,
            f"import pathlib, time\npathlib.Path({str(started)!r}).write_text('1')\n"
            f"while not pathlib.Path({str(release)!r}).exists():\n"
            "    time.sleep(0.01)\nVALUE = 2\n",
        )
        _start_timeout_when_written(monkeypatch, started)
        # timing: the snippet timeout under test
        reply = await run(state, "slow_reread_lib.VALUE", timeout_s=1)
        assert reply["status"] == "timeout", reply
        assert reply["worker_pid"] == first["worker_pid"]
        [entry] = reply["modules_not_reread"]
        assert entry["module"] == "slow_reread_lib"
        assert entry["error"].startswith("KeyboardInterrupt")
        assert entry["names_unbound"] == ["slow_reread_lib"]

        unbound = await run(state, "slow_reread_lib.VALUE")
        assert unbound["error"]["type"] == "NameError"
        assert "'slow_reread_lib'" in unbound["hint"]
        release.touch()
        imported = await run(state, "import slow_reread_lib\nslow_reread_lib.VALUE")
        assert imported["result"] == "2", imported

    async def test_a_reread_of_a_cancelled_call_is_reported_by_the_next_reply(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "cancelled_reread_lib.py"
        started = tmp_path / "started"
        _write_module(lib, "VALUE = 1\n")
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
            "import cancelled_reread_lib\ncancelled_reread_lib.VALUE",
        )
        assert first["result"] == "1", first
        _write_module(lib, "VALUE = 2\n# two\n")
        snippet = (
            f"import pathlib, time\npathlib.Path({str(started)!r}).write_text('1')\n"
            "while True:\n    time.sleep(0.01)"
        )
        task = asyncio.ensure_future(run(state, snippet))
        await await_until(written(started, str.strip), what="the snippet to start")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        async def served() -> dict | None:
            reply = await run(state, "cancelled_reread_lib.VALUE")
            return None if reply["status"] == "busy" else reply

        reply = await await_until(
            served, what="the interrupted worker to be served", interval_s=0.05
        )
        assert reply["result"] == "2", reply
        assert reply["worker_pid"] == first["worker_pid"]
        assert reply["modules_reread"] == [{"module": "cancelled_reread_lib"}]

    @pytest.mark.skipif(POSIX, reason="a path spelled in another case is another path on POSIX")
    async def test_a_module_imported_through_another_spelling_of_its_folder_is_read_again(
        self, state: SessionState, tmp_path: Path
    ):
        await _fresh(state)
        lib = tmp_path / "spelled_lib.py"
        _write_module(lib, "VALUE = 1\n")
        spelled = str(tmp_path).swapcase()
        first = await run(
            state,
            f"import sys\nsys.path.insert(0, {spelled!r})\nimport spelled_lib\nspelled_lib.VALUE",
        )
        assert first["result"] == "1", first
        _write_module(lib, "VALUE = 2\n# two\n")
        second = await run(state, "spelled_lib.VALUE")
        assert second["result"] == "2", second
        assert second["modules_reread"] == [{"module": "spelled_lib"}]


class TestUserFiles:
    """Which modules are the user's: a file under the interpreter, its
    site-packages or this package is not, however its path is spelled."""

    def test_a_file_under_the_interpreter_reached_through_a_link_is_not_the_users(
        self, tmp_path: Path
    ):
        if sys.platform == "win32":
            pytest.skip("a symlink needs a privilege on Windows")
        from ltspice_mcp.code_worker import _ModuleWatch  # pyright: ignore[reportPrivateUsage]

        link = tmp_path / "prefix-link"
        link.symlink_to(sys.prefix, target_is_directory=True)
        watch = _ModuleWatch()
        assert watch.user_file(str(link / "lib" / "anything.py")) is None
        assert watch.user_file(str(tmp_path / "mine.py")) is not None

    def test_a_file_under_the_interpreter_spelled_in_another_case_is_not_the_users(self):
        if sys.platform != "win32":
            pytest.skip("a path spelled in another case is another path on POSIX")
        from ltspice_mcp.code_worker import _ModuleWatch  # pyright: ignore[reportPrivateUsage]

        watch = _ModuleWatch()
        assert watch.user_file(os.path.join(sys.prefix.swapcase(), "Lib", "anything.py")) is None


# ---------------------------------------------------------------------------
# Time, concurrency, lifetime
# ---------------------------------------------------------------------------


@ASYNC
class TestLifetime:
    async def test_a_fresh_worker_has_the_tool_modules_loaded(self, state: SessionState):
        """An op's first call imported the tool modules inside the snippet, over
        a second of its timeout_s; on Windows that carried a bounded wait past
        the timeout, and the worker was killed with the job it owned."""
        await run(state, "", reset=True)
        reply = await run(state, "import sys\n'ltspice_mcp.tools.jobs' in sys.modules")
        assert reply["result"] == "True", reply

    async def test_a_wait_ends_before_the_timeout_and_names_its_job(self, state: SessionState):
        """A snippet blocked on a job that outlasts its timeout_s ends on its
        own, naming the job; the worker, and so the job, is kept on every
        platform. Before, the timeout interrupted it with nothing said of the
        job, and on Windows killed the worker that owned it."""
        before = (await run(state, "1"))["worker_pid"]
        deck = state.working_dir / "held.cir"
        deck.write_text(".op\n.end\n", encoding="utf-8", newline="\n")
        # Running, and owned by this live process, so the worker's wait never ends.
        persist_experiment_record(
            state.working_dir, deck, "exp-held", status="running", owner_pid=os.getpid()
        )
        try:
            # timing: the snippet timeout under test
            reply = await run(state, "api.wait('exp-held')", timeout_s=2)
        finally:
            persist_experiment_record(state.working_dir, deck, "exp-held")
        assert reply["status"] == "timeout", reply
        assert reply["error"]["type"] == "ApiInterrupted"
        assert "'exp-held' is still running" in reply["error"]["message"]
        assert "api.wait('exp-held')" in reply["error"]["message"]
        after = await run(state, "1")
        assert after["worker_pid"] == before
        assert "worker_restarted" not in after

    async def test_timeout_interrupts_and_keeps_the_worker_and_its_names(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """A snippet running Python code ends at its timeout and the worker,
        with every name it holds, is kept, on every platform. Before, Windows
        killed the worker at the timeout."""
        before = (await run(state, "kept_past_the_timeout = 7"))["worker_pid"]
        started = tmp_path / "timeout-started"
        _start_timeout_when_written(monkeypatch, started)
        snippet = (
            "import pathlib, time\nprint('started')\n"
            f"pathlib.Path({str(started)!r}).write_text('1')\n"
            "while True:\n    time.sleep(0.01)"
        )
        # timing: the snippet timeout under test
        reply = await run(state, snippet, timeout_s=1)
        assert reply["status"] == "timeout", reply
        assert reply["stdout"] == "started\n"
        assert "timeout_s" in reply["hint"]
        after = await run(state, "kept_past_the_timeout")
        assert after["result"] == "7", after
        assert after["worker_pid"] == before
        assert after["exec_seq"] == reply["exec_seq"] + 1
        assert "worker_restarted" not in after

    @pytest.mark.parametrize("wait", sorted(_BLOCKING_WAITS))
    async def test_a_timeout_ends_a_snippet_blocked_in_a_wait(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wait: str
    ):
        """What a timeout does to a snippet blocked in each wait: the interrupt
        ends it and the worker keeps its names, or the wait does not see the
        interrupt and the worker is killed after the grace, and the next reply
        names what it held. Either way the reply comes within the grace."""
        before = (await run(state, "held_through_the_wait = 1"))["worker_pid"]
        started = tmp_path / "wait-started"
        _start_timeout_when_written(monkeypatch, started)
        snippet = (
            "import pathlib, subprocess, sys, threading, time\n"
            f"pathlib.Path({str(started)!r}).write_text('1')\n"
            + _BLOCKING_WAITS[wait].format(hold=2 * LIVENESS_S)
        )
        # The snippet blocks past LIVENESS_S, so a call that waited it out fails here.
        reply = await asyncio.wait_for(
            # timing: the snippet timeout under test
            run(state, snippet, timeout_s=1),
            LIVENESS_S,
        )
        assert reply["status"] == "timeout", reply
        after = await run(state, "held_through_the_wait")
        if POSIX or wait in _ENDED_BY_THE_WINDOWS_INTERRUPT:
            assert after["result"] == "1", after
            assert after["worker_pid"] == before
            assert "worker_restarted" not in after
        else:
            assert after["error"]["type"] == "NameError", after
            restarted = after["worker_restarted"]
            assert restarted["previous_pid"] == before
            assert restarted["reason"] == "killed after a timeout"
            assert "held_through_the_wait" in restarted["names_lost"]

    async def test_a_snippet_that_swallows_the_interrupt_is_killed(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        # timing: the grace under test, read at call time; the worker never answers the interrupt
        monkeypatch.setattr(run_code_module, "INTERRUPT_GRACE_S", 0.5)
        # A call that has already returned makes the worker ignore the
        # interrupt, so it is ignored wherever it lands: before the timed
        # snippet starts or inside it.
        ignore = "import signal\nsignal.signal(signal.SIGINT, lambda *_: None)\nswallowed = 1"
        ignoring = await run(state, ignore)
        assert ignoring["status"] == "ok", ignoring
        before = ignoring["worker_pid"]
        # The snippet runs past LIVENESS_S, so a call that waited it out fails here.
        reply = await asyncio.wait_for(
            run(
                state,
                f"import time\nend = time.monotonic() + {2 * LIVENESS_S}\n"
                "while time.monotonic() < end:\n    time.sleep(0.01)",
                # timing: the snippet timeout under test
                timeout_s=1,
            ),
            LIVENESS_S,
        )
        assert reply["status"] == "timeout"
        after = await run(state, "'fresh'")
        assert after["status"] == "ok"
        assert after["worker_pid"] != before
        restarted = after["worker_restarted"]
        assert restarted["previous_pid"] == before
        assert restarted["reason"] == "killed after a timeout"
        assert "swallowed" in restarted["names_lost"]
        assert not process_running(before)

    @pytest.mark.parametrize("stop", ["reset", "exit"])
    async def test_killing_the_worker_takes_its_children_with_it(
        self, state: SessionState, stop: str
    ):
        reply = await run(
            state,
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid",
        )
        assert reply["status"] == "ok", reply
        child = psutil.Process(int(reply["result"]))
        try:
            if stop == "reset":
                assert (await run(state, "", reset=True))["status"] == "reset"
            else:
                assert (await run(state, "import os; os._exit(3)"))["status"] == "error"
            await asyncio.to_thread(child.wait, timeout=LIVENESS_S)
        finally:
            if child.is_running():
                child.kill()

    async def test_a_worker_that_died_between_calls_is_not_signalled_by_its_pid(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        """The worker exits between calls and is reaped, so the system may
        give its pid, and the group id that is the same number, to another
        process. The next call replaces the worker and signals nothing by that
        pid: what the worker left in its group was stopped when it exited."""
        if os.name == "nt":
            pytest.skip("Windows has no process groups to signal")
        before = (await run(state, "1"))["worker_pid"]
        worker = worker_for(state)
        assert worker.process is not None
        os.kill(before, signal.SIGKILL)
        await worker.process.wait()
        await worker.settled()

        signalled: list[int] = []
        killpg, kill = os.killpg, os.kill

        def record_killpg(pgid: int, sig: int) -> None:
            signalled.append(pgid)
            killpg(pgid, sig)

        def record_kill(pid: int, sig: int) -> None:
            signalled.append(pid)
            kill(pid, sig)

        monkeypatch.setattr(os, "killpg", record_killpg)
        monkeypatch.setattr(os, "kill", record_kill)
        reply = await run(state, "'replaced'")
        monkeypatch.undo()

        assert reply["status"] == "ok"
        assert {k: reply["worker_restarted"][k] for k in ("previous_pid", "reason")} == {
            "previous_pid": before,
            "reason": "the worker exited",
        }
        assert before not in signalled

    async def test_a_second_call_while_one_runs_is_busy(self, state: SessionState):
        # The first snippet runs until the test releases it, so both later
        # calls land while it is running however long they take to arrive.
        release = state.working_dir / "release"
        held = (
            "import pathlib, time\n"
            f"while not pathlib.Path({str(release)!r}).exists():\n"
            "    time.sleep(0.01)\n"
            "'first'"
        )
        first = asyncio.ensure_future(run(state, held))
        await await_until(lambda: worker_for(state).running is not None)
        second = await run(state, "2")
        assert second["status"] == "busy"
        assert second["running"]["phase"] == "running"
        assert "same_code" not in second["running"]
        assert 0 <= second["running"]["elapsed_s"] < LIVENESS_S
        assert "One snippet" in second["hint"]
        same = await run(state, held)
        assert same["status"] == "busy"
        assert same["running"]["same_code"] is True
        release.write_text("go")
        done = await first
        assert done["status"] == "ok"
        assert done["result"] == "'first'"
        assert second["running"]["exec_seq"] == done["exec_seq"]

    async def test_a_call_during_a_slow_boot_is_busy(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        # A second call landing while the first is still booting the worker
        # read the reply pipe alongside it instead of being answered busy.
        worker = worker_for(state)
        await run(state, "", reset=True)
        boot = worker._ensure  # pyright: ignore[reportPrivateUsage]
        booting = asyncio.Event()
        boot_released = asyncio.Event()

        async def held_boot() -> None:
            booting.set()
            await boot_released.wait()
            await boot()

        monkeypatch.setattr(worker, "_ensure", held_boot)
        first = asyncio.ensure_future(run(state, "'first'"))
        await asyncio.wait_for(booting.wait(), LIVENESS_S)
        second = await run(state, "2")
        boot_released.set()
        assert second["status"] == "busy", second
        done = await first
        assert done["status"] == "ok", done
        assert second["running"]["exec_seq"] == done["exec_seq"]

    async def test_reset_restarts_the_worker(self, state: SessionState):
        await run(state, "", reset=True)
        before = (await run(state, "1"))["worker_pid"]
        reply = await run(state, "", reset=True)
        assert reply["status"] == "reset"
        # A worker that held no names loses none, and the reply says nothing of names.
        assert reply["worker_restarted"] == {"previous_pid": before, "reason": "reset requested"}
        after = await run(state, "1")
        assert after["worker_pid"] != before
        assert "worker_restarted" not in after
        assert after["exec_seq"] == reply["exec_seq"] + 1

    async def test_worker_death_is_reported_and_the_next_call_respawns(self, state: SessionState):
        before = (await run(state, "1"))["worker_pid"]
        reply = await run(state, "import os\nos._exit(3)")
        assert reply["status"] == "error"
        assert reply["error"]["type"] == "WorkerDied"
        after = await run(state, "'back'")
        assert after["status"] == "ok"
        assert after["result"] == "'back'"
        assert after["worker_pid"] != before
        assert {k: after["worker_restarted"][k] for k in ("previous_pid", "reason")} == {
            "previous_pid": before,
            "reason": "the worker exited",
        }
        assert "interrupted" in after["hint"]

    async def test_a_cancelled_call_interrupts_and_the_next_call_is_served(
        self, state: SessionState, tmp_path: Path
    ):
        """On every platform; before, Windows killed the worker of a cancelled call."""
        before = (await run(state, "1"))["worker_pid"]
        started = tmp_path / "started"
        snippet = (
            f"import pathlib, time\npathlib.Path({str(started)!r}).write_text('1')\n"
            "while True:\n    time.sleep(0.01)"
        )
        task = asyncio.ensure_future(run(state, snippet))
        # The interrupt must land in the snippet's sleep, not before it starts.
        await await_until(written(started, str.strip), what="the snippet to start")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The interrupted reply is drained in the background; a call landing
        # inside that window is busy in the interrupting phase, never queued.
        async def served() -> dict | None:
            reply = await run(state, "1")
            if reply["status"] == "busy":
                assert reply["running"]["phase"] == "interrupting"
                return None
            return reply

        reply = await await_until(
            served, what="the interrupted worker to be served", interval_s=0.05
        )
        assert reply["status"] == "ok"
        assert reply["worker_pid"] == before

    async def test_shutdown_closes_the_worker(self, code_dir: Path, no_detection: None):
        own = _serving_state(code_dir)
        reply = await run(own, "1")
        worker = worker_for(own)
        assert worker.process is not None and worker.process.returncode is None
        await own.shutdown()
        assert worker.process is None
        # The process itself is gone, not just forgotten.
        assert not process_running(reply["worker_pid"])

    async def test_a_snippet_over_the_memory_limit_stops_the_worker(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        """A snippet that holds more than its limit is stopped with its worker,
        and the reply says so and names the setting; the next call runs on a
        fresh worker that says why. Before, nothing but the machine's own
        memory bounded what a snippet could take."""
        before = worker_of(await run(state, "1"))
        worker = worker_for(state)
        held = worker._held_bytes()
        assert held is not None
        # Room for the snippet's own interpreter work, far less than it takes.
        monkeypatch.setattr(worker, "memory_limit_bytes", held + 64 * 1024 * 1024)
        reply = await run(
            state,
            # timing: held until the watch stops the worker; timeout_s caps a miss
            "import time\nblock = b'x' * (512 * 1024 * 1024)\ntime.sleep(60)",
            timeout_s=LIVENESS_S,
        )
        assert reply["status"] == "error", reply
        assert reply["error"]["type"] == "MemoryLimit"
        assert "[tools] run_code_memory_mb" in reply["error"]["message"]
        assert "run_code_memory_mb" in reply["hint"]
        assert not process_running(before)
        after = await run(state, "1")
        assert after["status"] == "ok", after
        assert after["worker_restarted"]["reason"] == "stopped over its memory limit"

    async def test_a_worker_over_its_limit_between_snippets_is_replaced_before_one_runs(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        """Memory the worker kept after a snippet, or that a job it runs between
        calls took, is not charged to the next snippet: a worker over its limit
        when a snippet arrives is replaced, and the snippet runs on the fresh
        one. Before, the snippet was stopped for memory it never took."""
        before = worker_of(await run(state, "1"))
        worker = worker_for(state)
        held = worker._held_bytes()
        assert held is not None
        kept = await run(state, "rows = [b'x' * (256 * 1024 * 1024)]")
        assert kept["status"] == "ok", kept
        monkeypatch.setattr(worker, "memory_limit_bytes", held + 128 * 1024 * 1024)
        reply = await run(state, "print('ran')")
        assert reply["status"] == "ok", reply
        assert reply["stdout"] == "ran\n"
        assert "before this snippet" in reply["worker_restarted"]["reason"]
        # The names that held the memory went with the worker, and the reply says so.
        assert "rows" in reply["worker_restarted"]["names_lost"]
        assert not process_running(before)

    async def test_a_limit_below_a_fresh_workers_size_is_refused_without_running(
        self, state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        """No worker fits under such a limit, so no snippet is blamed for it:
        the call says the limit is too low for the worker to start, and by how
        much, instead of answering that the snippet held too much."""
        await run(state, "1")
        worker = worker_for(state)
        monkeypatch.setattr(worker, "memory_limit_bytes", 1024 * 1024)
        reply = await run(state, "print('ran')")
        assert reply["status"] == "error", reply
        assert reply["error"]["type"] == "MemoryLimit"
        assert "did not run" in reply["error"]["message"]
        assert reply["stdout"] == ""
        assert "run_code_memory_mb" in reply["hint"]
        assert worker.process is None

    async def test_a_worker_that_cannot_start_is_a_structured_error(self, tmp_path: Path):
        worker = CodeWorker(tmp_path / "missing", None)
        reply = await worker.run("1", 5.0, False)
        assert reply["status"] == "error"
        assert reply["error"]["type"] == "WorkerBootFailed"
        assert reply["worker_pid"] is None


# ---------------------------------------------------------------------------
# The worker on its own: parent death, import weight
# ---------------------------------------------------------------------------


class TestWorkerProcess:
    @pytest.mark.skipif(POSIX, reason="Windows closes the supervisor's Job Object handle")
    def test_supervisor_death_stops_worker_and_child(self, tmp_path: Path):
        pid_file = tmp_path / "owned-processes.json"
        snippet = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid"
        )
        program = (
            "import asyncio, json, sys\n"
            "from pathlib import Path\n"
            "from ltspice_mcp.tools.run_code import CodeWorker\n"
            "async def main():\n"
            "    worker = CodeWorker(Path(sys.argv[1]), None)\n"
            f"    reply = await worker.run({snippet!r}, 30, False)\n"
            "    assert reply['status'] == 'ok', reply\n"
            "    Path(sys.argv[2]).write_text(json.dumps([worker.pid, int(reply['result'])]))\n"
            "    await asyncio.Event().wait()\n"
            "asyncio.run(main())\n"
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", program, str(tmp_path), str(pid_file)],
            env={**os.environ, "LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION": "1"},
        )
        owned = []
        try:
            pids = wait_until(written(pid_file, json.loads), what="the worker and child to start")
            owned = [psutil.Process(pid) for pid in pids]
            parent.kill()
            parent.wait(timeout=LIVENESS_S)
            for process in owned:
                process.wait(timeout=LIVENESS_S)
        finally:
            if parent.poll() is None:
                parent.kill()
            parent.wait(timeout=LIVENESS_S)
            for process in owned:
                if process.is_running():
                    process.kill()

    def test_parent_death_interrupts_the_snippet_and_exits_the_worker(self, tmp_path: Path):
        """The end of the request pipe interrupts a running snippet on every
        platform, so the worker closes its session before it exits. Before,
        Windows left the snippet running until the exit timer."""
        interrupted = tmp_path / "interrupted"
        started = tmp_path / "started"
        # Started inside the try, so the interrupt cannot land before it.
        snippet = (
            "import pathlib, time\n"
            "try:\n"
            f"    pathlib.Path({str(started)!r}).write_text('1')\n"
            "    while True:\n"
            "        time.sleep(0.01)\n"
            "except KeyboardInterrupt:\n"
            f"    pathlib.Path({str(interrupted)!r}).write_text('1')\n"
            "    raise"
        )
        env = {**os.environ, "LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION": "1"}
        proc = subprocess.Popen(
            [sys.executable, "-m", "ltspice_mcp.code_worker", str(tmp_path), ""],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=tmp_path,
            text=True,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            ready = json.loads(proc.stdout.readline())
            assert ready["op"] == "ready"
            proc.stdin.write(json.dumps({"op": "run", "seq": 1, "code": snippet}) + "\n")
            proc.stdin.flush()
            wait_until(written(started, str.strip), what="the snippet to start")
            # The parent "dies": its end of the request pipe closes.
            proc.stdin.close()
            assert wait_until(written(interrupted, str.strip), what="the interrupt") == "1"
            assert proc.wait(timeout=LIVENESS_S) == 0
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_the_worker_imports_no_server_modules(self):
        probe = (
            "import sys, ltspice_mcp.code_worker\n"
            "print(sorted(m for m in sys.modules if m == 'mcp' or m.startswith('ltspice_mcp.tools')))"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"


def test_the_numpy_names_the_guide_says_to_replace_fail_and_their_replacements_work():
    """The Python guide names NumPy 1 spellings a snippet's ``np`` lacks, each
    with what to write; each is checked against the NumPy this package runs."""
    import re
    import warnings
    from importlib.resources import files

    import numpy as np

    guide = files("ltspice_mcp") / "assets" / "guide" / "python.md"
    text = " ".join(guide.read_text(encoding="utf-8").split())
    pairs = re.findall(r"`([^`]+)`(?: \(or `[^`]+`\))? for `([^`]+)`", text)
    assert {old for _new, old in pairs} == {"np.trapz", "a.ptp()", "np.in1d"}, pairs
    a = np.arange(4.0)
    scope = {"np": np, "a": a}
    for new, old in pairs:
        # Removed in the locked NumPy; on an earlier 2.x, deprecated.
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            with pytest.raises((AttributeError, DeprecationWarning)):
                eval(old if old.endswith(")") else f"{old}(a)", scope)
        eval(new if new.endswith(")") else f"{new}(a, a)", scope)


def test_the_description_and_the_timeout_field_say_the_same_of_a_timeout():
    """A wait on a run ends before ``timeout_s`` and the job keeps running
    (``Api._waits_ending_at``); a timeout elsewhere interrupts the snippet, on
    every platform, and kills the worker, with its jobs and names, only past
    the grace (``CodeWorker._interrupt``, ``_lost``)."""
    from ltspice_mcp.tools import registry
    from ltspice_mcp.tools.run_code import INTERRUPT_GRACE_S, RunCodeInput

    defs, _ = registry.get_tools()
    description = next(d for d in defs if d.name == "run_code").description or ""
    field = RunCodeInput.model_fields["timeout_s"].description or ""
    for text in (description, field):
        assert "ends just before it, naming the job, which keeps running" in text, text
    assert "cancels a run" not in description
    assert f"when it does not stop within {INTERRUPT_GRACE_S:g} s" in description
    assert "on Windows" not in description
    assert "fresh namespace" not in description
