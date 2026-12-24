"""Waiting rules the suite holds itself to, checked rather than documented.

Every race the suite has hit had the same shape: a test waited on something
other than what it then asserted — a file disappearing, a fixed sleep, a
timeout sized for the machine it was written on — and lost on a slower
runner. These checks make the rules mechanical.

Source side: every task the server starts has an owner that can await it.
A direct ``create_task``/``ensure_future`` outside ``BackgroundTasks`` must be
listed here with that owner, so a new one is a decision someone wrote down.

Test side: see the rules below ``_SOURCE_SPAWNS``. A line that has to break
one says why with a ``# timing: <reason>`` comment on it.
"""

from __future__ import annotations

import ast
import asyncio
import functools
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from ltspice_mcp.state import SessionState

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

_SPAWNERS = frozenset({"create_task", "ensure_future"})

_SOURCE_SPAWNS: dict[str, tuple[int, str]] = {
    "ltspice_mcp/lib/background.py:BackgroundTasks.spawn": (
        1,
        "the owner primitive itself",
    ),
    "ltspice_mcp/lib/experiment_runner.py:ExperimentRunner._run_job": (
        3,
        "case tasks are gathered; the deadline and external-cancel watchers are "
        "cancelled and awaited before the coordinator returns",
    ),
    "ltspice_mcp/lib/experiment_runner.py:ExperimentRunner._record_launch": (
        1,
        "the stop wait is awaited, then cancelled and awaited, in the same function",
    ),
    "ltspice_mcp/lib/experiment_runner.py:ExperimentRunner._await_case": (
        1,
        "the cancel wait is awaited, then cancelled, in the same function",
    ),
    "ltspice_mcp/lib/experiment_runner.py:ExperimentRunner._read_steps": (
        2,
        "the steps read and the cancel wait are awaited, then cancelled and awaited, "
        "in the same function",
    ),
    "ltspice_mcp/lib/experiment_runner.py:ExperimentRunner._run_analysis": (
        2,
        "the analysis and the cancel wait are awaited in the same function",
    ),
    "ltspice_mcp/lib/job_registry.py:_issue_cancels": (
        1,
        "awaited under the shutdown bound; stragglers are cancelled",
    ),
    "ltspice_mcp/lib/progress.py:watch": (
        1,
        "the watched wait is awaited in the same function, and cancelled and awaited there "
        "when the call ends first",
    ),
    "ltspice_mcp/lib/services.py:bounded_parse": (
        1,
        "awaited under its deadline; a worker thread past it cannot be stopped",
    ),
    "ltspice_mcp/tools/run_code.py:CodeWorker._memory_watch": (
        1,
        "the memory watch is cancelled and awaited in the same function",
    ),
    "ltspice_mcp/tools/run_code.py:CodeWorker._read_message": (
        1,
        "the line read is awaited in the same function",
    ),
    "ltspice_mcp/tools/run_code.py:CodeWorker.run": (
        1,
        "kept as the worker's drain, which its next call and close await or cancel",
    ),
    "ltspice_mcp/tools/verify.py:evaluate_verify_circuit": (
        1,
        "the render is awaited before the reply is built",
    ),
}


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


class _Calls(ast.NodeVisitor):
    """Every call in a module, with the qualified name of the scope it is in."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.calls: list[tuple[str, ast.Call]] = []

    def _scoped(self, node: ast.AST, name: str) -> None:
        self.scope.append(name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scoped(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append((".".join(self.scope), node))
        self.generic_visit(node)


def _calls(path: Path) -> list[tuple[str, ast.Call]]:
    visitor = _Calls()
    visitor.visit(ast.parse(path.read_text(encoding="utf-8")))
    return visitor.calls


def _source_spawns() -> Counter[str]:
    found: Counter[str] = Counter()
    for path in sorted((SRC / "ltspice_mcp").rglob("*.py")):
        module = path.relative_to(SRC).as_posix()
        for scope, call in _calls(path):
            if _call_name(call) in _SPAWNERS:
                found[f"{module}:{scope}"] += 1
    return found


def test_every_task_the_server_starts_has_an_owner():
    """A new direct spawn fails here until its owner is written down above.

    Prefer ``BackgroundTasks.spawn`` on the owner (the runner, the registry,
    the session): then ``settled`` waits for it and nothing needs listing.
    """
    found = _source_spawns()
    expected = {site: count for site, (count, _owner) in _SOURCE_SPAWNS.items()}
    unlisted = {site: n for site, n in found.items() if expected.get(site) != n}
    stale = {site: n for site, n in expected.items() if site not in found}
    assert not unlisted, (
        "tasks started without a listed owner (site: count found); spawn them "
        f"through the owner's BackgroundTasks, or list the owner here: {unlisted}"
    )
    assert not stale, f"listed spawn sites that no longer exist: {stale}"


# ---------------------------------------------------------------------------
# Test side
# ---------------------------------------------------------------------------

TESTS = ROOT / "tests"
_PRAGMA = "# timing:"
_LIVENESS_S = 30.0
"""``tests/conftest.py``'s ``LIVENESS_S``, restated so this file reads no
fixtures; a test below keeps the two equal."""

_SLEEPS = frozenset({"sleep"})
_WAITS = frozenset(
    {
        "wait",
        "wait_for",
        "join",
        "result",
        "communicate",
        "await_until",
        "wait_until",
        "_jobs_wait",
    }
)
_POLLS = frozenset({"await_until", "wait_until"})
_OFFLOADS = frozenset({"to_thread"})
"""Calls that run a function handed to them, so ``to_thread(event.wait, 5)``
caps a wait as surely as ``event.wait(5)`` does."""
_BOUND_NAME_PARTS = ("TIMEOUT", "DEADLINE", "GRACE")
_CLOCKS = frozenset({"monotonic", "perf_counter", "time"})
_SETTERS = frozenset({"setattr", "patch"})
"""Calls that replace a named attribute with a value: ``monkeypatch.setattr``,
the ``setattr`` builtin, and ``unittest.mock.patch`` (``patch.object`` too)."""
_SCHEDULERS = frozenset({"Timer", "call_later"})
"""Calls that run a callback after a delay, so ``Timer(0.5, cancel.set)``
claims whatever the callback acts on is ready within half a second."""
_FILE_PROBES = frozenset({"exists", "is_file", "is_dir"})


def _test_files() -> list[Path]:
    skip = {"test_test_hygiene.py", "schedule_jitter.py"}
    return sorted(path for path in TESTS.glob("*.py") if path.name not in skip)


def _comments(source: str) -> dict[int, str]:
    import io
    import tokenize

    found: dict[int, str] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            found[token.start[0]] = token.string
    return found


_COMPOUND = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
)


def _excused(node: ast.AST, statement: ast.stmt | None, comments: dict[int, str]) -> bool:
    """A ``# timing: <reason>`` comment on the lines of the node or of the
    simple statement holding it, or in the comment block directly above."""
    spans = [node]
    if statement is not None and not isinstance(statement, _COMPOUND):
        spans.append(statement)
    first = min(getattr(span, "lineno", 0) for span in spans)
    last = max(getattr(span, "end_lineno", None) or getattr(span, "lineno", 0) for span in spans)
    lines = list(range(first, last + 1))
    above = first - 1
    while above in comments:
        lines.append(above)
        above -= 1
    for line in lines:
        comment = comments.get(line, "")
        if comment.startswith(_PRAGMA) and comment[len(_PRAGMA) :].strip():
            return True
    return False


def _number(node: ast.AST | None) -> float | None:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _bound_name(name: str) -> bool:
    """Whether a name, in either case, says it holds a time bound: it ends in
    ``_S`` (seconds), or it is a timeout, deadline or grace."""
    upper = name.upper()
    return upper.endswith("_S") or any(part in upper for part in _BOUND_NAME_PARTS)


def _offset(node: ast.AST) -> tuple[ast.expr, float] | None:
    """``(X, N)`` for ``X + N`` with ``N`` a number: a deadline when ``X`` is a
    clock, read now (``time.monotonic()``) or earlier (``started``)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        offset = _number(node.right)
        if offset is not None:
            return node.left, offset
    return None


def _is_clock(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and _call_name(node) in _CLOCKS and not node.args


def _is_setter(node: ast.Call, name: str | None) -> bool:
    if name == "object":  # ``patch.object``
        return isinstance(node.func, ast.Attribute) and _callable_name(node.func.value) == "patch"
    return name in _SETTERS


def _set_bound(node: ast.Call, name: str | None) -> tuple[str, float] | None:
    """The name and value of a time bound a setter replaces.

    ``("HANDSHAKE_TIMEOUT_S", 0.3)`` from ``setattr(module, "HANDSHAKE_TIMEOUT_S",
    0.3)``, or from ``setattr("package.module.HANDSHAKE_TIMEOUT_S", 0.3)``: a
    ``_bound_name`` given a number the call passes positionally, last.
    """
    if not _is_setter(node, name) or len(node.args) < 2:
        return None
    named, value = node.args[-2], _number(node.args[-1])
    if not (isinstance(named, ast.Constant) and isinstance(named.value, str)) or value is None:
        return None
    attribute = named.value.rsplit(".", 1)[-1]
    return (attribute, value) if _bound_name(attribute) else None


def _callable_name(node: ast.AST) -> str | None:
    """The name of a function passed by reference: ``wait`` in ``event.wait``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _short(value: float | None) -> bool:
    return value is not None and 0 < value < _LIVENESS_S


def _only_probes_files(predicate: ast.AST) -> bool:
    """Whether a poll's predicate asks only whether a path exists.

    Such a wait ends when a file appears or goes, which is rarely the thing the
    test then reads: a file another process writes can exist before its
    content lands, and a file removed by background work goes before that
    work has finished. Return the parsed content, or await the work's owner.
    """
    if isinstance(predicate, ast.Attribute):
        return predicate.attr in _FILE_PROBES
    calls = [inner for inner in ast.walk(predicate) if isinstance(inner, ast.Call)]
    # A call that names the path, as ``parser_file_in(d, "x").exists()``, is
    # part of what is probed, not a second question the poll asks.
    paths = {
        id(part)
        for call in calls
        if _call_name(call) in _FILE_PROBES and isinstance(call.func, ast.Attribute)
        for part in ast.walk(call.func.value)
    }
    probes = {_call_name(call) for call in calls if id(call) not in paths}
    return bool(probes & _FILE_PROBES) and not probes - _FILE_PROBES - {"bool", "all", "any"}


class _TestScan(ast.NodeVisitor):
    def __init__(self, path: Path, comments: dict[int, str]) -> None:
        self.path = path
        self.comments = comments
        self.scope: list[str] = []
        self.statements: list[ast.stmt] = []
        self.found: dict[str, list[str]] = {"sleep": [], "file-poll": [], "short-wait": []}

    def visit(self, node: ast.AST) -> None:
        if not isinstance(node, ast.stmt):
            super().visit(node)
            return
        self.statements.append(node)
        try:
            super().visit(node)
        finally:
            self.statements.pop()

    def _flag(self, rule: str, node: ast.AST, what: str) -> None:
        statement = self.statements[-1] if self.statements else None
        if not _excused(node, statement, self.comments):
            where = f"{self.path.name}:{getattr(node, 'lineno', '?')}"
            self.found[rule].append(f"{where} {'.'.join(self.scope)}: {what}")

    def _scoped(self, node: ast.AST, name: str) -> None:
        self.scope.append(name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_defaults(node)
        self._scoped(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_defaults(node)
        self._scoped(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    def _check_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        params = [*node.args.args, *node.args.kwonlyargs]
        defaults = [None] * (len(node.args.args) - len(node.args.defaults))
        defaults += [*node.args.defaults, *node.args.kw_defaults]
        for param, default in zip(params, defaults, strict=True):
            if _bound_name(param.arg) and _short(value := _number(default)):
                self._flag("short-wait", default or node, f"default {param.arg}={value:g}")

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._check_constant(target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_constant(node.target, node.value)
        self.generic_visit(node)

    def _check_constant(self, target: ast.expr, value: ast.expr | None) -> None:
        # A module constant is passed by name, which no check at a call reads,
        # so its bound is read where it is set. How often a poll looks is not
        # how long it waits.
        if (
            not self.scope
            and isinstance(target, ast.Name)
            and _bound_name(target.id)
            and "INTERVAL" not in target.id.upper()
            and _short(number := _number(value))
        ):
            self._flag("short-wait", value or target, f"{target.id} = {number:g}")

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # A clock read now plus N is a deadline wherever it goes: a keyword, a
        # variable, a child's command line.
        offset = _offset(node)
        if offset is not None and _is_clock(offset[0]) and _short(offset[1]):
            self._flag("short-wait", node, f"{ast.unparse(offset[0])}+{offset[1]:g}")
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values, strict=True):
            if (
                isinstance(key, ast.Constant)
                and isinstance(key.value, str)
                and _bound_name(key.value)
                and _short(number := _number(value))
            ):
                self._flag("short-wait", value, f'"{key.value}": {number:g}')
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        if name in _SLEEPS and node.args:
            value = _number(node.args[0])
            if value != 0.0 and self.scope[-1:] not in (["wait_until"], ["await_until"]):
                self._flag("sleep", node, f"{name}({ast.unparse(node.args[0])})")
        if name in _POLLS and node.args and _only_probes_files(node.args[0]):
            self._flag("file-poll", node, ast.unparse(node.args[0])[:80])
        if name in _WAITS:
            for arg in node.args:
                if _short(_number(arg)):
                    self._flag("short-wait", node, f"{name}(..., {_number(arg):g})")
        if name in _OFFLOADS and node.args and _callable_name(node.args[0]) in _WAITS:
            for arg in node.args[1:]:
                if _short(_number(arg)):
                    waited = _callable_name(node.args[0])
                    self._flag("short-wait", node, f"{name}({waited}, {_number(arg):g})")
        for keyword in node.keywords:
            if keyword.arg is None or not _bound_name(keyword.arg):
                continue
            if name in _POLLS and keyword.arg == "interval_s":
                continue  # how often the poll looks, not how long it waits
            if _short(value := _number(keyword.value)):
                self._flag("short-wait", node, f"{keyword.arg}={value:g}")
            # A deadline counted from a clock read earlier: ``started + N``.
            saved = _offset(keyword.value)
            if (
                saved is not None
                and isinstance(saved[0], (ast.Name, ast.Attribute))
                and _short(saved[1])
            ):
                clock = ast.unparse(saved[0])
                self._flag("short-wait", node, f"{keyword.arg}={clock}+{saved[1]:g}")
        replaced = _set_bound(node, name)
        if replaced is not None and _short(replaced[1]):
            self._flag("short-wait", node, f"set {replaced[0]}={replaced[1]:g}")
        if name in _SCHEDULERS and node.args and _short(delay := _number(node.args[0])):
            self._flag("short-wait", node, f"{name}({delay:g}, ...)")
        self.generic_visit(node)


@functools.cache
def _scan_tests() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {"sleep": [], "file-poll": [], "short-wait": []}
    for path in _test_files():
        source = path.read_text(encoding="utf-8")
        scan = _TestScan(path, _comments(source))
        scan.visit(ast.parse(source))
        for rule, rows in scan.found.items():
            found[rule].extend(rows)
    return found


def _scan_source(source: str) -> dict[str, list[str]]:
    scan = _TestScan(TESTS / "sample.py", _comments(source))
    scan.visit(ast.parse(source))
    return scan.found


def test_the_liveness_cap_restated_here_is_conftests():
    from tests.conftest import LIVENESS_S

    assert _LIVENESS_S == LIVENESS_S


def test_no_test_sleeps_in_place_of_waiting():
    """A fixed sleep is a guess at how long something takes. Wait on the
    event or state the test then reads; a sleep that simulates work, or a
    window showing something does not happen, says so with a reason."""
    found = _scan_tests()["sleep"]
    assert not found, "sleeps without a '# timing: <reason>':\n" + "\n".join(found)


def test_no_test_polls_for_a_file_to_exist_or_go():
    """A file exists before its writer's content lands, and a file background
    work removes is gone before that work has finished. Poll for the parsed
    content (``written``), or await the work's owner (``settled``)."""
    found = _scan_tests()["file-poll"]
    assert not found, "polls on a path's existence:\n" + "\n".join(found)


def test_every_wait_is_capped_at_the_liveness_bound():
    """A wait that gives up before ``LIVENESS_S`` claims the runner is fast.

    So does any short bound a test hands the code under test, read here as:
    an argument, default or payload key whose name ends in ``_s`` or names a
    timeout, deadline or grace (``kill_grace_s=0.2``, ``"run_timeout_s": 2``);
    a module constant so named (``TOOL_TIMEOUT = 20.0``), read where it is set
    because it is passed by name; an attribute set to one
    (``setattr(module, "..._TIMEOUT_S", 1.0)``); a
    deadline read off a clock (``time.monotonic() + 5``, wherever it goes) or
    counted from one read earlier (``deadline=started + 5``); and a
    ``Timer`` or ``call_later`` that acts after a short delay. A poll's own
    ``interval_s`` sets how often it looks, not how long it waits, and is not
    read. Waits that test a timeout, a polling interval set on the code under
    test, and a bound passed as data say so."""
    found = _scan_tests()["short-wait"]
    assert not found, (
        "waits capped below LIVENESS_S without a '# timing: <reason>':\n" + "\n".join(found)
    )


def test_no_test_names_a_process_by_its_pid_alone():
    """Windows hands a freed pid to the next process quickly, and parallel test
    workers start processes all the time, so ``psutil.pid_exists`` on a reaped
    worker's pid can find a stranger. Ask ``process_running``
    (``tests/conftest.py``), which also matches a process by its start time."""
    found = [
        f"{path.relative_to(ROOT)}:{call.lineno}"
        for path in _test_files()
        if path.name != "conftest.py"
        for _scope, call in _calls(path)
        if _call_name(call) == "pid_exists"
    ]
    assert not found, "pid checks that ignore reuse:\n" + "\n".join(found)


def test_a_process_is_told_from_a_later_one_on_its_pid():
    """``process_running`` matches by start time: the same pid started at
    another moment is another process, and a process this test started is
    checked against the start recorded when it was spawned."""
    import subprocess
    import sys

    import psutil

    from tests.conftest import LIVENESS_S, identify, process_running

    me = psutil.Process()
    assert process_running(identify(me.pid))
    assert process_running(me.pid, me.create_time())
    assert not process_running(me.pid, me.create_time() - 1)

    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    )
    try:
        assert process_running(child.pid)
    finally:
        child.communicate(timeout=LIVENESS_S)
    assert not process_running(child.pid)


def test_a_process_that_has_exited_is_not_running():
    """An exit is an exit, whatever psutil can still find.

    psutil reads a Windows process as running when its exit code is 259 or its
    pid is still listed, and a process object outlives its process while this
    test's Popen holds a handle to it. A parser worker the job had confirmed
    gone read as running that way on Windows CI. Exiting with 259 makes it
    certain rather than a matter of timing.
    """
    import subprocess
    import sys

    from tests.conftest import LIVENESS_S, process_running

    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(259)"])
    child.wait(timeout=LIVENESS_S)
    assert not process_running(child.pid)


def test_the_rules_catch_what_they_name():
    """Each rule flags its pattern and a reason excuses it, on the line, on
    the statement, or in the comment block above it."""
    flagged = _scan_source(
        "TOOL_TIMEOUT = 20.0\n"
        "_CANCEL_TIMEOUT_S: float = 15.0\n"
        "async def test_x(path, runner, job, run_timeout_s=0.01):\n"
        "    await asyncio.sleep(0.5)\n"
        "    await await_until(lambda: not path.exists())\n"
        "    wait_until(path.is_file)\n"
        "    wait_until(lambda: parser_file_in(directory, 'started.json').exists())\n"
        "    await runner.wait(job, 1)\n"
        "    payload = {'execution': {'wait_s': 5, 'run_timeout_s': 2}}\n"
        "    proc.wait(timeout=10)\n"
        "    await asyncio.to_thread(entered.wait, 5)\n"
        "    request(kill_grace_s=0.01)\n"
        "    subprocess.Popen([exe, str(time.monotonic() + 5)])\n"
        "    monkeypatch.setattr(services, 'RAW_PARSE_TIMEOUT_S', 1.0)\n"
        "    monkeypatch.setattr('ltspice_mcp.lib.wsl.CMD_GRACE', 0.3)\n"
        "    patch.object(registry, 'shutdown_deadline', 2)\n"
        "    threading.Timer(0.5, cancel.set).start()\n"
        "    loop.call_later(0.15, finish)\n"
        "    run(deadline=started + 5)\n"
    )
    assert len(flagged["sleep"]) == 1
    assert len(flagged["file-poll"]) == 3
    assert [row.split(": ", 1)[1] for row in flagged["short-wait"]] == [
        "TOOL_TIMEOUT = 20",
        "_CANCEL_TIMEOUT_S = 15",
        "default run_timeout_s=0.01",
        "wait(..., 1)",
        '"wait_s": 5',
        '"run_timeout_s": 2',
        "timeout=10",
        "to_thread(wait, 5)",
        "kill_grace_s=0.01",
        "time.monotonic()+5",
        "set RAW_PARSE_TIMEOUT_S=1",
        "set CMD_GRACE=0.3",
        "set shutdown_deadline=2",
        "Timer(0.5, ...)",
        "call_later(0.15, ...)",
        "deadline=started+5",
    ]

    excused = _scan_source(
        "_POLL_INTERVAL_S = 0.01\n"
        "HANDOFF_TIMEOUT_S = 120.0\n"
        "_RUN_CODE_S = 2 * LIVENESS_S\n"
        "# timing: asserts the call gives up while the peer holds the lock\n"
        "LOCK_TIMEOUT_S = 0.2\n"
        "async def test_x(runner, job):\n"
        "    timeout = 5\n"
        "    await asyncio.sleep(0)\n"
        "    await asyncio.sleep(0.5)  # timing: fake work\n"
        "    # timing: asserts the wait times out\n"
        "    assert not await runner.wait(\n"
        "        job, 0.01\n"
        "    )\n"
        "    await runner.wait(job, LIVENESS_S)\n"
        "    proc.wait(timeout=60)\n"
        "    await asyncio.to_thread(entered.wait, LIVENESS_S)\n"
        "    monkeypatch.setattr(services, 'RAW_PARSE_TIMEOUT_S', 0)\n"
        "    monkeypatch.setattr(services, 'RAW_PARSE_TIMEOUT_S', LIVENESS_S)\n"
        "    monkeypatch.setattr(tools, '_PAGE_SIZE', 1)\n"
        "    # timing: asserts the lock wait gives up while a peer holds it\n"
        "    monkeypatch.setattr(lock, 'DEFAULT_TIMEOUT', 0.2)\n"
        "    threading.Timer(LIVENESS_S, proc.kill).start()\n"
        "    loop.call_later(0.15, finish)  # timing: fake work\n"
        "    run(deadline=started + LIVENESS_S)\n"
        "    request(kill_grace_s=LIVENESS_S, max_parallel=1)\n"
        "    payload = {'run_timeout_s': LIVENESS_S, 'max_points': 5}\n"
        "    subprocess.Popen([exe, str(time.monotonic() + LIVENESS_S)])\n"
        "    elapsed = time.monotonic() - started\n"
        "    await await_until(ready, interval_s=0.05)\n"
    )
    assert excused == {"sleep": [], "file-poll": [], "short-wait": []}

    bare = _scan_source("async def test_x():\n    await asyncio.sleep(1)  # timing:\n")
    assert len(bare["sleep"]) == 1, "a reason has to say something"


#: The tests that hand the server or the Python API a stand-in payload on
#: purpose, which the MCP and API exits of ``tests/reply_check.py`` do not
#: check. The list only shrinks: a stand-in made real leaves it.
_REPLY_STAND_INS = frozenset(
    {
        "test_api_result_absent_fields.py::test_no_catalogued_result_leaves_run_as_a_plain_dict",
        "test_python_api_methods.py::test_analyze_evaluates_once_without_flipping_request_fields",
        "test_python_api_methods.py::test_raw_page_returns_each_handler_payload_verbatim",
        "test_python_api_methods.py::test_verify_and_edit_return_uncapped_neutral_data",
        "test_refusal_at_both_entries.py::"
        "test_a_collection_that_fails_after_submission_is_coded_by_its_cause",
    }
)


def _reply_stand_ins() -> Iterator[str]:
    """Each test function marked ``reply_stand_in``, as ``<file>::<name>``."""
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                "reply_stand_in" in ast.unparse(decorator) for decorator in node.decorator_list
            ):
                yield f"{path.name}::{node.name}"


def test_only_the_listed_tests_hand_in_a_stand_in_reply():
    assert set(_reply_stand_ins()) == _REPLY_STAND_INS


# ---------------------------------------------------------------------------
# A job's stored record
# ---------------------------------------------------------------------------

#: What gives the path of a job's record: the store, the job, or a helper.
_RECORD_PATHS = frozenset(
    {"job_record", "store_path", "experiments_dir", "save_job", "persist_experiment_record"}
)
#: The records' folder by name, and the folders in it that hold other files.
_RECORDS_FOLDER = "experiments"
_BESIDE_RECORDS = frozenset({"recovery", "by-request", "by-circuit"})
#: Calls that read a file: a method of its path, and a function given its path.
_PATH_READS = frozenset({"read_text", "read_bytes", "open"})
_READS_GIVEN = frozenset({"open", "written"})
#: Calls whose result holds the paths they are given.
_PATH_HOLDERS = frozenset({"Path", "sorted"})
_HOLDER_NODES = (
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.IfExp,
    ast.BoolOp,
    ast.Subscript,
    ast.Starred,
    ast.Await,
    ast.NamedExpr,
)

_RECORD_READS: dict[str, tuple[int, str]] = {
    "conftest.py:stored_record_bytes": (1, "the helper itself"),
    "test_experiment_job.py:TestExperimentTypesAndStore."
    "test_a_record_from_an_unread_store_version_is_refused": (
        1,
        "the test wrote the record; no session exists",
    ),
    "test_job_ownership.py:_write_running_record": (
        1,
        "the helper wrote the record, before any session reads it",
    ),
    "test_job_ownership.py:test_a_record_this_process_writes_names_it_by_pid_and_start_marker": (
        1,
        "the test wrote the record; no session exists",
    ),
    "test_job_status_vocabulary.py:"
    "test_a_record_with_a_status_outside_the_vocabulary_is_refused": (
        1,
        "the test wrote the record, before the session reads it",
    ),
    "test_jobs_reply_names.py:test_a_runs_answer_holds_its_rows_under_runs": (
        1,
        "the test wrote the record in the same expression; no session exists",
    ),
    "test_recovery_launch.py:"
    "test_spawn_observes_durable_intent_launched_journal_and_controlled_env.inspect": (
        1,
        "read inside the launch, which the coordinator awaits after it awaited the write",
    ),
    "test_recovery_records.py:test_retention_refuses_before_discovery_index_deletion": (
        2,
        "the test wrote the record; no session exists",
    ),
    "test_run_end.py:test_an_unproven_rescue_of_an_earlier_release_is_withdrawn_once": (
        2,
        "the test wrote the record; no session exists",
    ),
    "test_run_end.py:test_a_rescue_this_release_made_is_never_withdrawn": (
        2,
        "the test wrote the record; no session exists",
    ),
    "test_stop_reasons.py:test_a_crash_leaves_a_case_a_default_resume_retries": (
        1,
        "the test wrote the record; no session exists",
    ),
    "test_stored_missing_circuit_code.py:recorded": (
        1,
        "the fixture copied the record in, before the session reads it",
    ),
    "test_stores_of_earlier_releases.py:_stored_keys": (
        1,
        "reads every record of a store the test copied in; each caller that reads after "
        "a session awaits its settled(), or the exit of the process that ran it",
    ),
    "test_stores_of_earlier_releases.py:test_a_resumed_job_keeps_the_xvii_spelling_of_its_decks": (
        1,
        "the test copied the record in, before the session reads it",
    ),
    "test_unreadable_job_record.py:"
    "test_a_record_cut_short_is_unreadable_and_not_worth_asking_again": (
        1,
        "the test wrote the record, before the session reads it",
    ),
}


class _RecordReads(ast.NodeVisitor):
    """The calls of one module that read a job's record file.

    A path is followed from what gives it (``_RECORD_PATHS``) through the names
    it is assigned to, the loops over it, the functions of the module that
    return it or are given it, and the fields of the module's classes that are
    built with it. A path spelled another way (a pattern over the whole store, a
    helper of another module) is not followed.
    """

    def __init__(self, tree: ast.Module) -> None:
        self.scope: list[str] = []
        self.functions: dict[str, tuple[str, list[str]]] = {}
        self.fields: dict[str, list[str]] = {}
        self.giving = set(_RECORD_PATHS)
        self.names: set[tuple[str, str]] = set()
        self.reads: set[tuple[str, int, int]] = set()
        before = None
        while before != (before := (len(self.functions), len(self.giving), len(self.names))):
            self.visit(tree)

    def _is_path(self, node: ast.AST | None) -> bool:
        if isinstance(node, ast.Name):
            within = (".".join(self.scope[:depth]) for depth in range(len(self.scope) + 1))
            return any((scope, node.id) in self.names for scope in within)
        if isinstance(node, ast.Attribute):
            return node.attr in self.giving
        if isinstance(node, ast.BinOp):
            part = node.right.value if isinstance(node.right, ast.Constant) else None
            return part == _RECORDS_FOLDER or (
                part not in _BESIDE_RECORDS and self._is_path(node.left)
            )
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in _PATH_READS:
                return False
            return (
                name in self.giving
                or (isinstance(node.func, ast.Attribute) and self._is_path(node.func.value))
                or (name in _PATH_HOLDERS and any(map(self._is_path, node.args)))
            )
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            return self._is_path(node.elt)
        if isinstance(node, _HOLDER_NODES):
            return any(map(self._is_path, ast.iter_child_nodes(node)))
        return False

    def _named(self, target: ast.AST) -> None:
        scope = ".".join(self.scope)
        if isinstance(target, (ast.Name, ast.Tuple, ast.List)):
            self.names |= {(scope, n.id) for n in ast.walk(target) if isinstance(n, ast.Name)}

    def visit(self, node: ast.AST) -> None:
        super().visit(node)
        if isinstance(node, ast.Assign) and self._is_path(node.value):
            for target in node.targets:
                self._named(target)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and self._is_path(node.value):
            self._named(node.target)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if self._is_path(node.iter):
                self._named(node.target)
        elif isinstance(node, (ast.Return, ast.Yield)) and self._is_path(node.value):
            self.giving.add(self.scope[-1])

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        given = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
        self.functions[node.name] = (".".join(self.scope), given)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.fields[node.name] = [
            item.target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        ]
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        name = _call_name(node)
        given = [*node.args, *(keyword.value for keyword in node.keywords)]
        reads = name in _READS_GIVEN and any(map(self._is_path, given))
        for method in (node.func, *given):  # ``path.read_text()``, ``to_thread(path.read_text)``
            if isinstance(method, ast.Attribute) and method.attr in _PATH_READS:
                reads = reads or self._is_path(method.value)
        if reads:
            self.reads.add((".".join(self.scope), node.lineno, node.col_offset))
        scope, parameters = self.functions.get(name or "", ("", self.fields.get(name or "", [])))
        bound = [
            *zip(parameters, node.args, strict=False),
            *((keyword.arg, keyword.value) for keyword in node.keywords),
        ]
        for parameter, value in bound:
            if parameter in parameters and self._is_path(value):
                if scope:
                    self.names.add((scope, parameter))
                else:
                    self.giving.add(parameter)


def test_only_the_helper_and_the_listed_tests_read_a_job_record_file():
    """A tool call returns while writes of its job's record are queued, and on
    Windows a read that meets one is refused. ``stored_record``
    (``tests/conftest.py``) awaits the work on the job and then reads the file.

    A read listed above needs no wait, for the reason beside it. The list only
    shrinks."""
    found: Counter[str] = Counter()
    for path in _test_files():
        source = path.read_text(encoding="utf-8")
        if any(name in source for name in (*_RECORD_PATHS, _RECORDS_FOLDER)):
            reads = _RecordReads(ast.parse(source)).reads
            found.update(f"{path.name}:{scope}" for scope, _line, _column in reads)
    expected = {site: count for site, (count, _reason) in _RECORD_READS.items()}
    unlisted = {site: n for site, n in found.items() if n > expected.get(site, 0)}
    stale = {site: n for site, n in expected.items() if found[site] < n}
    assert not unlisted, (
        f"direct reads of a job's record file; await stored_record(state, job_id): {unlisted}"
    )
    assert not stale, f"listed reads of a record that are gone: {stale}"


def test_a_read_of_a_job_record_is_found_through_names_functions_loops_and_fields():
    """Each way a path reaches a read is followed; a read of another file, and
    a record path that is only written, removed or compared, is not flagged."""
    source = """
class Held:
    where: Path
def place(state, job_id):
    return Store(state.working_dir).job_record(job_id)
def parse(it):
    return json.loads(it.read_text())
def direct(state): Store(state.working_dir).job_record("a").read_text()
def renamed(job):
    a = job.store_path
    b = a
    b.read_bytes()
def through_a_function(state): place(state, "a").read_text()
def given_to_a_function(job): parse(job.store_path)
def built_into_a_field(job): Held(job.store_path).where.read_text()
def looped(store): [json.loads(p.read_text()) for p in sorted(store.experiments_dir.glob("*"))]
def by_folder(root): open(root / ".ltspice-mcp" / "experiments" / "a.json")
async def on_a_thread(job): await asyncio.to_thread(job.store_path.read_text)
def annotated(job):
    path: Path = job.store_path
    path.read_text()
def named_in_an_expression(job): (path := job.store_path) and path.read_text()
def given_by_name(job): open(file=job.store_path)
def parse_named(it): it.read_text()
def given_to_a_function_by_name(job): parse_named(it=job.store_path)
def listed(jobs):
    for path in [job.store_path for job in jobs]: path.read_text()
def polled(job): written(job.store_path, json.loads)
def made_a_path(job): Path(job.store_path).read_text()
def just_saved(job): save_job(job).read_text()
def staged(work_dir): persist_experiment_record(work_dir).read_text()
def in_a_closure(job):
    path = job.store_path
    def later(): path.open()
def other_files(store, job, deck):
    deck.read_text()
    (store.experiments_dir / "recovery" / "a.json").read_text()
    job.store_path.write_text("{}")
    job.store_path.unlink()
    assert job.store_path == deck
"""
    found = {scope for scope, _line, _column in _RecordReads(ast.parse(source)).reads}
    assert found == {
        "annotated",
        "built_into_a_field",
        "by_folder",
        "direct",
        "given_by_name",
        "in_a_closure.later",
        "just_saved",
        "listed",
        "looped",
        "made_a_path",
        "named_in_an_expression",
        "on_a_thread",
        "parse",
        "parse_named",
        "polled",
        "renamed",
        "staged",
        "through_a_function",
    }


@pytest.mark.asyncio
async def test_a_stored_record_is_read_once_the_work_that_writes_it_is_done(
    state_no_sim: SessionState,
):
    """Given the session, the helper awaits work that has yet to queue its
    write; given the registry, the writes queued so far, while other work of
    the session is still held. Fails if either wait is dropped, or if the
    helper awaits the wrong one."""
    from ltspice_mcp.lib.store import Store
    from tests.conftest import make_experiment_job, stored_record

    job = make_experiment_job(state_no_sim, job_id="exp_written_late", count=1)
    job.store_path = Store(state_no_sim.working_dir).job_record(job.job_id)

    async def write_late() -> None:
        state_no_sim.persist_job(job)

    state_no_sim.background.spawn(write_late())
    assert (await stored_record(state_no_sim, job.job_id))["error"] is None

    release = asyncio.Event()
    state_no_sim.background.spawn(release.wait())
    job.error = "written second"
    state_no_sim.persist_job(job)
    try:
        record = await stored_record(state_no_sim.job_registry, job.job_id)
    finally:
        release.set()
    assert record["error"] == "written second"
