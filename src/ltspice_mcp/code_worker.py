"""The warm Python worker behind the ``run_code`` tool.

The server spawns this module once, lazily, as

    sys.executable -m ltspice_mcp.code_worker <working-dir> <config-path-or-empty>

and keeps it for the session. It owns one ``Api`` on that working directory
(its own process, so its own session lease and its own runner) and runs every
snippet the server sends in one namespace around that same live ``Api``, so a
name one snippet sets is there for the next. The namespace lives as long as
the worker: a reset or a replaced worker clears it, and each reply lists the
names it holds (``user_names``) for the server to say which were lost. Before
each snippet, a module of the user's whose file changed is dropped so it is
read again (``_ModuleWatch``).

Protocol: JSON lines. Requests arrive on the worker's original stdin and
replies leave on its original stdout, but through private duplicates taken at
startup. Descriptor 0 is then pointed at the null device and descriptor 1 at
stderr, so a snippet that writes to fd 1 directly, a native library that
prints, or a subprocess the snippet spawns lands in the server's log rather
than in the reply stream, and no child can inherit the reply pipe and hold it
open past this process's death. Python-level ``print`` is captured per call.

Interrupt: on POSIX the server sends SIGINT to this process alone (the
worker sits in its own session, so a terminal Ctrl-C never reaches it and its
own signal never reaches a simulator). On Windows, which has no signal to
send one process, it writes ``{"op": "interrupt"}`` on the request pipe and
the reader thread calls ``_thread.interrupt_main()``. Either becomes
KeyboardInterrupt in the snippet; an API wait it lands in raises
``ApiInterrupted`` naming its job, which keeps running, and the reply names
that job. A snippet blocked where the interrupt does not reach is killed by
the server after its grace.

Deadline: each request carries the snippet's ``timeout_s``, and the API's
blocking waits end ``WAIT_MARGIN_S`` before it, so a snippet blocked on a long
job ends on its own instead of being interrupted.

Parent death: the reader thread sees EOF on the request pipe when the server
dies. It interrupts the snippet, lets the main thread close the ``Api``
(which stops the jobs its session runs) and exits within a bound whether or
not either finished.
"""

from __future__ import annotations

import _thread
import ast
import contextlib
import importlib
import inspect
import io
import json
import os
import queue
import signal
import site
import sys
import threading
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import IO, Any

from ltspice_mcp.lib.redirect import canonical

#: Output caps, stated in the tool description so a model slices before it prints.
STDOUT_HEAD_CHARS = 12_000
STDOUT_TAIL_CHARS = 4_000
STDERR_TAIL_CHARS = 4_000
RESULT_CHARS = 4_000
TRACEBACK_CHARS = 4_000

#: After the server is gone, how long the worker gives ``Api.close()`` before
#: it exits regardless.
EXIT_GRACE_S = 10.0

#: How long before a snippet's ``timeout_s`` the API's blocking waits end: time
#: for the snippet to unwind and its reply to reach the server, which counts
#: the timeout from just before it sent the request. Half of a shorter timeout
#: instead, so a short snippet still has half its time to wait.
WAIT_MARGIN_S = 1.0


class _Capture(io.TextIOBase):
    """A text sink that keeps the first ``head`` and the last ``tail`` characters.

    What was written in between is counted, not kept: the reply says how many
    characters were elided, and the elision marker sits where they were.
    """

    def __init__(self, head: int, tail: int) -> None:
        self._head_cap = head
        self._tail_cap = tail
        self._head: list[str] = []
        self._head_len = 0
        self._tail = ""
        self.total = 0

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        n = len(s)
        self.total += n
        room = self._head_cap - self._head_len
        if room > 0:
            self._head.append(s[:room])
            self._head_len += min(room, n)
            s = s[room:]
        if s:
            self._tail = (self._tail + s)[-self._tail_cap :] if self._tail_cap else ""
        return n

    @property
    def dropped(self) -> int:
        return self.total - self._head_len - len(self._tail)

    def text(self) -> str:
        head = "".join(self._head)
        if self.dropped:
            return f"{head}\n... {self.dropped} characters elided ...\n{self._tail}"
        return head + self._tail


def _tail(text: str, cap: int) -> str:
    return text if len(text) <= cap else "..." + text[-cap:]


#: The most names a reply lists of those the snippet scope holds.
USER_NAMES_CAP = 50

#: The longest the one-line error of a module not read again may be.
MODULE_ERROR_CHARS = 300

#: The names a snippet starts with besides ``__name__``, in the order the
#: run_code descriptions list them.
SNIPPET_NAMES: tuple[str, ...] = (
    "api",
    "np",
    "load_raw",
    "measurements",
    "reference",
    "window_and_clean",
    "compute_signal_stats",
    "time_weighted_quantiles",
)


def _namespace(api: Any) -> dict[str, Any]:
    """The ``SNIPPET_NAMES`` around the live ``Api``: the snippet scope at
    boot, and the starting names set again before each snippet. The signal
    helpers are in scope so a derived trace's statistics and quantiles are
    time-weighted without an import."""
    import numpy as np

    from ltspice_mcp.api import (
        compute_signal_stats,
        time_weighted_quantiles,
        window_and_clean,
    )

    return {
        "__name__": "__main__",
        "api": api,
        "np": np,
        "load_raw": api.load_raw,
        "measurements": api.measurements,
        "reference": api.reference,
        "window_and_clean": window_and_clean,
        "compute_signal_stats": compute_signal_stats,
        "time_weighted_quantiles": time_weighted_quantiles,
    }


def empty_reply(status: str) -> dict[str, Any]:
    """The reply fields every snippet run produces, at their empty values.

    The one spelling of the shape: ``execute`` fills it in, the serve loop
    sends it as-is for a snippet the interrupt beat, and the server's tool
    builds its own reply on top of it and derives its schema's required keys
    from it.
    """
    return {
        "status": status,
        "result": None,
        "error": None,
        "stdout": "",
        "stderr": "",
        "truncated": False,
        "chars_dropped": 0,
        "elapsed_s": 0.0,
    }


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _user_names(namespace: dict[str, Any]) -> list[str]:
    """Every name of the snippet scope beyond the starting names, in the
    order set; ``__builtins__`` and the like are not a snippet's."""
    return [n for n in namespace if n not in SNIPPET_NAMES and not _is_dunder(n)]


def _names_report(namespace: dict[str, Any]) -> dict[str, Any]:
    """The protocol fields that tell the server which names the scope holds:
    the ``USER_NAMES_CAP`` set last, and how many there are."""
    names = _user_names(namespace)
    return {"user_names": names[-USER_NAMES_CAP:], "user_name_count": len(names)}


def _one_line(exc: BaseException) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= MODULE_ERROR_CHARS else text[:MODULE_ERROR_CHARS] + "..."


def _normalized(path: str) -> str:
    """One spelling of a path (``redirect.canonical``), its case folded as the
    system folds it: case and short names do not matter on Windows."""
    return os.path.normcase(os.fspath(canonical(Path(path))))


def _stamp(path: str) -> tuple[int, int] | None:
    """What a file's change is read by; None once it is gone."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_mtime_ns, status.st_size


def _forget_bytecode(module: ModuleType) -> None:
    """Remove the bytecode ``module`` was cached as (``__cached__``, beside the
    path it was imported through, which a link makes another folder than its
    file's). The cache holds the source's modification time in whole seconds
    and its size, so a file changed within the second it was cached, to the
    same size, would import as its old code."""
    cached = getattr(module, "__cached__", None)
    file = getattr(module, "__file__", None)
    # A module shipped as bytecode alone is cached as its own file: never removed.
    if isinstance(cached, str) and isinstance(file, str) and file.endswith(".py"):
        # Never written, or already gone: nothing to remove.
        with contextlib.suppress(OSError):
            os.remove(cached)


def _resolve(module: ModuleType, qualname: str) -> Any:
    """The object ``module`` holds at ``qualname``; None when it holds none."""
    target: Any = module
    for part in qualname.split("."):
        try:
            target = getattr(target, part, None)
        except Exception:
            # A module's own __getattr__ may raise anything.
            return None
        if target is None:
            return None
    return target


class _ModuleWatch:
    """The user's modules, and whether their files changed since first seen.

    A user module is one whose file lies outside the interpreter
    (``sys.prefix``, ``sys.base_prefix``, ``sys.exec_prefix``), its
    site-packages folders and this package: the code a session writes, as
    against the code it runs on, which is never dropped.
    """

    def __init__(self) -> None:
        import ltspice_mcp

        roots = [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix]
        roots += getattr(site, "getsitepackages", list)()
        roots.append(site.getusersitepackages())
        roots.append(os.path.dirname(ltspice_mcp.__file__ or ""))
        self._roots = sorted({_normalized(r) for r in roots if r})
        #: Each user module seen: the module, its file, and its file's stamp then.
        self._seen: dict[str, tuple[ModuleType, str, tuple[int, int] | None]] = {}
        #: Modules judged not the user's, so each is judged once.
        self._skipped: dict[str, ModuleType] = {}

    def user_file(self, path: str) -> str | None:
        """``path`` normalized, when it is a user module's file; else None."""
        normal = _normalized(path)
        for root in self._roots:
            try:
                if os.path.commonpath([root, normal]) == root:
                    return None
            except ValueError:
                # Another drive on Windows, or a relative path against an absolute one.
                continue
        return normal

    def note(self) -> None:
        """Record the stamp of each user module not seen before."""
        for name, module in list(sys.modules.items()):
            if not isinstance(module, ModuleType):
                continue
            seen = self._seen.get(name)
            if (seen is not None and seen[0] is module) or self._skipped.get(name) is module:
                continue
            file = getattr(module, "__file__", None)
            path = self.user_file(file) if isinstance(file, str) else None
            if path is None:
                self._skipped[name] = module
                self._seen.pop(name, None)
            else:
                self._seen[name] = (module, path, _stamp(path))

    def refresh(self, namespace: dict[str, Any]) -> dict[str, Any]:
        """Drop each user module whose file changed or went, with its
        submodules, import each again, and point the names bound to it at the
        new code.

        Every dropped module is imported again, parents first, so a package
        that was not dropped holds its new submodule too. A name bound to a
        dropped module is bound to it imported again; one bound to a function
        or class of it, to the new module's object of the same name when it
        has one. A module that cannot be imported again unbinds its names, so
        no snippet runs on code its file no longer holds. Returns the reply
        fields that say so.
        """
        changed = [
            name
            for name, (module, path, stamp) in self._seen.items()
            if sys.modules.get(name) is module and _stamp(path) != stamp
        ]
        if not changed:
            return {}
        dropped = sorted(
            key
            for key in list(sys.modules)
            if any(key == name or key.startswith(name + ".") for name in changed)
        )
        for key in dropped:
            sys.modules.pop(key, None)
            seen = self._seen.pop(key, None)
            if seen is not None and key in changed:
                _forget_bytecode(seen[0])
        importlib.invalidate_caches()

        imported: dict[str, ModuleType | BaseException] = {}
        for name in dropped:
            try:
                imported[name] = importlib.import_module(name)
            except (Exception, SystemExit) as exc:
                imported[name] = exc

        unbound: dict[str, list[str]] = {name: [] for name in dropped}
        for key, value in list(namespace.items()):
            if key in SNIPPET_NAMES or _is_dunder(key):
                continue
            if isinstance(value, ModuleType):
                owner, qualname = value.__name__, None
            elif inspect.isfunction(value) or inspect.isclass(value):
                owner, qualname = getattr(value, "__module__", None), value.__qualname__
            else:
                continue
            if owner not in imported:
                continue
            new = imported[owner]
            if isinstance(new, BaseException):
                del namespace[key]
                unbound[owner].append(key)
            elif qualname is None:
                namespace[key] = new
            elif (replacement := _resolve(new, qualname)) is not None:
                namespace[key] = replacement
        failed = {name for name, new in imported.items() if isinstance(new, BaseException)}
        # Stamp what was just imported again, before a snippet can change it.
        self.note()
        return {
            "modules_reread": [name for name in dropped if name not in failed],
            "modules_not_reread": [
                {"module": name, "error": _one_line(error), "names_unbound": unbound[name]}
                for name, error in imported.items()
                if isinstance(error, BaseException)
            ],
        }


def _exit_after_grace() -> None:
    """Leave within ``EXIT_GRACE_S`` whatever the main thread is doing."""
    threading.Timer(EXIT_GRACE_S, lambda: os._exit(0)).start()


def execute(code: str, namespace: dict[str, Any]) -> dict[str, Any]:
    """Run one snippet; never raise. The last statement's value, if it is an
    expression, comes back as ``result`` (its repr) — a REPL's ergonomics,
    so a snippet need not ``print`` to answer."""
    out = _Capture(STDOUT_HEAD_CHARS, STDOUT_TAIL_CHARS)
    err = _Capture(0, STDERR_TAIL_CHARS)
    reply = empty_reply("ok")
    started = time.monotonic()
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        tree = ast.parse(code, "<run_code>", "exec")
        trailing = None
        if tree.body and isinstance(last := tree.body[-1], ast.Expr):
            tree.body.pop()
            trailing = ast.Expression(last.value)
        exec(compile(tree, "<run_code>", "exec"), namespace)
        if trailing is not None:
            value = eval(compile(trailing, "<run_code>", "eval"), namespace)
            if value is not None:
                text = repr(value)
                reply["result"] = (
                    text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + "..."
                )
    except KeyboardInterrupt as exc:
        reply["status"] = "interrupted"
        job_id = getattr(exc, "job_id", None)
        if job_id is not None:
            # The job outlives the snippet; the reply is where the caller learns its id.
            reply["error"] = {
                "type": type(exc).__name__,
                "message": f"{exc} Job {job_id!r} is still running: "
                f"api.wait({job_id!r}) in a later snippet reads it.",
                "traceback_tail": _tail(traceback.format_exc(), TRACEBACK_CHARS),
            }
    except BaseException as exc:
        reply["status"] = "error"
        reply["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": _tail(traceback.format_exc(), TRACEBACK_CHARS),
        }
    finally:
        sys.stdout, sys.stderr = saved
    reply.update(
        stdout=out.text(),
        stderr=err.text(),
        truncated=(out.dropped + err.dropped) > 0,
        chars_dropped=out.dropped + err.dropped,
        elapsed_s=round(time.monotonic() - started, 3),
    )
    return reply


def _wait_deadline(timeout_s: object) -> float | None:
    """When the API's blocking waits end for a snippet given ``timeout_s``."""
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
        return None
    return time.monotonic() + timeout_s - min(WAIT_MARGIN_S, timeout_s / 2)


def _send(replies: IO[str], reply: dict[str, Any]) -> None:
    """Write one reply line, finishing it even if an interrupt lands mid-write."""
    # UTF-8 as written: escaping every non-ASCII character to six bytes was
    # how a reply of mostly µ and ° overran the server's line reader.
    line = json.dumps(reply, ensure_ascii=False) + "\n"
    for _ in range(3):
        try:
            replies.write(line)
            replies.flush()
            return
        except KeyboardInterrupt:
            continue


def _interrupt_snippet() -> None:
    """Raise KeyboardInterrupt in the main thread: SIGINT to this process on
    POSIX, which also wakes a blocking call; on Windows, which has no signal
    for one process, ``_thread.interrupt_main``, which the main thread sees
    at its next Python instruction."""
    if sys.platform == "win32":
        _thread.interrupt_main()
    else:
        os.kill(os.getpid(), signal.SIGINT)


def _read_requests(
    requests: IO[str],
    inbox: queue.Queue[dict[str, Any] | None],
    busy: threading.Event,
    parent_gone: threading.Event,
) -> None:
    """The reader thread: requests into the inbox, an interrupt to the snippet;
    on EOF, the parent is gone.

    An interrupt, the server's or the one on EOF, is sent only while the main
    thread is inside a snippet (``busy``), and the main thread checks
    ``parent_gone`` after raising ``busy`` — so a snippet that was running is
    interrupted and one that was about to start is not started, whichever
    side the race falls on. A signal sent to an idle main thread would land
    outside the snippet's handler, which is how the first draft of this died
    on its own watchdog.
    """
    try:
        for line in requests:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("op") == "interrupt":
                if busy.is_set():
                    _interrupt_snippet()
                continue
            inbox.put(message)
    except (OSError, ValueError):
        pass
    parent_gone.set()
    inbox.put(None)
    if busy.is_set():
        _interrupt_snippet()
    _exit_after_grace()


def _private_channels() -> tuple[IO[str], IO[str]]:
    """Take the protocol descriptors away from everything a snippet can reach."""
    request_fd = os.dup(0)
    reply_fd = os.dup(1)
    os.set_inheritable(request_fd, False)
    os.set_inheritable(reply_fd, False)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    os.dup2(2, 1)
    requests = os.fdopen(request_fd, "r", encoding="utf-8")
    replies = os.fdopen(reply_fd, "w", encoding="utf-8")
    return requests, replies


def _serve_loop(
    api: Any,
    inbox: queue.Queue[dict[str, Any] | None],
    replies: IO[str],
    busy: threading.Event,
    parent_gone: threading.Event,
) -> None:
    namespace = _namespace(api)
    starting = dict(namespace)
    modules = _ModuleWatch()
    # What the boot imported is judged now, not inside the first snippet's time.
    modules.note()
    pending: dict[str, Any] | None = None
    while True:
        try:
            if pending is not None:
                # An interrupt landed between the snippet's end and the write
                # of its reply: the reply still goes out, as interrupted.
                pending.update(status="interrupted", **_names_report(namespace))
                _send(replies, pending)
                pending = None
            message = inbox.get()
            if message is None or message.get("op") == "close":
                return
            if message.get("op") != "run":
                continue
            reply: dict[str, Any] = {
                "op": "reply",
                "seq": message.get("seq"),
                **empty_reply("interrupted"),
            }
            pending = reply
            busy.set()
            try:
                if parent_gone.is_set():
                    return
                with api._waits_ending_at(_wait_deadline(message.get("timeout_s"))):
                    # A snippet that rebound api or np does not break this one.
                    namespace.update(starting)
                    reply.update(modules.refresh(namespace))
                    reply.update(execute(str(message.get("code", "")), namespace))
                    modules.note()
            finally:
                busy.clear()
            reply.update(_names_report(namespace))
            _send(replies, reply)
            pending = None
        except KeyboardInterrupt:
            # A signal that landed outside the snippet: it had just ended, or
            # the server's interrupt raced the reply. Nothing to stop.
            continue


def serve(working_dir: str, config_path: str | None) -> int:
    requests, replies = _private_channels()
    # Installed explicitly: a server started with SIGINT ignored hands that
    # disposition down, and the interrupt, a signal or interrupt_main, would
    # then be a no-op.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    from ltspice_mcp.lib.observability import configure_stderr_logging

    configure_stderr_logging(os.getenv("LTSPICE_MCP_LOG_LEVEL", "WARNING"))
    try:
        from ltspice_mcp.api import Api

        api = Api(working_dir=working_dir, config_path=config_path)
        # An Api imports the tool modules on its first op, over a second; here
        # that is boot time, so no snippet's timeout_s pays for it.
        import ltspice_mcp.tools  # noqa: F401
    except BaseException as exc:
        _send(replies, {"op": "boot_failed", "error": f"{type(exc).__name__}: {exc}"})
        return 1
    # The server's stderr is this process's log too: read [logging] level
    # off the started session, the way the server and the detached owner do.
    configure_stderr_logging(api._state.config.log_level)  # pyright: ignore[reportPrivateUsage]
    _send(replies, {"op": "ready", "pid": os.getpid()})

    inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
    busy = threading.Event()
    parent_gone = threading.Event()
    threading.Thread(
        target=_read_requests, args=(requests, inbox, busy, parent_gone), daemon=True
    ).start()
    try:
        _serve_loop(api, inbox, replies, busy, parent_gone)
    finally:
        # Whether the server said close or vanished: no interrupt may abort
        # the close now, and the close itself is bounded by the exit timer.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        _exit_after_grace()
        try:
            api.close()
        except BaseException:
            traceback.print_exc()
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(
            "usage: python -m ltspice_mcp.code_worker <working-dir> <config-path|''>",
            file=sys.stderr,
        )
        return 2
    code = serve(argv[0], argv[1] or None)
    # Never linger in interpreter teardown behind the session's loop thread.
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main(sys.argv[1:])
