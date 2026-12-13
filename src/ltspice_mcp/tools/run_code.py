"""``run_code`` — a Python snippet run in a warm worker that holds the Python API.

The server's side of :mod:`ltspice_mcp.code_worker`: one worker process per
session, spawned on the first call, supervised here. Every call runs in the
worker's one namespace around its one live ``Api``, so a name a snippet sets
stays for the next until the worker is reset or replaced; the next reply then
names the names lost with it. ``exec_seq`` is owned here and continues across
worker respawns, so a replay after a reset never reads as a fresh call. One
snippet runs at a time — a second call while one runs is answered ``busy``,
never queued, because in a chat client a second send is usually a correction.

Windows workers belong to a Job Object held by their supervisor. Reset,
timeout, worker exit and supervisor death stop ordinary descendants too;
explicitly detached experiment owners leave that job before supervising work.

Advertised unless ``[tools] run_code = false``: the snippet runs with the
server process's own file and process authority, which ``allowed_paths``
does not confine, so the server warns at startup when it serves this tool
with a sandbox set, and turning it off is the operator's decision.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
from mcp import types
from pydantic import Field, model_validator

from ltspice_mcp.code_worker import (
    RESULT_CHARS,
    SNIPPET_NAMES,
    STDERR_TAIL_CHARS,
    STDOUT_HEAD_CHARS,
    STDOUT_TAIL_CHARS,
    USER_NAMES_CAP,
    empty_reply,
)
from ltspice_mcp.lib.background import BackgroundTasks
from ltspice_mcp.lib.continuation import Unfilled, mcp_call
from ltspice_mcp.lib.proc_kill import reap_process_group
from ltspice_mcp.lib.reply_cuts import CUT, NEVER
from ltspice_mcp.lib.windows_job import WindowsJob, python_launch
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import NotedModel, ToolInput, format_response, registry

#: How long a worker gets to start its session before the call fails.
BOOT_TIMEOUT_S = 60.0
#: After an interrupt, how long the worker gets to answer before it is killed.
INTERRUPT_GRACE_S = 5.0
#: After a close, how long the worker gets to exit before it is killed.
CLOSE_GRACE_S = 5.0
#: How often the supervisor reads the worker's memory while a snippet runs.
MEMORY_POLL_S = 0.1
#: The longest reply line the pipe reader accepts. A reply is bounded by the
#: output caps (about 28k characters, UTF-8 encoded), so this is far above
#: any real line; the default 64 KiB was not.
_PIPE_LINE_LIMIT = 1 << 20


#: What a snippet starts with, as both descriptions below list it.
_IN_SCOPE = (
    "api (the same six ops as methods on this working directory, complete results, "
    "no paging), " + ", ".join(SNIPPET_NAMES[1:])
)


#: The longest a snippet runs; a larger timeout_s is served at it, not refused.
RUN_CODE_TIMEOUT_CAP_S = 600.0

#: The calls a reply names to follow the jobs a snippet started.
_WAIT_CALL = mcp_call("jobs", {"action": "wait", "job_id": Unfilled("job_id")})
_LIST_CALL = mcp_call("jobs", {"action": "list"})


class RunCodeInput(ToolInput, NotedModel):
    code: str = Field(
        default="",
        description=(
            f"Python source. In scope: {_IN_SCOPE}. The repr of a trailing "
            "expression comes back as result."
        ),
    )
    timeout_s: float = Field(
        default=60.0,
        ge=1.0,
        description=(
            f"Wall-clock bound in seconds, held to {RUN_CODE_TIMEOUT_CAP_S:g}; a wait on a "
            "run ends just before it, naming the job, which keeps running. A longer run "
            "belongs to api.run_experiments(wait=False), then api.wait(job_id)."
        ),
    )
    reset: bool = Field(
        default=False,
        description=(
            "Kill the worker first (a wedged snippet) and start a fresh one, which "
            "drops every name; with empty code that is all the call does."
        ),
    )

    @model_validator(mode="after")
    def _hold_timeout(self) -> RunCodeInput:
        self.hold_to_cap("timeout_s", RUN_CODE_TIMEOUT_CAP_S, "s")
        return self

    @model_validator(mode="after")
    def _code_or_reset(self) -> RunCodeInput:
        if not self.code.strip() and not self.reset:
            raise ValueError("code is empty; pass a snippet, or reset: true to restart the worker")
        return self


_ERROR_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "type": {"type": "string"},
        "message": {"type": "string"},
        "code": {"type": "string"},
        "traceback_tail": {"type": "string"},
    },
    "required": ["type", "message", "traceback_tail"],
}

RUN_CODE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["ok", "error", "timeout", "busy", "reset"],
            "description": (
                "ok: ran to the end. error: raised (see error). timeout: interrupted at "
                "timeout_s. busy: another snippet is running (see running). reset: the "
                "worker was restarted and no code ran."
            ),
        },
        "exec_seq": {
            "type": "integer",
            "description": "Server-owned call counter, continuous across worker restarts.",
        },
        "worker_pid": {
            "type": ["integer", "null"],
            "description": "The worker process; jobs it submits carry this owner pid.",
        },
        "stdout": {"type": "string", "description": "print() output; head and tail kept."},
        "stderr": {"type": "string", "description": "Python-level stderr; tail kept."},
        "result": {
            "type": ["string", "null"],
            "description": "repr of a trailing expression; absent when there is none.",
        },
        "truncated": {"type": "boolean"},
        "chars_dropped": {"type": "integer"},
        "elapsed_s": {"type": "number"},
        "error": _ERROR_SCHEMA,
        "running": {
            "type": ["object", "null"],
            "description": "On busy: the snippet that is running.",
            "properties": {
                "exec_seq": {"type": "integer"},
                "elapsed_s": {"type": "number"},
                "same_code": {
                    "type": "boolean",
                    "description": "The rejected code is byte-identical to the running one.",
                },
                "phase": {"type": "string", "enum": ["running", "interrupting"]},
            },
            "required": ["exec_seq", "elapsed_s", "same_code", "phase"],
        },
        "worker_restarted": {
            "type": ["object", "null"],
            "description": (
                "Set on the first call after a worker was replaced: jobs the previous "
                f"worker owned read as interrupted in {_LIST_CALL}, and the names it "
                "held are gone."
            ),
            "properties": {
                "previous_pid": {"type": ["integer", "null"]},
                "reason": {"type": "string"},
                "names_lost": {
                    "type": "array",
                    "items": {"type": "string"},
                    # Capped where it is made (USER_NAMES_CAP).
                    CUT: NEVER,
                    "description": (
                        f"The names earlier snippets set, lost with that worker; the "
                        f"{USER_NAMES_CAP} set last."
                    ),
                },
                "names_lost_count": {
                    "type": "integer",
                    "description": "How many names were lost, when names_lost lists only part.",
                },
            },
            "required": ["previous_pid", "reason"],
        },
        "modules_reread": {
            "type": "array",
            # One entry per module of the user's.
            CUT: NEVER,
            "description": (
                "Your modules read again before this snippet, because one of them changed "
                "on disk: names bound to them and to their functions and classes hold the "
                "new code, except names_unbound, which the new module no longer defines."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "module": {"type": "string"},
                    "names_unbound": {
                        "type": "array",
                        "items": {"type": "string"},
                        # An entry left out would be a name that fails unexplained.
                        CUT: NEVER,
                    },
                },
                "required": ["module"],
            },
        },
        "modules_not_reread": {
            "type": "array",
            # One entry per module of the user's that failed.
            CUT: NEVER,
            "description": (
                "Your modules that could not be imported again, or whose import the "
                "timeout or a cancellation ended: the names bound to them, and to their "
                "functions and classes, were unbound (names_unbound)."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "module": {"type": "string"},
                    "error": {"type": "string"},
                    "names_unbound": {
                        "type": "array",
                        "items": {"type": "string"},
                        # An entry left out would be a name that fails unexplained.
                        CUT: NEVER,
                    },
                },
                "required": ["module", "error"],
            },
        },
        "hint": {"type": ["string", "null"]},
    },
    "required": [
        "status",
        "exec_seq",
        "worker_pid",
        *empty_reply("ok"),
        "running",
        "worker_restarted",
        "hint",
    ],
}


#: What a read returns once the worker's reply pipe has closed.
_EOF: dict[str, Any] = {"op": "eof"}

_TIMEOUT_HINT = (
    f"Interrupted at timeout_s (max {RUN_CODE_TIMEOUT_CAP_S:g}). A simulation longer than "
    f"that: api.run_experiments(wait=False) then {_WAIT_CALL} or api.wait(job_id)."
)
_RESTART_HINT = (
    f"The worker was restarted; jobs the previous one owned read as interrupted in {_LIST_CALL}."
)
_MEMORY_HINT = (
    "Hold less at once (one step's traces, a window of the samples, a file read in "
    "pieces), or raise [tools] run_code_memory_mb."
)
#: The ``worker_restarted`` reason for a worker stopped over its memory limit.
_OVER_MEMORY = "stopped over its memory limit"


def run_code_memory_limit(memory_mb: int | None) -> int:
    """The bytes the worker may hold: ``[tools] run_code_memory_mb`` MiB, or
    half the machine's physical memory when that is unset."""
    if memory_mb is not None:
        return memory_mb * 1024 * 1024
    return psutil.virtual_memory().total // 2


def _mib(size: int) -> int:
    return size // (1024 * 1024)


class _OverLimitAtStart(RuntimeError):
    """A fresh worker already holds more than its memory limit."""

    def __init__(self, held: int) -> None:
        super().__init__()
        self.held = held


@dataclass
class _Running:
    seq: int
    code: str
    started: float
    phase: str = "running"


class CodeWorker:
    """One session's warm worker: spawn, run, interrupt, kill, respawn."""

    def __init__(
        self,
        working_dir: Path,
        config_path: Path | None,
        *,
        memory_mb: int | None = None,
    ) -> None:
        self.working_dir = working_dir
        self.config_path = config_path
        #: Past this, the worker is stopped while a snippet runs.
        self.memory_limit_bytes = run_code_memory_limit(memory_mb)
        #: What the worker held when it was stopped over the limit, until the
        #: reply says so.
        self._over_memory: int | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.exec_seq = 0
        self.running: _Running | None = None
        #: Why the previous worker went, reported once on the next reply.
        self.restarted: dict[str, Any] | None = None
        #: The names the worker's snippet scope holds, as its last reply listed
        #: them (the ``USER_NAMES_CAP`` set last), and how many there are.
        self._user_names: list[str] = []
        self._user_name_count = 0
        #: Names a snippet set that are gone, each with what its NameError
        #: says: lost with a replaced worker, or unbound because its module was
        #: not imported again or no longer defines it. A name a snippet sets
        #: again leaves.
        self._gone: dict[str, str] = {}
        #: The modules replies said were read again, or not, that no reply the
        #: caller got has said yet: a cancelled call's are said by the next.
        #: One entry per module, the latest.
        self._modules_reread: dict[str, dict[str, Any]] = {}
        self._modules_not_reread: dict[str, dict[str, Any]] = {}
        self._drain: asyncio.Task[None] | None = None
        self._windows_job: WindowsJob | None = None
        #: Reaps each worker as it exits and stops what it left in its group
        #: (``proc_kill.reap_process_group``).
        self._background = BackgroundTasks()
        self._reaped: asyncio.Task[int] | None = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process is not None else None

    def _live(self) -> asyncio.subprocess.Process | None:
        process = self.process
        return process if process is not None and process.returncode is None else None

    async def _spawn(self) -> None:
        executable, env = python_launch()
        self.process = await asyncio.create_subprocess_exec(
            executable,
            "-m",
            "ltspice_mcp.code_worker",
            str(self.working_dir),
            str(self.config_path or ""),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            cwd=self.working_dir,
            env=env,
            start_new_session=os.name != "nt",
            limit=_PIPE_LINE_LIMIT,
        )
        self._reaped = self._background.spawn(reap_process_group(self.process))
        if os.name == "nt":
            try:
                self._windows_job = WindowsJob(self.process.pid)
            except OSError:
                await self._kill()
                raise
        ready = await self._read_message(BOOT_TIMEOUT_S)
        if ready is None or ready.get("op") != "ready":
            error = (ready or {}).get("error", "the worker did not report ready in time")
            await self._kill()
            raise RuntimeError(f"run_code worker failed to start: {error}")
        if (held := self._over_limit()) is not None:
            await self._kill()
            raise _OverLimitAtStart(held)

    async def _ensure(self) -> None:
        """A live worker under its memory limit for the next snippet.

        A worker that exited is replaced, and so is one that holds more than
        its limit before the snippet starts, which memory a snippet freed but
        the worker kept, or a job it runs between calls, can leave it doing:
        the snippet is not stopped for memory it did not take.
        """
        if self._live() is None:
            reason = self._exit_reason()
        elif (held := self._over_limit()) is not None:
            reason = (
                f"held {_mib(held)} MiB before this snippet, over its "
                f"{_mib(self.memory_limit_bytes)} MiB memory limit"
            )
        else:
            return
        await self._kill(reason)
        await self._spawn()

    def _take_over_memory(self) -> int | None:
        """What the worker held when the watch stopped it, once."""
        over, self._over_memory = self._over_memory, None
        return over

    def _exit_reason(self) -> str:
        """Why the worker found gone went: stopped over its memory limit, as
        the watch records it, or exited on its own."""
        return _OVER_MEMORY if self._take_over_memory() is not None else "the worker exited"

    async def _kill(self, reason: str | None = None) -> None:
        """Kill the worker and reap its session; ``reason`` is what the next
        reply says about the worker that went."""
        process = self.process
        if process is None:
            return
        names, count = self._user_names, self._user_name_count
        self._user_names, self._user_name_count = [], 0
        # The worker's modules go with it; worker_restarted says so.
        self._modules_reread, self._modules_not_reread = {}, {}
        if reason is not None:
            restarted: dict[str, Any] = {"previous_pid": process.pid, "reason": reason}
            if names:
                restarted["names_lost"] = names
            if count > len(names):
                restarted["names_lost_count"] = count
            self.restarted = restarted
            self._gone = {
                name: (
                    f"{name!r} was lost when the worker was reset or replaced ({reason}); "
                    "set it again."
                )
                for name in names
            }
        if self._windows_job is not None:
            self._windows_job.close()
            self._windows_job = None
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        # A child a snippet spawned would otherwise outlive the worker, which
        # was started as a session leader: the reap stops it as the worker
        # exits, whenever that was, and nothing here signals by the worker's
        # pid, which another process may hold by now. A simulator LTspice
        # launched over WSL interop is a Windows process and is not reached;
        # its job record, owned by a dead pid, reads as interrupted.
        if self._reaped is not None:
            await asyncio.shield(self._reaped)
            self._reaped = None
        else:
            await process.wait()
        self.process = None

    async def settled(self) -> None:
        """Return once every worker has been reaped and what it left in its group
        stopped. The live worker's reap is among them and ends only when that
        worker exits, so this is for a caller that has stopped the worker; for
        the same reason ``SessionState.settled`` does not wait for it."""
        await self._background.settled()

    def _interrupt(self) -> None:
        """Ask the worker to stop the running snippet and keep the worker.

        Every caller that does so (the timeout, a cancelled call) asks here
        and kills only if no reply comes within ``INTERRUPT_GRACE_S``. POSIX:
        SIGINT to the worker alone. Windows has no signal for one process, so
        the interrupt goes on the request pipe and the worker's reader thread
        raises it in the snippet (``code_worker._interrupt_snippet``).
        """
        process = self._live()
        if process is None:
            return
        if self.running is not None:
            self.running.phase = "interrupting"
        if os.name == "nt":
            # Written without a drain, so a cancelled call can send it too: one
            # short line, which the pipe's buffer takes whole.
            if process.stdin is not None:
                with contextlib.suppress(OSError, RuntimeError):
                    process.stdin.write(b'{"op": "interrupt"}\n')
            return
        # Through the process handle, which signals only a worker not yet
        # reaped, never a pid another process may hold by now.
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(signal.SIGINT)

    async def close(self, reason: str | None = None, grace_s: float = CLOSE_GRACE_S) -> None:
        """Stop the worker: interrupt what runs, ask it to close, then kill."""
        if self._drain is not None:
            self._drain.cancel()
            self._drain = None
        process = self._live()
        if process is not None:
            if self.running is not None:
                if os.name == "nt":
                    # Nothing is kept after a close, so a Windows snippet is
                    # not given the grace an interrupt there may need.
                    process.kill()
                else:
                    self._interrupt()
            await self._send({"op": "close"})
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), grace_s)
        # Exited or not, the worker and whatever its snippets spawned go
        # together: a graceful exit leaves a child it started still running.
        await self._kill(reason)
        self.running = None

    # -- protocol ------------------------------------------------------------

    async def _send(self, message: dict[str, Any]) -> bool:
        if self.process is None or self.process.stdin is None:
            return False
        try:
            self.process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            await self.process.stdin.drain()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    async def _read_message(self, timeout_s: float) -> dict[str, Any] | None:
        """One reply line within ``timeout_s``; None on timeout, ``_EOF`` once
        the worker's pipe closed (it exited).

        ``asyncio.wait`` rather than ``wait_for``: the latter awaits the
        cancelled read, which is fine on a pipe but is not the habit this
        codebase keeps. A read this task abandons (an MCP cancellation) is
        cancelled too — a second ``readline`` on the same stream while one is
        pending is a RuntimeError, and a cancelled one keeps its buffer.
        """
        if self.process is None or self.process.stdout is None:
            return _EOF
        while True:
            reader = asyncio.ensure_future(self.process.stdout.readline())
            try:
                done, _ = await asyncio.wait({reader}, timeout=timeout_s)
            except asyncio.CancelledError:
                reader.cancel()
                raise
            if reader not in done:
                reader.cancel()
                return None
            line = reader.result()
            if not line:
                return _EOF
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict):
                return message

    async def _await_reply(self, seq: int, timeout_s: float) -> dict[str, Any] | None:
        """The reply carrying ``seq``; earlier replies (an interrupted
        predecessor's) are dropped on the way. None on timeout, ``_EOF`` if
        the worker exited first."""
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            message = await self._read_message(remaining)
            if message is None or message is _EOF:
                return message
            if message.get("op") == "reply" and message.get("seq") == seq:
                self._note_reply(message)
                return message

    def _note_reply(self, reply: dict[str, Any]) -> None:
        """Keep what a reply says of the snippet scope: the names it holds,
        which leave ``_gone``; the names a module read again unbound; and the
        modules read again, for the next reply the caller gets, which is a
        later call's when this one was cancelled."""
        self._user_names = list(reply.get("user_names") or [])
        self._user_name_count = int(reply.get("user_name_count") or 0)
        for name in self._user_names:
            self._gone.pop(name, None)
        for entry in reply.get("modules_reread") or []:
            self._modules_not_reread.pop(entry["module"], None)
            self._modules_reread[entry["module"]] = entry
            for name in entry.get("names_unbound", []):
                self._gone[name] = (
                    f"{name!r} was unbound: module {entry['module']!r} changed on disk and "
                    "no longer defines it."
                )
        for entry in reply.get("modules_not_reread") or []:
            self._modules_reread.pop(entry["module"], None)
            self._modules_not_reread[entry["module"]] = entry
            for name in entry.get("names_unbound", []):
                self._gone[name] = (
                    f"{name!r} was unbound: module {entry['module']!r} was not imported "
                    f"again ({entry['error']}); import it again."
                )

    async def _finish_interrupt(self, seq: int) -> None:
        """After an MCP cancellation: hold ``running`` until the interrupted
        reply arrives, so a call in that window is answered busy, not queued."""
        try:
            async with self._memory_watch():
                reply = await self._await_reply(seq, INTERRUPT_GRACE_S)
            if reply is None or reply is _EOF:
                await self._kill(
                    self._exit_reason() if reply is _EOF else "killed after a cancellation"
                )
        finally:
            self.running = None
            self._drain = None

    def _held_bytes(self) -> int | None:
        """The memory the worker holds now: resident memory, or on Windows the
        memory it has committed (psutil's ``vms`` there), which is what runs a
        Windows machine out. None once the worker is gone."""
        if self.process is None:
            return None
        try:
            info = psutil.Process(self.process.pid).memory_info()
        except psutil.Error:
            return None
        return info.vms if os.name == "nt" else info.rss

    def _over_limit(self) -> int | None:
        """What the worker holds, when that is more than its limit."""
        held = self._held_bytes()
        return held if held is not None and held > self.memory_limit_bytes else None

    async def _watch_memory(self) -> None:
        """Stop the worker once it holds more than its limit, for the reply to
        say so (``_lost``, or ``_exit_reason`` for a reply that came first).
        Runs while a snippet does: a snippet's own code is what grows the
        worker. A simulator it starts is not counted, which is why this reads
        the worker rather than setting a kernel limit as the parser's process
        has: a Job Object's limit binds each process in the job, simulators
        included, and an rlimit is inherited by them on POSIX, where an
        address-space limit also stops Wine from starting."""
        while True:
            if (held := self._over_limit()) is not None:
                self._over_memory = held
                process = self._live()
                if process is not None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                return
            await asyncio.sleep(MEMORY_POLL_S)

    async def _exchange(self, seq: int, code: str, timeout_s: float) -> dict[str, Any] | None:
        """Send one snippet and await its reply: one respawn if the worker died
        between calls, an interrupt at the timeout, the worker stopped over its
        memory limit. None or ``_EOF`` when the worker never answered."""
        request = {"op": "run", "seq": seq, "code": code, "timeout_s": timeout_s}
        if not await self._send(request):
            await self._ensure()
            if not await self._send(request):
                raise RuntimeError("run_code worker is not accepting requests")
        self._over_memory = None
        async with self._memory_watch():
            reply = await self._await_reply(seq, timeout_s)
            if reply is None:
                self._interrupt()
                reply = await self._await_reply(seq, INTERRUPT_GRACE_S)
                if reply is _EOF:
                    # The worker exited within the grace: the timeout cost the
                    # worker, which the reply says as it says a kill.
                    return None
                if reply is not None:
                    reply["status"] = "timeout"
        return reply

    @contextlib.asynccontextmanager
    async def _memory_watch(self) -> AsyncIterator[None]:
        """Stop the worker inside this block if it holds more than its limit
        (``_watch_memory``)."""
        watch = asyncio.ensure_future(self._watch_memory())
        try:
            yield
        finally:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch

    # -- the call ------------------------------------------------------------

    def _reply(self, status: str, **fields: Any) -> dict[str, Any]:
        restarted, self.restarted = self.restarted, None
        base: dict[str, Any] = {
            **empty_reply(status),
            "exec_seq": self.exec_seq,
            "worker_pid": self.pid,
            "running": None,
            "worker_restarted": restarted,
            "hint": None,
        }
        base.update(fields)
        return base

    def _busy(self, code: str) -> dict[str, Any]:
        current = self.running
        assert current is not None
        same = current.code == code
        return self._reply(
            "busy",
            running={
                "exec_seq": current.seq,
                "elapsed_s": round(time.monotonic() - current.started, 3),
                "same_code": same,
                "phase": current.phase,
            },
            hint=(
                "One snippet runs at a time. Wait for it and send again, or send "
                "reset: true to kill it."
                + (" This code is the one already running." if same else "")
            ),
        )

    def _memory_error(self, who: str, held: int, outcome: str) -> dict[str, Any]:
        """The ``MemoryLimit`` error: what held how much, over the limit, and
        what that did."""
        return {
            "type": "MemoryLimit",
            "message": (
                f"{who} {_mib(held)} MiB, over the {_mib(self.memory_limit_bytes)} MiB "
                f"limit on its memory ([tools] run_code_memory_mb), {outcome}"
            ),
            "traceback_tail": "",
        }

    async def _lost(self, died: bool, elapsed_s: float) -> dict[str, Any]:
        """No answer: the worker was stopped over its memory limit, it exited,
        or it ignored the interrupt. The reply is built first, so the restart
        it causes is reported where the contract puts it: on the next call."""
        if (over := self._take_over_memory()) is not None:
            reply = self._reply(
                "error",
                error=self._memory_error("the worker held", over, "and was stopped"),
                hint=f"{_MEMORY_HINT} {_RESTART_HINT}",
            )
            await self._kill(_OVER_MEMORY)
            return reply
        if died:
            reply = self._reply(
                "error",
                error={
                    "type": "WorkerDied",
                    "message": "the worker exited while running this snippet",
                    "traceback_tail": "",
                },
                hint=_RESTART_HINT,
            )
        else:
            reply = self._reply(
                "timeout",
                elapsed_s=round(elapsed_s, 3),
                hint=f"{_TIMEOUT_HINT} {_RESTART_HINT}",
            )
        await self._kill("the worker exited" if died else "killed after a timeout")
        return reply

    async def run(self, code: str, timeout_s: float, reset: bool) -> dict[str, Any]:
        if reset:
            await self.close("reset requested")
            if not code.strip():
                return self._reply("reset", hint=_RESTART_HINT)
        if self.running is not None:
            return self._busy(code)
        # Claimed before the worker boots: a boot can outlast a caller's wait,
        # and a call arriving during it would otherwise pass the check above and
        # read the reply pipe alongside this one.
        self.exec_seq += 1
        seq = self.exec_seq
        started = time.monotonic()
        self.running = _Running(seq, code, started)
        try:
            await self._ensure()
        except BaseException as exc:
            self.running = None
            self.exec_seq -= 1
            if isinstance(exc, _OverLimitAtStart):
                return self._reply(
                    "error",
                    error=self._memory_error(
                        "a fresh worker holds", exc.held, "so the snippet did not run"
                    ),
                    hint=(
                        f"Set [tools] run_code_memory_mb above {_mib(exc.held)} and "
                        "restart the server."
                    ),
                )
            if not isinstance(exc, (OSError, RuntimeError)):
                raise
            return self._reply(
                "error",
                error={"type": "WorkerBootFailed", "message": str(exc), "traceback_tail": ""},
                hint="The worker could not start; the server's log has the details.",
            )
        try:
            reply = await self._exchange(seq, code, timeout_s)
        except asyncio.CancelledError:
            if self._live() is not None:
                self._interrupt()
                self._drain = asyncio.ensure_future(self._finish_interrupt(seq))
            else:
                self.running = None
            raise
        finally:
            if self._drain is None:
                self.running = None
        if reply is None or reply is _EOF:
            return await self._lost(reply is _EOF, time.monotonic() - started)
        if reply["status"] == "interrupted":
            reply["status"] = "timeout"
        fields = {key: reply[key] for key in empty_reply("ok") if key != "status"}
        # A refusal's hint is the reply's hint, said once (``code_worker._error_of``).
        refusal_hint = fields["error"].pop("hint", None) if fields["error"] else None
        fields["modules_reread"] = [self._modules_reread[m] for m in sorted(self._modules_reread)]
        fields["modules_not_reread"] = [
            self._modules_not_reread[m] for m in sorted(self._modules_not_reread)
        ]
        self._modules_reread, self._modules_not_reread = {}, {}
        result = self._reply(reply["status"], **fields)
        result["hint"] = _hint(result, self._gone, refusal_hint)
        return result


#: The name a NameError's message names.
_UNDEFINED_NAME = re.compile(r"name '([^']+)' is not defined")


def _hint(
    reply: dict[str, Any], gone: Mapping[str, str], refusal_hint: str | None = None
) -> str | None:
    """The reply's recovery steps; ``gone`` says what became of a name a
    snippet set and no longer has (``CodeWorker._gone``), and
    ``refusal_hint`` is the recovery step of the Python API's refusal the
    snippet raised, if it has one."""
    parts: list[str] = []
    if reply["status"] == "timeout":
        parts.append(_TIMEOUT_HINT)
    elif reply["status"] == "error" and reply["error"]["type"] == "NameError":
        # A name no snippet set needs no word beyond the error's own.
        named = _UNDEFINED_NAME.match(reply["error"]["message"])
        if named and named.group(1) in gone:
            parts.append(gone[named.group(1)])
    elif reply["status"] == "error" and "code" in reply["error"]:
        # A refusal's own step, or none: its message then names its way on.
        if refusal_hint is not None:
            parts.append(refusal_hint)
    elif reply["status"] == "error":
        parts.append("reference('<op>') lists an op's arguments; the traceback names the line.")
    if reply["truncated"]:
        parts.append(
            f"Output is capped at {STDOUT_HEAD_CHARS + STDOUT_TAIL_CHARS} characters; "
            "print less, or write to a file and read it."
        )
    if reply["worker_restarted"] is not None:
        parts.append(_RESTART_HINT)
    return " ".join(parts) or None


def worker_for(state: SessionState) -> CodeWorker:
    if state.code_worker is None:
        state.code_worker = CodeWorker(
            state.working_dir,
            state.config.config_path,
            memory_mb=state.config.run_code_memory_mb,
        )
    return state.code_worker


@registry.tool(
    name="run_code",
    title="Run Python Code",
    description=(
        "Run a Python snippet in a warm worker that holds this server's Python API as "
        "`api`. The snippet has the server process's own file and process "
        "authority, which no sandbox confines, so permission this tool like a shell. For "
        "loops over many runs, numpy on samples, and compute-decide-compute; a "
        "single run or measurement is a tool call. Trace math is numpy on one "
        "step's traces, r.trace(name, step=k) on r.axis(step=k); "
        "compute_signal_stats and time_weighted_quantiles weight a derived "
        "trace's statistics and quantiles by time, which np.mean and "
        "np.percentile do not (guide section 'signals'). "
        f"In scope: {_IN_SCOPE} — reference('run_experiments') lists an op's "
        "arguments, so read it before guessing them. Names persist until the worker "
        "restarts (the reply lists those lost); a changed module of yours is read "
        f"again. stdout keeps the first {STDOUT_HEAD_CHARS} and last "
        f"{STDOUT_TAIL_CHARS} characters of print() output, stderr its last "
        f"{STDERR_TAIL_CHARS}, result the repr of a trailing expression "
        f"({RESULT_CHARS}). Bound: timeout_s, default 60 (max {RUN_CODE_TIMEOUT_CAP_S:g}); "
        "a wait on a run ends just before it, naming the job, which keeps running; a "
        "timeout elsewhere interrupts the snippet, and kills the worker, with the jobs "
        f"it started and its names, when it does not stop within {INTERRUPT_GRACE_S:g} s. "
        "The worker is "
        "stopped if it holds more memory than [tools] run_code_memory_mb (default half "
        "the machine's). One snippet at a time: a call during another is answered busy, "
        "not queued."
    ),
    input_model=RunCodeInput,
    annotations=types.ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
    output_schema=RUN_CODE_OUTPUT_SCHEMA,
    gate="run_code",
)
async def handle_run_code(args: RunCodeInput, state: SessionState) -> types.CallToolResult:
    reply = await worker_for(state).run(args.code, args.timeout_s, args.reset)
    held = args.argument_notes()
    if held:
        # Said as warnings and in the hint, ahead of the reply's own recovery step.
        reply["warnings"] = [*reply.get("warnings", []), *held]
        reply["hint"] = " ".join([*held, *([reply["hint"]] if reply["hint"] else [])])
    return format_response(reply)
