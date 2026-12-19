"""One kept parser tree per process: its sessions share it, one call at a time.

The tests through ``services`` read with the real worker; the ones of a bare
``WarmParser`` run a fixture worker whose modes hold a call open, fail it in a
chosen way or grow the worker, so each way a call can end is seen at the tree.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pytest

from ltspice_mcp.errors import (
    AnalysisDeadlineExceeded,
    PathSecurityError,
    ResultError,
    ResultHoldsNoPointError,
    error_hint,
)
from ltspice_mcp.lib import parser_process, parser_protocol, parser_service, services
from ltspice_mcp.lib.parser_process import (
    JsonValue,
    ParserProcessError,
    ParserProcessLimits,
    WarmParser,
)
from ltspice_mcp.lib.store import parser_file_in
from ltspice_mcp.state import SessionState
from tests import parser_refusal
from tests.conftest import (
    LIVENESS_S,
    process_running,
    stage_recorded_fixture,
    wait_until,
    written,
)
from tests.test_parser_service import source, write_raw

_FIXTURE = """
import json, os, struct, subprocess, sys, time
from pathlib import Path
from ltspice_mcp.lib.store import parser_file_in

_HELD = []

class Refused(ValueError):
    parser_keeps = True

class Unclassified(ValueError):
    parser_keeps = True
    parser_code = "bogus"

def _ok(work_dir):
    parser_file_in(work_dir, "array_0000.bin").write_bytes(struct.pack("<d", 2 / 3))
    parser_file_in(work_dir, "result.json").write_text(json.dumps({
        "value": 2 / 3, "array": "array_0000.bin", "pid": os.getpid(),
    }), encoding="utf-8")

def parse_request(request, work_dir):
    mode = request.get("mode", "ok")
    if mode in ("gate", "write"):
        with parser_file_in(work_dir, "started.json").open("w", encoding="utf-8") as started:
            if request.get("hold_start"):
                # The file exists, empty, until the test lets its text land.
                started.flush()
                while not parser_file_in(work_dir, "finish_start").exists():
                    time.sleep(0.01)
            started.write(json.dumps({"pid": os.getpid()}))
    if mode == "gate":
        while not parser_file_in(work_dir, "release").exists():
            time.sleep(0.01)
        mode = request.get("then", "ok")
    if mode == "write":
        for n in range(1000000):
            parser_file_in(work_dir, f"spill_{n}.bin").write_bytes(b"x")
            time.sleep(0.005)
    if mode == "hold":
        _HELD.append(bytearray(request["bytes"]))
    if mode == "crash":
        with open("attempts.txt", "a", encoding="utf-8") as attempts:
            attempts.write(f"{os.getpid()}\\n")
        os._exit(17)
    if mode == "nomemory":
        # The bootstrap runs as __main__: its worker can no longer read what it holds.
        sys.modules["__main__"]._held = lambda: None
    if mode in ("stray", "stray_refuse"):
        stray = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=os.name != "nt",
        )
        with open("strays.txt", "a", encoding="utf-8") as strays:
            strays.write(f"{stray.pid}\\n")
    if mode == "memory":
        bytearray(1024 * 1024 * 1024)
    if mode == "error":
        raise ValueError("broken")
    if mode in ("refuse", "stray_refuse"):
        raise Refused("refused before reading")
    if mode == "unclassified":
        raise Unclassified("kept by a code the server does not know")
    if mode == "unreadable":
        parser_file_in(work_dir, "result.json").write_text("not json", encoding="utf-8")
        return
    _ok(work_dir)
"""


class _Arrivals(threading.Condition):
    """A warm parser's lock that names each thread that came to it, so a test
    knows a second caller reached the parser while the first call runs."""

    def __init__(self) -> None:
        super().__init__()
        self.arrived: set[str] = set()

    def __enter__(self) -> bool:
        self.arrived.add(threading.current_thread().name)
        return super().__enter__()


def _limits(memory_bytes: int = 128 * 1024 * 1024) -> ParserProcessLimits:
    return ParserProcessLimits(
        memory_bytes=memory_bytes,
        request_bytes=65536,
        metadata_bytes=4096,
        error_bytes=1024,
        cleanup_grace_s=LIVENESS_S,
    )


class _Fixture:
    """A warm parser running the fixture worker, and a maker of its calls."""

    def __init__(self, home: Path, limits: ParserProcessLimits) -> None:
        self.home = home
        self.parser = WarmParser(limits, home, _worker_module="parser_fixture")
        self.lock = _Arrivals()
        self.parser._lock = self.lock
        self._calls = iter(range(1000))

    def directory(self) -> Path:
        directory = self.home.parent / f"call-{next(self._calls)}"
        directory.mkdir()
        return directory

    def call(self, request: dict[str, JsonValue], directory: Path | None = None, **kwargs: Any):
        kwargs.setdefault("deadline", time.monotonic() + LIVENESS_S)
        return self.parser.call(
            request,
            work_dir=directory or self.directory(),
            cancel=kwargs.pop("cancel", None),
            **kwargs,
        )

    @property
    def pid(self) -> int | None:
        tree = self.parser._tree
        return tree.worker_pid if tree is not None else None


def _fixture(tmp_path: Path, limits: ParserProcessLimits) -> _Fixture:
    if parser_refusal.REFUSAL is not None:
        pytest.skip(parser_refusal.REASON)
    home = tmp_path / "warm"
    home.mkdir()
    parser_file_in(home, "parser_fixture.py").write_text(_FIXTURE, encoding="utf-8")
    return _Fixture(home, limits)


@pytest.fixture
def warm(tmp_path: Path) -> Iterator[_Fixture]:
    fixture = _fixture(tmp_path, _limits())
    yield fixture
    fixture.parser.close()


class _Reader(threading.Thread):
    """A call on its own thread, holding what it returned or raised."""

    def __init__(self, name: str, call: Callable[[], Any]) -> None:
        super().__init__(name=name, daemon=True)
        self._call = call
        self.result: Any = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.result = self._call()
        except BaseException as exc:
            self.error = exc


def _started(directory: Path) -> Callable[[], int | None]:
    """A poll for the worker pid a held call writes when it starts. The worker
    creates the file before its text lands, so the poll waits for the text."""
    return written(parser_file_in(directory, "started.json"), lambda text: json.loads(text)["pid"])


def _gated(
    fixture: _Fixture, then: str = "ok", *, directory: Path | None = None, hold_start: bool = False
) -> tuple[_Reader, Path, int]:
    """A call held open in the worker until the test releases it, and its worker."""
    directory = directory or fixture.directory()
    request: dict[str, JsonValue] = {"mode": "gate", "then": then, "hold_start": hold_start}
    reader = _Reader("reader-a", lambda: fixture.call(request, directory))
    reader.start()
    pid = wait_until(_started(directory), what="the gated call to start in the worker")
    return reader, directory, pid


def _joined(readers: list[_Reader], gate: Path) -> None:
    """Join every reader; a reader still running then releases the gate and
    fails the test, so a caller that cannot give up its wait does not hang it."""
    for reader in readers:
        reader.join(LIVENESS_S)
    stuck = [reader.name for reader in readers if reader.is_alive()]
    if stuck:
        parser_file_in(gate, "release").write_text("", encoding="ascii")
        for reader in readers:
            reader.join(LIVENESS_S)
        pytest.fail(f"{stuck} still waited for the call in flight past their own deadline")


def _worker_pid(state: SessionState) -> int | None:
    """The worker of the parser tree this session reads through, if one runs."""
    warm = state.results._warm
    tree = warm._tree if warm is not None else None
    return tree.worker_pid if tree is not None else None


def _session(config, tmp_path_factory, name: str) -> SessionState:
    """Another session of this process, sandboxed to a folder of its own."""
    folder = tmp_path_factory.mktemp(name)
    return SessionState.create(
        replace(
            config,
            working_dir=folder,
            allowed_paths=[folder],
            config_path=folder.parent / f"{folder.name}.ltspice-mcp.toml",
        ),
        available={},
    )


# Memory, deadlines and crashes of a kept tree.


def test_a_memory_limit_while_a_second_call_waits_ends_only_the_first(warm):
    first, gate, pid = _gated(warm, then="memory")
    second = _Reader("reader-b", lambda: warm.call({}))
    second.start()
    wait_until(lambda: "reader-b" in warm.lock.arrived, what="the second call to reach the parser")
    parser_file_in(gate, "release").write_text("", encoding="ascii")
    _joined([first, second], gate)
    assert isinstance(first.error, ParserProcessError)
    assert first.error.code == "memory_limit"
    assert first.error.reaped
    assert second.error is None
    assert second.result.metadata["value"] == pytest.approx(2 / 3)
    assert second.result.worker_pid not in (None, pid)
    assert not process_running(pid)


def test_a_deadline_while_a_kept_worker_writes_files_reaps_it_before_the_reply(
    warm, parser_deadline_passed
):
    directory = warm.directory()
    reader = _Reader("reader-a", lambda: warm.call({"mode": "write"}, directory))
    reader.start()
    wait_until(
        lambda: len(list(directory.glob("spill_*.bin"))) >= 3,
        what="the worker to be writing files",
    )
    pid = wait_until(_started(directory), what="the worker to say it started")
    parser_deadline_passed.set()
    reader.join(LIVENESS_S)
    assert not reader.is_alive()
    assert isinstance(reader.error, ParserProcessError)
    assert reader.error.code == "deadline"
    assert reader.error.reaped
    assert not process_running(pid)
    written = len(list(directory.glob("spill_*.bin")))
    parser_deadline_passed.clear()
    assert warm.call({}).worker_pid != pid
    assert len(list(directory.glob("spill_*.bin"))) == written


def test_an_idle_worker_that_died_is_replaced_for_the_next_read(
    state_no_sim, work_dir, fresh_parser
):
    """The tree's worker is killed between reads: the next read is served by a
    new worker, with no error."""
    services.load_raw_sync(
        source(write_raw(work_dir / "one.raw", 1.0), state_no_sim), state_no_sim
    )
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    tree = state_no_sim.results._warm._tree
    psutil.Process(pid).kill()
    wait_until(
        lambda: tree.process.poll() is not None or tree.closed_replies,
        what="the tree to see its worker gone",
    )
    raw = services.load_raw_sync(
        source(write_raw(work_dir / "two.raw", 2.0), state_no_sim), state_no_sim
    )
    assert raw.get_wave("v(out)")[0] == 2
    assert _worker_pid(state_no_sim) not in (None, pid)


def test_a_worker_that_dies_after_the_request_is_written_fails_that_call(warm):
    """No retry: a death after the request is sent is the call's failure."""
    warm.call({})
    with pytest.raises(ParserProcessError, match="exited without replying") as crashed:
        warm.call({"mode": "crash"})
    assert crashed.value.code == "worker_crashed"
    attempts = (warm.home / "attempts.txt").read_text(encoding="utf-8").split()
    assert len(attempts) == 1
    assert crashed.value.reaped
    assert not process_running(int(attempts[0]))
    assert warm.call({}).worker_pid != int(attempts[0])


# Sessions and threads sharing the tree.


def test_two_threads_of_one_session_read_one_file_on_one_worker(
    state_no_sim, work_dir, monkeypatch, fresh_parser
):
    """Both threads get one snapshot from one decode: the read that waited for
    the other is served from the session's cache or its stamp index."""
    path = write_raw(work_dir / "shared.raw", 3.0)
    selected = source(path, state_no_sim)
    services.load_raw_sync(source(write_raw(work_dir / "warmup.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    decodes: list[str] = []
    decode = parser_protocol.read_parsed_artifacts

    def counted(metadata, *args, **kwargs):
        decodes.append(threading.current_thread().name)
        return decode(metadata, *args, **kwargs)

    monkeypatch.setattr(parser_service, "read_parsed_artifacts", counted)
    barrier = threading.Barrier(2)

    def read():
        barrier.wait(LIVENESS_S)
        return parser_service.load_artifacts_sync(
            selected, state_no_sim, deadline=time.monotonic() + LIVENESS_S, require_raw=True
        )

    readers = [_Reader(f"reader-{n}", read) for n in range(2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(LIVENESS_S)
    assert [reader.error for reader in readers] == [None, None]
    assert len(decodes) == 1
    first, second = (reader.result for reader in readers)
    assert first.snapshot_id == second.snapshot_id
    assert [r.raw.get_wave("v(out)")[0] for r in (first, second)] == [3, 3]
    assert _worker_pid(state_no_sim) == pid


def test_two_sessions_read_through_one_worker_in_turn(
    state_no_sim, config, tmp_path_factory, work_dir, monkeypatch, fresh_parser,
    parser_deadline_passed,
):
    """While one session's read holds the tree, another session's read waits
    for it: it ends at its own deadline or cancel and leaves the first read
    alone, and once the first is done it is served by the same worker."""
    other = _session(config, tmp_path_factory, "other")
    warm = parser_process.shared_parser(parser_service.PROCESS_LIMITS)
    lock = _Arrivals()
    monkeypatch.setattr(warm, "_lock", lock)
    services.load_raw_sync(source(write_raw(work_dir / "warmup.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    entered, release = threading.Event(), threading.Event()
    call = parser_process.ParserTree.call

    def held(tree, *args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(LIVENESS_S)
        return call(tree, *args, **kwargs)

    monkeypatch.setattr(parser_process.ParserTree, "call", held)
    first = _Reader(
        "reader-a",
        lambda: services.load_raw_sync(
            source(write_raw(work_dir / "a.raw", 1.0), state_no_sim), state_no_sim
        ),
    )
    other_path = write_raw(other.config.working_dir / "b.raw", 2.0)
    late = _Reader("reader-b-deadline", lambda: services.load_raw_sync(source(other_path, other), other))
    cancel = threading.Event()
    cancelled = _Reader(
        "reader-b-cancel",
        lambda: parser_service.load_raw_sync(
            source(other_path, other), other, deadline=time.monotonic() + LIVENESS_S, cancel=cancel
        ),
    )
    first.start()
    try:
        assert entered.wait(LIVENESS_S)
        late.start()
        wait_until(lambda: late.name in lock.arrived, what="the second session to reach the parser")
        parser_deadline_passed.set()
        late.join(LIVENESS_S)
        parser_deadline_passed.clear()
        cancelled.start()
        wait_until(
            lambda: cancelled.name in lock.arrived, what="the cancelled read to reach the parser"
        )
        cancel.set()
        cancelled.join(LIVENESS_S)
        stuck = [reader.name for reader in (late, cancelled) if reader.is_alive()]
    finally:
        # A failed wait must not leave the read in flight held.
        release.set()
        first.join(LIVENESS_S)
    assert not stuck, f"{stuck} still waited for the read in flight"
    assert isinstance(late.error, AnalysisDeadlineExceeded)
    assert isinstance(cancelled.error, ResultError)
    assert isinstance(cancelled.error.__cause__, ParserProcessError)
    assert cancelled.error.__cause__.code == "cancelled"
    assert first.error is None
    assert first.result.get_wave("v(out)")[0] == 1
    assert _worker_pid(state_no_sim) == pid
    second = services.load_raw_sync(source(other_path, other), other)
    assert second.get_wave("v(out)")[0] == 2
    assert other.results._warm is state_no_sim.results._warm is warm
    assert _worker_pid(other) == pid


def test_a_started_file_is_read_once_its_text_lands(warm, monkeypatch):
    """The worker creates its started file before it writes the pid, so a
    test that waits for the file to exist reads nothing. The wait is held while
    the file exists empty, and still returns the pid once the text lands."""
    directory = warm.directory()
    started = parser_file_in(directory, "started.json")
    seen_empty = threading.Event()
    real_written = written

    def watched(path: Path, parse: Callable[[str], Any]) -> Callable[[], Any]:
        probe = real_written(path, parse)

        def watching() -> Any:
            value = probe()
            if value is None and path == started and path.exists():
                seen_empty.set()
            return value

        return watching

    monkeypatch.setattr(sys.modules[__name__], "written", watched)
    outer = _Reader("waiter", lambda: _gated(warm, directory=directory, hold_start=True))
    outer.start()
    try:
        wait_until(
            lambda: seen_empty.is_set() or not outer.is_alive(),
            what="the wait to see the started file before its text",
        )
    finally:
        parser_file_in(directory, "finish_start").write_text("", encoding="ascii")
        outer.join(LIVENESS_S)
    assert outer.error is None, outer.error
    assert seen_empty.is_set()
    held, gate, pid = outer.result
    parser_file_in(gate, "release").write_text("", encoding="ascii")
    _joined([held], gate)
    assert held.error is None
    assert pid == held.result.worker_pid


def test_a_waiting_call_gives_up_at_its_own_deadline_or_cancel(warm):
    """The call in flight keeps its worker; the ones waiting for it end on
    their own deadline or cancel, as calls that were never sent."""
    first, gate, pid = _gated(warm)
    # timing: the waiting call's own short deadline is the value under test
    late = _Reader("reader-b", lambda: warm.call({}, deadline=time.monotonic() + 0.5))
    cancel = threading.Event()
    cancelled = _Reader("reader-c", lambda: warm.call({}, cancel=cancel))
    late.start()
    cancelled.start()
    wait_until(
        lambda: {"reader-b", "reader-c"} <= warm.lock.arrived,
        what="both calls to reach the parser",
    )
    cancel.set()
    _joined([late, cancelled], gate)
    assert isinstance(late.error, ParserProcessError)
    assert (late.error.code, late.error.reaped) == ("deadline", True)
    assert isinstance(cancelled.error, ParserProcessError)
    assert (cancelled.error.code, cancelled.error.reaped) == ("cancelled", True)
    assert process_running(pid)
    parser_file_in(gate, "release").write_text("", encoding="ascii")
    _joined([first], gate)
    assert first.error is None
    assert first.result.worker_pid == pid
    assert warm.call({}).worker_pid == pid


@pytest.mark.parametrize("closer", ["close", "idle"])
def test_a_waiting_call_keeps_its_own_deadline_and_cancel_while_the_tree_closes(
    warm, monkeypatch, parser_deadline_passed, closer
):
    """A close, asked for or by the idle watcher, does not hold the lock while
    the tree ends: a call that waits for it ends at its own deadline or cancel."""
    closing, release = threading.Event(), threading.Event()
    close = parser_process.ParserTree.close

    def held(tree):
        if not closing.is_set():
            closing.set()
            assert release.wait(LIVENESS_S)
        return close(tree)

    pid = warm.call({}).worker_pid
    monkeypatch.setattr(parser_process.ParserTree, "close", held)
    late = _Reader("waiter-deadline", lambda: warm.call({}))
    cancel = threading.Event()
    cancelled = _Reader("waiter-cancel", lambda: warm.call({}, cancel=cancel))
    closer_thread = _Reader("closer", warm.parser.close) if closer == "close" else None
    try:
        if closer_thread is not None:
            closer_thread.start()
        else:
            # Only now that the close is held: wake the watcher to find the tree idle.
            monkeypatch.setattr(parser_process, "WARM_IDLE_S", 0.0)
            with warm.lock:
                warm.lock.notify_all()
        assert closing.wait(LIVENESS_S)
        late.start()
        wait_until(
            lambda: late.name in warm.lock.arrived, what="the first waiter to reach the parser"
        )
        parser_deadline_passed.set()
        late.join(LIVENESS_S)
        parser_deadline_passed.clear()
        cancelled.start()
        wait_until(
            lambda: cancelled.name in warm.lock.arrived, what="the second waiter to reach the parser"
        )
        cancel.set()
        cancelled.join(LIVENESS_S)
        stuck = [reader.name for reader in (late, cancelled) if reader.is_alive()]
    finally:
        # A failed wait must not leave the close, and the watcher with it, held.
        release.set()
        for reader in (late, cancelled, closer_thread):
            if reader is not None and reader.ident is not None:
                reader.join(LIVENESS_S)
    assert not stuck, f"{stuck} waited for the close past their own deadline or cancel"
    assert isinstance(late.error, ParserProcessError)
    assert (late.error.code, late.error.reaped) == ("deadline", True)
    assert isinstance(cancelled.error, ParserProcessError)
    assert (cancelled.error.code, cancelled.error.reaped) == ("cancelled", True)
    if closer_thread is not None:
        assert closer_thread.result is True
    wait_until(
        lambda: warm.pid is None and not process_running(pid), what="the tree to be retired"
    )
    monkeypatch.undo()
    assert warm.call({}).worker_pid not in (None, pid)


def test_a_session_reads_only_what_its_own_sandbox_admits(
    state_no_sim, config, tmp_path_factory, work_dir, fresh_parser
):
    other = _session(config, tmp_path_factory, "other")
    path = write_raw(work_dir / "mine.raw", 4.0)
    mine = services.load_raw_sync(source(path, state_no_sim), state_no_sim)
    with pytest.raises(PathSecurityError, match="outside allowed directories"):
        services.load_raw_sync(source(path, other), other)
    copy = other.config.working_dir / "mine.raw"
    copy.write_bytes(path.read_bytes())
    theirs = services.load_raw_sync(source(copy, other), other)
    assert theirs is not mine
    assert theirs.get_wave("v(out)")[0] == 4
    assert other.results.entry_count == 1
    assert _worker_pid(other) == _worker_pid(state_no_sim)


def test_a_file_changed_between_reads_is_read_again_by_the_kept_worker(
    state_no_sim, work_dir, unsettled_stamps, fresh_parser
):
    path = write_raw(work_dir / "changed.raw", 1.0)
    selected = source(path, state_no_sim)
    assert services.load_raw_sync(selected, state_no_sim).get_wave("v(out)")[0] == 1
    pid = _worker_pid(state_no_sim)
    write_raw(path, 2.0)
    assert services.load_raw_sync(selected, state_no_sim).get_wave("v(out)")[0] == 2
    assert _worker_pid(state_no_sim) == pid


def _fds(pid: int) -> set[str]:
    folder = Path(f"/proc/{pid}/fd")
    return {os.readlink(folder / name) for name in os.listdir(folder)}


def _gate_fds(pid: int) -> set[str]:
    """The files a worker holds once it waits at its gate for the next call,
    where it also holds the selector it waits with."""
    wait_until(
        lambda: "anon_inode:[eventpoll]" in _fds(pid), what="the worker to wait at its gate"
    )
    return _fds(pid)


def test_reads_through_a_kept_worker_equal_reads_through_a_new_one(
    state_no_sim, config, tmp_path_factory, work_dir, fresh_parser
):
    """A, B and A again, read by two sessions through one worker, match what a
    new worker reads; on Linux the worker holds no more files after them."""
    other = _session(config, tmp_path_factory, "other")
    a = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    other_a = other.config.working_dir / a.name
    other_a.write_bytes(a.read_bytes())
    b = write_raw(other.config.working_dir / "b.raw", 5.0)
    first = services.load_raw_sync(source(a, state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    before = _gate_fds(pid) if sys.platform == "linux" else None
    second = services.load_raw_sync(source(b, other), other)
    third = services.load_raw_sync(source(other_a, other), other)
    assert _worker_pid(other) == pid
    if before is not None:
        assert _gate_fds(pid) == before
    assert state_no_sim.results._warm.close()
    fresh = _session(config, tmp_path_factory, "fresh")
    fresh_a = fresh.config.working_dir / a.name
    fresh_a.write_bytes(a.read_bytes())
    fresh_b = fresh.config.working_dir / b.name
    fresh_b.write_bytes(b.read_bytes())
    new_a = services.load_raw_sync(source(fresh_a, fresh), fresh)
    new_b = services.load_raw_sync(source(fresh_b, fresh), fresh)
    assert _worker_pid(fresh) not in (None, pid)
    for kept, new in ((first, new_a), (second, new_b), (third, new_a)):
        assert kept.get_trace_names() == new.get_trace_names()
        assert kept.raw_params == new.raw_params
        for name in kept.get_trace_names():
            np.testing.assert_array_equal(kept.get_wave(name), new.get_wave(name))


# What a kept tree outlives, and what ends it.


def _too_large(path: Path) -> Path:
    points = parser_service.NUMERIC_BYTES // 8 + 1
    path.write_bytes(
        (
            "Title: too large\nDate: recorded\nCommand: ngspice-42\n"
            "Plotname: Transient Analysis\nFlags: real\nNo. Variables: 1\n"
            f"No. Points: {points}\nVariables:\n\t0\ttime\ttime\nBinary:\n"
        ).encode("ascii")
    )
    return path


def _refused(code: str, work_dir: Path, state: SessionState, monkeypatch) -> Any:
    path = write_raw(work_dir / f"{code}.raw", 6.0)
    selected = source(path, state)
    if code == "signals_not_found":
        return replace(selected, signals=("v(nowhere)",))
    if code == "window_refused":
        return replace(selected, window=(0.0, 1.0))
    if code == "raw_holds_no_point":
        path.write_bytes(b"")
        return selected
    if code == "too_large":
        return source(_too_large(path), state)
    monkeypatch.setattr(parser_service, "DECODE_BYTES", 1)
    return replace(selected, signals=("v(out)",))


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("signals_not_found", ResultError),
        ("window_refused", ResultError),
        ("raw_holds_no_point", ResultHoldsNoPointError),
        ("too_large", ResultError),
        ("too_large_to_decode", ResultError),
    ],
)
def test_a_refusal_the_worker_classified_keeps_its_worker(
    state_no_sim, work_dir, monkeypatch, fresh_parser, code, error
):
    services.load_raw_sync(source(write_raw(work_dir / "good.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    refused = _refused(code, work_dir, state_no_sim, monkeypatch)
    with pytest.raises(error, match=re.escape(str(refused.raw))) as raised:
        services.load_raw_sync(refused, state_no_sim)
    assert isinstance(raised.value.__cause__, ParserProcessError)
    assert raised.value.__cause__.code == code
    assert _worker_pid(state_no_sim) == pid
    monkeypatch.undo()
    after = services.load_raw_sync(
        source(write_raw(work_dir / "after.raw", 7.0), state_no_sim), state_no_sim
    )
    assert after.get_wave("v(out)")[0] == 7
    assert _worker_pid(state_no_sim) == pid


def _kept_refusal(kind: str, work_dir: Path, state: SessionState) -> Any:
    """A read the worker refuses from its own check, before it opens a source
    (a job's RAW that is gone) or from the bytes of a header it reads (a line
    cut short)."""
    if kind == "missing_raw":
        # A job's own artifact is not asked for in the parent, so the worker is.
        return replace(source(work_dir / "gone.raw", state), trusted_job_artifact=True)
    path = work_dir / "cut.raw"
    path.write_bytes(b"Title: cut short\nDate: recorded")
    return source(path, state)


# What the caller is told, taken from the reads before these refusals kept the
# worker: the same class, words and code, and the hint where a job is read.
_TOLD = {
    "missing_raw": "FileNotFoundError: Requested RAW file is unavailable",
    "bad_header": "RawHeaderError: RAW plot 0, byte 31: truncated line or missing line ending",
}


@pytest.mark.parametrize("kind", ["missing_raw", "bad_header"])
def test_a_kept_refusal_tells_the_caller_what_it_told_before(state_no_sim, work_dir, kind):
    refused = _kept_refusal(kind, work_dir, state_no_sim)
    with pytest.raises(ResultError, match="Failed to parse result file") as raised:
        services.load_raw_sync(refused, state_no_sim)
    assert type(raised.value) is ResultError
    assert str(raised.value) == f"Failed to parse result file {refused.raw}: {_TOLD[kind]}"
    assert raised.value.code == "result_unreadable"
    # The hint names a job's status, so only a job's own file is given it: a
    # file read by its path has no job to name.
    if refused.trusted_job_artifact:
        assert error_hint(raised.value) == error_hint(ResultError("any"))
    else:
        assert error_hint(raised.value) is None
    assert isinstance(raised.value.__cause__, ParserProcessError)
    assert raised.value.__cause__.code == "worker_error"


def test_a_read_with_no_input_file_is_refused_as_before_and_keeps_its_worker(
    state_no_sim, work_dir, fresh_parser
):
    """A job's log read whose log is gone is refused by the worker's own check,
    in the words the caller was told before, and the worker serves the next read."""
    services.load_raw_sync(source(write_raw(work_dir / "good.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    log = work_dir / "gone.log"
    refused = replace(
        source(work_dir / "gone.raw", state_no_sim), raw=None, log=log, trusted_job_artifact=True
    )
    with pytest.raises(ResultError, match="No parser input files are available") as raised:
        services.load_logs_sync(refused, state_no_sim)
    assert type(raised.value) is ResultError
    assert str(raised.value) == (
        f"Failed to parse result file {log}: FileNotFoundError: No parser input files are available"
    )
    assert raised.value.code == "result_unreadable"
    assert error_hint(raised.value) == error_hint(ResultError("any"))
    assert isinstance(raised.value.__cause__, ParserProcessError)
    assert raised.value.__cause__.code == "worker_error"
    assert _worker_pid(state_no_sim) == pid
    after = services.load_raw_sync(
        source(write_raw(work_dir / "after.raw", 5.0), state_no_sim), state_no_sim
    )
    assert after.get_wave("v(out)")[0] == 5
    assert _worker_pid(state_no_sim) == pid


def test_a_raw_under_a_file_is_told_as_the_platform_reports_it(
    state_no_sim, work_dir, fresh_parser
):
    """A RAW named under a file is told as its own stat reports it. Where that is
    not a missing file (POSIX says "not a directory") the tree ends, as before;
    only a missing input is kept."""
    services.load_raw_sync(source(write_raw(work_dir / "good.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    (work_dir / "notes.txt").write_text("not a folder")
    raw = work_dir / "notes.txt" / "x.raw"
    try:
        raw.stat()
    except OSError as error:
        stat_error = error
    else:
        pytest.fail("a path under a file has no stat")
    missing = isinstance(stat_error, FileNotFoundError)
    told = _TOLD["missing_raw"] if missing else f"{type(stat_error).__name__}: {stat_error}"
    refused = replace(source(raw, state_no_sim), trusted_job_artifact=True)
    with pytest.raises(ResultError, match="Failed to parse result file") as raised:
        services.load_raw_sync(refused, state_no_sim)
    assert str(raised.value) == f"Failed to parse result file {raw}: {told}"
    assert isinstance(raised.value.__cause__, ParserProcessError)
    assert raised.value.__cause__.code == "worker_error"
    assert (_worker_pid(state_no_sim) == pid) is missing


def _good_reads(state: SessionState, work_dir: Path) -> list[Any]:
    a = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    b = write_raw(work_dir / "b.raw", 5.0)
    return [services.load_raw_sync(source(path, state), state) for path in (a, b)]


@pytest.mark.parametrize("kind", ["missing_raw", "bad_header"])
def test_a_kept_refusal_leaves_its_worker_as_a_new_one(
    state_no_sim, config, tmp_path_factory, work_dir, fresh_parser, kind
):
    """A refused read, then good reads on the same worker, which
    equal a new worker's reads array for array; on Linux the worker holds the
    same files before and after the refusal."""
    first = _good_reads(state_no_sim, work_dir)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    before = _gate_fds(pid) if sys.platform == "linux" else None
    with pytest.raises(ResultError, match="Failed to parse result file"):
        services.load_raw_sync(_kept_refusal(kind, work_dir, state_no_sim), state_no_sim)
    assert _worker_pid(state_no_sim) == pid
    if before is not None:
        assert _gate_fds(pid) == before
    for path in work_dir.glob("*.raw"):
        os.utime(path)  # Read again by the worker, not from the stamp index.
    kept = _good_reads(state_no_sim, work_dir)
    assert _worker_pid(state_no_sim) == pid
    assert state_no_sim.results._warm.close()
    fresh = _session(config, tmp_path_factory, "fresh")
    new = _good_reads(fresh, fresh.config.working_dir)
    assert _worker_pid(fresh) not in (None, pid)
    for read in (first, kept):
        for one, other in zip(read, new, strict=True):
            assert one.get_trace_names() == other.get_trace_names()
            assert one.raw_params == other.raw_params
            for name in one.get_trace_names():
                np.testing.assert_array_equal(one.get_wave(name), other.get_wave(name))


@pytest.mark.parametrize("kind", ["missing_raw", "bad_header"])
@pytest.mark.parametrize("check", ["calls", "contained", "held"])
def test_a_kept_refusal_is_held_to_the_checks_a_read_is(
    state_no_sim, work_dir, monkeypatch, fresh_parser, kind, check
):
    """After a kept refusal the tree is retired as after a read: at its call
    budget, when another process runs in it, or once it has grown."""
    services.load_raw_sync(source(write_raw(work_dir / "good.raw"), state_no_sim), state_no_sim)
    tree = state_no_sim.results._warm._tree
    assert tree is not None
    pid = tree.worker_pid
    if check == "calls":
        monkeypatch.setattr(parser_process, "WARM_CALLS", tree.calls + 1)
    elif check == "contained":
        monkeypatch.setattr(parser_process.ParserTree, "contained", lambda tree: False)
    else:
        assert tree.baseline is not None
        monkeypatch.setattr(
            tree, "baseline", tree.baseline - parser_service.PROCESS_LIMITS.memory_bytes
        )
    with pytest.raises(ResultError, match="Failed to parse result file"):
        services.load_raw_sync(_kept_refusal(kind, work_dir, state_no_sim), state_no_sim)
    if check != "calls":  # The budget is held as the next call starts.
        monkeypatch.undo()
    after = services.load_raw_sync(
        source(write_raw(work_dir / "after.raw", 7.0), state_no_sim), state_no_sim
    )
    assert after.get_wave("v(out)")[0] == 7
    assert _worker_pid(state_no_sim) not in (None, pid)
    assert not process_running(pid)


def _kept_classes() -> list[type[BaseException]]:
    # The worker loads its decoders only for a read; load them all here.
    import ltspice_mcp.lib.parser_worker
    import ltspice_mcp.lib.raw_decode
    import ltspice_mcp.lib.trace_names  # noqa: F401

    found, todo = [], [BaseException]
    while todo:
        cls = todo.pop()
        todo.extend(cls.__subclasses__())
        if cls.__module__.startswith("ltspice_mcp.") and getattr(cls, "parser_keeps", 0) is True:
            found.append(cls)
    return found


def test_every_refusal_the_worker_keeps_is_a_code_its_tree_is_kept_for():
    """A class marked ``parser_keeps`` whose code the parent does not keep would
    retire the tree on every such refusal; a kept code no class raises keeps
    nothing."""
    codes = {getattr(cls, "parser_code", "worker_error") for cls in _kept_classes()}
    assert codes == parser_process._KEPT_REFUSALS


def test_a_request_the_worker_refuses_keeps_its_worker(tmp_path):
    if parser_refusal.REFUSAL is not None:
        pytest.skip(parser_refusal.REASON)
    parser = WarmParser(parser_service.PROCESS_LIMITS, tmp_path)
    try:
        pids = []
        for n in range(2):
            directory = tmp_path / f"call-{n}"
            directory.mkdir()
            with pytest.raises(ParserProcessError, match="Unsupported parser request shape") as refused:
                parser.call(
                    {"version": 2},
                    work_dir=directory,
                    deadline=time.monotonic() + LIVENESS_S,
                    cancel=None,
                )
            assert refused.value.code == "worker_error"
            assert "Unsupported parser request shape" in str(refused.value)
            assert parser._tree is not None
            pids.append(parser._tree.worker_pid)
        assert pids[0] == pids[1]
    finally:
        assert parser.close()


def test_a_fixture_refusal_keeps_its_worker(warm):
    pid = warm.call({}).worker_pid
    with pytest.raises(ParserProcessError, match="refused before reading"):
        warm.call({"mode": "refuse"})
    assert warm.call({}).worker_pid == pid


# What the call that ended its worker was told.
_ENDED = {
    "memory": "^MemoryError",
    "error": "broken",
    "unreadable": "Parser result is missing, oversized or invalid",
    "unclassified": "Parser result is missing, oversized or invalid",
}


@pytest.mark.parametrize(
    "ending", ["memory", "error", "unreadable", "unclassified", "deadline", "cancel"]
)
def test_a_call_that_ends_any_other_way_ends_its_worker(warm, parser_deadline_passed, ending):
    pid = warm.call({}).worker_pid
    if ending in ("memory", "error", "unreadable", "unclassified"):
        with pytest.raises(ParserProcessError, match=_ENDED[ending]) as failed:
            warm.call({"mode": ending})
        assert (
            failed.value.code
            == {
                "memory": "memory_limit",
                "error": "worker_error",
                "unreadable": "invalid_result",
                "unclassified": "invalid_result",
            }[ending]
        )
    else:
        cancel = threading.Event()
        directory = warm.directory()
        reader = _Reader("reader-a", lambda: warm.call({"mode": "gate"}, directory, cancel=cancel))
        reader.start()
        wait_until(_started(directory), what="the call to start in the worker")
        if ending == "deadline":
            parser_deadline_passed.set()
        else:
            cancel.set()
        reader.join(LIVENESS_S)
        parser_deadline_passed.clear()
        assert isinstance(reader.error, ParserProcessError)
        assert reader.error.code == ("deadline" if ending == "deadline" else "cancelled")
    assert not process_running(pid)
    assert warm.call({}).worker_pid not in (None, pid)


def test_a_worker_grown_past_its_first_reply_is_retired(tmp_path):
    """A worker that holds more than an eighth of its limit beyond what it held
    after its first reply is not as clean as a new one."""
    fixture = _fixture(tmp_path, _limits(512 * 1024 * 1024))
    try:
        pid = fixture.call({}).worker_pid
        assert fixture.call({"mode": "hold", "bytes": 1024}).worker_pid == pid
        assert fixture.pid == pid
        grown = fixture.call({"mode": "hold", "bytes": 96 * 1024 * 1024})
        assert grown.worker_pid == pid
        assert grown.metadata["value"] == pytest.approx(2 / 3)
        assert fixture.pid is None
        assert not process_running(pid)
        assert fixture.call({}).worker_pid not in (None, pid)
    finally:
        assert fixture.parser.close()


def test_a_cancelled_call_ends_its_worker(warm):
    pid = warm.call({}).worker_pid
    cancel = threading.Event()
    directory = warm.directory()
    reader = _Reader("reader-a", lambda: warm.call({"mode": "gate"}, directory, cancel=cancel))
    reader.start()
    wait_until(_started(directory), what="the call to start in the worker")
    cancel.set()
    reader.join(LIVENESS_S)
    assert isinstance(reader.error, ParserProcessError)
    assert (reader.error.code, reader.error.reaped) == ("cancelled", True)
    assert not process_running(pid)
    assert warm.call({}).worker_pid not in (None, pid)


# Shutdown, removed folders and unconfirmed closes.


def test_a_session_shutting_down_leaves_the_tree_to_the_others(
    state_no_sim, config, tmp_path_factory, work_dir, fresh_parser
):
    other = _session(config, tmp_path_factory, "other")
    services.load_raw_sync(source(write_raw(work_dir / "a.raw"), state_no_sim), state_no_sim)
    services.load_raw_sync(source(write_raw(other.config.working_dir / "b.raw"), other), other)
    pid = _worker_pid(state_no_sim)
    assert pid is not None
    assert state_no_sim.results.close_parser()
    assert process_running(pid)
    raw = services.load_raw_sync(
        source(write_raw(other.config.working_dir / "c.raw", 8.0), other), other
    )
    assert raw.get_wave("v(out)")[0] == 8
    assert _worker_pid(other) == pid
    assert other.results.close_parser()
    assert not process_running(pid)


def test_the_last_release_waits_for_the_call_in_flight(warm):
    warm.parser.use()
    first, gate, pid = _gated(warm)
    released = _Reader("releaser", warm.parser.release)
    released.start()
    wait_until(lambda: "releaser" in warm.lock.arrived, what="the release to reach the parser")
    assert process_running(pid)
    parser_file_in(gate, "release").write_text("", encoding="ascii")
    _joined([first, released], gate)
    assert first.error is None
    assert first.result.worker_pid == pid
    assert released.result is True
    assert not process_running(pid)


def test_a_removed_folder_does_not_stop_the_shared_tree(
    state_no_sim, config, tmp_path_factory, work_dir, fresh_parser
):
    other = _session(config, tmp_path_factory, "other")
    services.load_raw_sync(source(write_raw(work_dir / "a.raw"), state_no_sim), state_no_sim)
    pid = _worker_pid(state_no_sim)
    shutil.rmtree(state_no_sim.store.root)
    raw = services.load_raw_sync(
        source(write_raw(other.config.working_dir / "b.raw", 9.0), other), other
    )
    assert raw.get_wave("v(out)")[0] == 9
    assert _worker_pid(other) == pid
    folder = parser_process._FOLDER[0]
    warm = other.results._warm
    assert warm is not None
    if os.name == "nt":
        # Windows keeps a running process's current folder: close the tree first.
        assert warm.close()
        shutil.rmtree(folder)
    else:
        shutil.rmtree(folder)
        assert warm.close()
    again = services.load_raw_sync(
        source(write_raw(work_dir / "c.raw", 10.0), state_no_sim), state_no_sim
    )
    assert again.get_wave("v(out)")[0] == 10
    assert _worker_pid(state_no_sim) not in (None, pid)
    assert parser_process._FOLDER[0].is_dir()


def test_a_stray_process_ends_the_tree(warm):
    pid = warm.call({}).worker_pid
    if sys.platform == "darwin":
        # The macOS worker cannot start the stray: the call fails with an
        # error the worker does not keep its tree for, so the tree still ends.
        # The words are the operating system's refusal to start a process.
        with pytest.raises(ParserProcessError, match=r"\[Errno \d+\]") as caught:
            warm.call({"mode": "stray"})
        assert caught.value.code == "worker_error"
    else:
        warm.call({"mode": "stray"})
        (stray,) = (int(line) for line in (warm.home / "strays.txt").read_text().split())
        assert not process_running(stray)
    assert warm.pid is None
    assert not process_running(pid)
    assert warm.call({}).worker_pid not in (None, pid)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="the macOS worker cannot start a child process"
)
def test_a_stray_process_after_a_kept_refusal_ends_the_tree(warm):
    """A refusal is kept only while the tree holds nothing but its worker."""
    pid = warm.call({}).worker_pid
    with pytest.raises(ParserProcessError, match="refused before reading"):
        warm.call({"mode": "stray_refuse"})
    (stray,) = (int(line) for line in (warm.home / "strays.txt").read_text().split())
    assert warm.pid is None
    assert not process_running(pid)
    assert not process_running(stray)
    assert warm.call({}).worker_pid not in (None, pid)


def test_a_worker_that_cannot_report_its_memory_is_retired_and_told_once(warm, caplog):
    """A worker whose memory is unknown cannot be shown clean: its tree is
    retired after each call, and the log says so once."""
    pids = []
    with caplog.at_level(logging.WARNING, logger="ltspice_mcp.events"):
        for _ in range(2):
            reply = warm.call({"mode": "nomemory"})
            assert reply.metadata["value"] == pytest.approx(2 / 3)
            assert warm.pid is None
            assert not process_running(reply.worker_pid)
            pids.append(reply.worker_pid)
    assert pids[0] != pids[1]
    told = [
        {key: value for key, value in record.ltspice_event.items() if key != "ts"}
        for record in caplog.records
        if record.name == "ltspice_mcp.events"
        and getattr(record, "ltspice_event", {}).get("event") == "parser_memory_unknown"
    ]
    assert told == [{"event": "parser_memory_unknown", "worker_pid": pids[0]}]


@pytest.mark.parametrize("closing", ["failed_call", "retired"])
def test_an_unconfirmed_close_refuses_every_later_call(warm, monkeypatch, closing):
    """Whether the tree ended with a failed call or was retired, a close that
    is not confirmed refuses every later call, plain ones included."""
    close = parser_process.ParserTree.close

    def unconfirmed(tree):
        assert close(tree)
        return False

    pid = warm.call({}).worker_pid
    monkeypatch.setattr(parser_process.ParserTree, "close", unconfirmed)
    if closing == "failed_call":
        with pytest.raises(ParserProcessError, match="cleanup was not confirmed") as failed:
            warm.call({"mode": "error"})
        assert (failed.value.code, failed.value.reaped) == ("cleanup_failed", False)
    else:
        assert not warm.parser.close()
    assert not process_running(pid)
    for _ in range(2):
        with pytest.raises(ParserProcessError, match="cleanup was not confirmed") as refused:
            warm.call({})
        assert (refused.value.code, refused.value.reaped) == ("cleanup_failed", False)
        assert refused.value.worker_pid == pid
        assert warm.pid is None
    monkeypatch.undo()
    warm.parser._unconfirmed = False
