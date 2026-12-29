"""A stand-in for ``ltspice-mcp-bridge.exe`` that runs anywhere.

It speaks the bridge's stdio protocol for the calls the server makes, and
answers each the way LTspice 26.1.1 was recorded answering it
(``tests/fixtures/ltspice_bridge_recorded/ltspice26/conversation.json``;
``test_ltspice_bridge.py`` replays that recording against this program, so the
two cannot drift apart). The LTspice it stands in front of is a JSON file, the
world, named on its command line and read again for every request, so a test
changes what is running between two calls by rewriting it:

    {"windows": [{"pid": 1000, "version": "26.1.1", "designs": {"<path>": "<text>"},
                  "active": "<path>"}],
     "silent_on": "set_design_content"}

``active`` is the document in front in that window; left out, it is the last
one listed, which is the one LTspice had in front after opening them in turn.
A window opens a sheet that exists on disk, or one the world lists under
``files`` with the text it would then hold, and puts it in front; what the
world lists for it under ``said_on_opening`` is the reply's ``message``, as
LTspice was recorded naming the symbols of a sheet it did not find. It opens a
results file that exists on disk, or one the world lists under ``results``;
each one asked for is added to the window's ``shown``.

A sheet opened from disk loses what LTspice was recorded losing: of several
labels on one point all but the last, with every port line there, and each
part whose symbol the world lists under ``unfound``, the names LTspice finds
nowhere. Handing a window a text that places one of those ends it, as LTspice
was recorded ending: the window is gone from the world, and this program exits
with the request unanswered. (The recorded bridge stayed and never answered.)

A window's ``panes`` are the results files it has open, by path, the one in
front of the others first: that one is the results in front to the bridge,
whether or not a document is in front of it, as LTspice was recorded
answering. ``plot_in_front`` says it is in front of the documents too. Those
listed under ``tied`` were opened from their sheet (``tests/_ltspice_window.py``,
which stands in for the window's frame and keeps the same file). A sheet whose
text was replaced is listed under ``unsaved``: LTspice asks before closing one.

A window marked ``ended`` is the file an LTspice that was ended left
behind, naming a process id another program has taken since: the bridge
lists it like any other window and cannot attach to it, as LTspice 26.1.1's
was recorded doing. Every request this program is sent is written, one line
each, beside the world (``calls_of``).

``unreadable_after`` names ``open_design`` or ``set_design_content``: the bridge
refuses to give the text of a sheet that tool has just put in a window.
``rewrites`` is what a window makes of a sheet either puts there, other text for
some of its text.

``silent_on`` names a tool this program stops answering at, for the tests of a
bridge that hangs. As it stops it writes that tool's name beside the world
(``silence_of``), so a test can tell that every request before it was answered
and the session is now waiting on the one that never will be. A replaced
design is written back to the world.

A world's ``lingers`` names a port of this machine, for the tests of what goes
on while a bridge is still leaving: the program then does not exit when its
input closes, as the real one was recorded taking about a second to, but
connects there and exits once it has been sent a byte, which it sends back
(``tests/_ltspice_window.LeavingBridges``). One tool is
not the bridge's: ``where_am_i`` answers with the Windows desktop this program
runs on, for the tests of where the server starts it.

    python tests/fake_ltspice_bridge.py <world.json>
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path
from typing import Any

PORT = 50000
NO_LTSPICE = (
    "Could not start or attach an LTspice instance. "
    "Open an LTspice window, or use start_headless/attach."
)
NO_RESULTS_IN_FRONT = (
    "no active raw waveform window; supply a '.raw' file path or design file path"
)


def own_desktop() -> str:
    """The name of the desktop this program's windows would open on."""
    assert sys.platform == "win32"
    import ctypes
    from ctypes import wintypes

    user = ctypes.WinDLL("user32")
    kernel = ctypes.WinDLL("kernel32")
    user.GetThreadDesktop.restype = wintypes.HANDLE
    user.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    name = ctypes.create_unicode_buffer(256)
    desktop = user.GetThreadDesktop(kernel.GetCurrentThreadId())
    user.GetUserObjectInformationW(desktop, 2, name, ctypes.sizeof(name), None)
    return name.value


def calls_of(world: Path) -> Path:
    """Where this program, run against ``world``, writes each request it is sent."""
    return world.with_name(f"{world.stem}.calls")


def silence_of(world: Path) -> Path:
    """Where this program, run against ``world``, names the tool it has gone silent on."""
    return world.with_name(f"{world.stem}.silent")


def _kind(path: str) -> str:
    return "schematic" if path.lower().endswith(".asc") else "netlist"


def front_design(window: dict[str, Any]) -> str | None:
    """The document in front of a window's other documents, or None when it has none."""
    return window.get("active") or next(reversed(window["designs"]), None)


def in_front(window: dict[str, Any]) -> str | None:
    """The document a window has in front: none with a plot in front of it."""
    return None if window.get("plot_in_front") else front_design(window)


def _to_front(entry: dict[str, Any], results: str) -> None:
    """Put a results file's pane in front of the window's panes and documents."""
    panes = entry.setdefault("panes", [])
    if results in panes:
        panes.remove(results)
    panes.insert(0, results)
    entry["plot_in_front"] = True


def _symbol(line: str) -> str:
    """The symbol a ``SYMBOL`` line places, in one spelling: LTspice doubles a backslash."""
    return line.split()[1].replace("\\\\", "\\").casefold()


def _places(text: str, unfound: list[str]) -> bool:
    """Whether a sheet of ``text`` places one of the symbols ``unfound``."""
    names = {name.casefold() for name in unfound}
    return any(_symbol(line) in names for line in text.splitlines() if line.startswith("SYMBOL "))


def as_opened(text: str, unfound: list[str], cut: dict[str, list[str]] | None = None) -> str:
    """A sheet's text without what LTspice leaves out as it opens the file: a
    part whose symbol is ``unfound``, labels on a point that has a later one,
    and of each wire of ``cut`` all but the pieces it gives, since no symbol is
    read here to say where a part's pins are."""
    names = {name.casefold() for name in unfound}
    lines = text.splitlines(keepends=True)
    labels: dict[tuple[str, ...], list[int]] = {}
    for number, line in enumerate(lines):
        if line.startswith("FLAG "):
            labels.setdefault(tuple(line.split()[1:3]), []).append(number)
    kept: list[str] = []
    in_lost_part = False
    for number, line in enumerate(lines):
        word = line.split(" ", 1)[0]
        if word == "SYMBOL":
            in_lost_part = _symbol(line) in names
        elif word not in ("WINDOW", "SYMATTR"):
            in_lost_part = False
        on_point = labels.get(tuple(line.split()[1:3]), [])
        lost_label = word == "FLAG" and number != on_point[-1]
        lost_port = word == "IOPIN" and len(on_point) > 1
        if line.rstrip() in (cut or {}):
            kept += [f"{piece}\n" for piece in (cut or {})[line.rstrip()]]
        elif not (in_lost_part or lost_label or lost_port):
            kept.append(line)
    return "".join(kept)


def _rewritten(text: str, world: dict[str, Any]) -> str:
    """``text`` as a window of ``world`` then holds it (``rewrites``)."""
    for given, held in world.get("rewrites", {}).items():
        text = text.replace(given, held)
    return text


def _unreadable(entry: dict[str, Any], path: str, world: dict[str, Any], tool: str) -> None:
    """Have the bridge refuse the text of ``path``, which ``tool`` has just put in
    the window ``entry``, where ``world`` says so (``unreadable_after``)."""
    if world.get("unreadable_after") == tool:
        entry.setdefault("unreadable", []).append(path)


class _Refused(Exception):
    """A tool result marked as an error, carrying its text."""


class _NoBackend(Exception):
    """A JSON-RPC error: the request needed an LTspice and there is none."""


class Bridge:
    def __init__(self, world: Path) -> None:
        self._world = world
        self._attached: int | None = None
        self._was_attached = False
        self._committed = False

    def _load(self) -> dict[str, Any]:
        return json.loads(self._world.read_text(encoding="utf-8"))

    def lingers(self) -> int | None:
        """The port to wait at before exiting, where the world names one."""
        return self._load().get("lingers")

    def _windows(self) -> list[dict[str, Any]]:
        return self._load().get("windows", [])

    def _window(self) -> dict[str, Any]:
        """The window this session is attached to, or the newest if it has none yet."""
        windows = [window for window in self._windows() if not window.get("ended")]
        if self._attached is None and not self._was_attached and windows:
            self._attached = windows[-1]["pid"]
            self._was_attached = True
        for window in windows:
            if window["pid"] == self._attached:
                return window
        self._attached = None
        raise _NoBackend

    def _status(self) -> dict[str, Any]:
        try:
            self._window()
        except _NoBackend:
            state = "detached" if self._was_attached else "background"
        else:
            state = "gui-attached"
        return {
            "current": {
                "backendPid": self._attached or 0,
                "committed": self._committed,
                "state": state,
            },
            "instances": [
                {"mode": "gui", "pid": w["pid"], "port": PORT, "version": w["version"]}
                for w in self._windows()
            ],
        }

    def _attach(self, pid: int | None) -> dict[str, Any]:
        if any(window["pid"] == pid and window.get("ended") for window in self._windows()):
            # Nothing answers at its port, and the session is left with no LTspice.
            self._attached = None
            self._was_attached = True
            raise _Refused(json.dumps({"attachedPid": 0, "ok": False, "port": 0}, indent=2))
        if not any(window["pid"] == pid for window in self._windows()):
            raise _Refused(
                json.dumps({"error": "no live LTspice instance with that pid", "ok": False})
            )
        self._attached = pid
        self._was_attached = True
        # A session attached afresh has changed nothing in that window yet
        # (recorded: the last status after a re-attach says so).
        self._committed = False
        return {"attachedPid": pid, "ok": True, "port": PORT}

    def _design(self, path: str) -> tuple[dict[str, Any], str]:
        window = self._window()
        if path not in window["designs"]:
            raise _Refused("document not found")
        return window, window["designs"][path]

    def _in_window(self, change: Any) -> None:
        """Apply ``change`` to this session's window in the world, and keep it."""
        window = self._window()
        world = self._load()
        for entry in world["windows"]:
            if entry["pid"] == window["pid"]:
                change(entry, world)
        self._world.write_text(json.dumps(world), encoding="utf-8")

    def _open(self, path: str) -> dict[str, Any]:
        """Open a document: one the world lists under ``files``, or one on disk."""
        already = path in self._window()["designs"]

        def load(entry: dict[str, Any], world: dict[str, Any]) -> None:
            if path in world.get("files", {}):
                entry["designs"][path] = world["files"][path]
            elif Path(path).is_file():
                text = Path(path).read_bytes().decode("cp1252", "replace")
                unfound = world.get("unfound", [])
                opened = as_opened(text, unfound, world.get("cut"))
                entry["designs"][path] = _rewritten(opened, world)
                if _places(text, unfound):
                    entry.setdefault("without_parts", []).append(path)
            else:
                raise _Refused("file not found")
            _unreadable(entry, path, world, "open_design")
            entry["active"] = path
            entry["plot_in_front"] = False
            if Path(path).with_suffix(".raw").is_file():
                entry.setdefault("with_results", []).append(path)

        if not already:
            self._in_window(load)
        said = self._load().get("said_on_opening", {}).get(path)
        return {
            "already_open": "true" if already else "false",
            "path": path,
            "status": "ok",
            "type": _kind(path),
            **({} if said is None else {"message": said}),
        }

    def _bring_to_front(self, path: str | None) -> None:
        """Put an open document or results file in front; one that is not open is no one's."""

        def front(entry: dict[str, Any], _world: dict[str, Any]) -> None:
            if path in entry["designs"]:
                entry["active"] = path
                entry["plot_in_front"] = False
            elif path is not None and path in entry.get("panes", []):
                _to_front(entry, path)

        self._in_window(front)

    def _show_results(self, path: str) -> str:
        def show(entry: dict[str, Any], world: dict[str, Any]) -> None:
            if path not in world.get("results", []) and not Path(path).is_file():
                raise _Refused("file not found")
            entry.setdefault("shown", []).append(path)
            if path not in entry.get("panes", []):
                _to_front(entry, path)

        self._in_window(show)
        return path

    def _results_in_front(self) -> str:
        """The results whose plot is in front of the window's other plots."""
        panes = self._window().get("panes", [])
        if not panes:
            raise _Refused(NO_RESULTS_IN_FRONT)
        return panes[0]

    def _replace(self, path: str, text: str) -> dict[str, Any]:
        _window, held = self._design(path)
        if held == text:
            return {"status": "ok", "unchanged": "true"}
        world = self._load()
        if _places(text, world.get("unfound", [])):
            world["windows"] = [w for w in world["windows"] if w["pid"] != self._attached]
            self._world.write_text(json.dumps(world), encoding="utf-8")
            raise SystemExit(0)

        def replace(entry: dict[str, Any], world: dict[str, Any]) -> None:
            entry["designs"][path] = _rewritten(text, world)
            _unreadable(entry, path, world, "set_design_content")
            if path not in entry.setdefault("unsaved", []):
                entry["unsaved"].append(path)
            if path in entry.get("without_parts", []):
                entry["without_parts"].remove(path)

        self._in_window(replace)
        self._committed = True
        return {"message": "", "status": "ok", "unchanged": "false"}

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._load().get("silent_on") == name:
            # Never answers, as a bridge that has stopped: the caller's deadline ends it.
            silence_of(self._world).write_text(name, encoding="utf-8")
            threading.Event().wait()
        if name == "where_am_i":
            return {"desktop": own_desktop()}
        if name == "status":
            return self._status()
        if name == "attach":
            return self._attach(arguments.get("pid"))
        if name == "list_open_designs":
            return {"paths": "\n".join(self._window()["designs"])}
        if name == "get_active_design_path":
            front = in_front(self._window())
            if front is None:
                # A window with no document has none in front, and nor has
                # one with a plot in front: the recording has that, and not
                # the bridge's wording, which the client does not read (a
                # refusal and an empty path are alike to it).
                raise _Refused("document not found")
            return {"path": front, "type": _kind(front)}
        if name == "get_raw_info":
            if "path" not in arguments:
                return {"path": self._results_in_front()}
            return {"path": self._show_results(arguments["path"])}
        if name == "open_design":
            return self._open(arguments["path"])
        if name == "bring_to_front":
            self._bring_to_front(arguments.get("path"))
            return {"status": "ok"}
        if name == "get_design_content":
            window, text = self._design(arguments["path"])
            if arguments["path"] in window.get("unreadable", []):
                raise _Refused("the document is busy")
            return {"path": arguments["path"], "text": text}
        if name == "set_design_content":
            return self._replace(arguments["path"], arguments["text"])
        raise _Refused(f"unknown tool {name}")


def _linger(port: int) -> None:
    with socket.create_connection(("127.0.0.1", port)) as gate:
        if released := gate.recv(1):
            gate.sendall(released)


def main() -> int:
    world = Path(sys.argv[1])
    bridge = Bridge(world)
    # Read now: once its input is closed, a test may be rewriting the world.
    lingers = bridge.lingers()
    for line in sys.stdin.buffer:
        request = json.loads(line)
        with calls_of(world).open("ab") as calls:
            calls.write(line.rstrip(b"\r\n") + b"\n")
        if "id" not in request:
            continue
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": request["id"]}
        if request["method"] == "initialize":
            reply["result"] = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ltspice-bridge", "version": "1.0"},
            }
        else:
            params = request.get("params", {})
            try:
                value = bridge.call(params.get("name", ""), params.get("arguments", {}))
                reply["result"] = {"content": [{"type": "text", "text": json.dumps(value)}]}
            except _Refused as refusal:
                reply["result"] = {
                    "content": [{"type": "text", "text": str(refusal)}],
                    "isError": True,
                }
            except _NoBackend:
                reply["error"] = {"code": -32001, "message": NO_LTSPICE}
        sys.stdout.buffer.write(json.dumps(reply).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    if lingers is not None:
        _linger(lingers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
