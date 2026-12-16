"""Each operation answers one question the same way at the MCP tool and in the
Python API.

``docs/design/python_api.md``, section 1: the Python API returns an
operation's whole answer, and the MCP tool presents it. The presentation rules
listed there are the only ways the two may differ; anything else is a fault.

Every case below is sent twice from the same starting state, each time in a
working folder of its own: once as a client sends a tool call, through the
server's own dispatch (``server.call_tool``), and once through a real
``ltspice_mcp.api.Api``. :func:`as_the_api_answers` turns the tool's reply into
the answer the Python API should give by the presentation rules and no other,
and the two are compared whole, after the ids, times and folders that differ
between any two runs are replaced as ``tests/test_page_readers_unchanged.py``
replaces them.

A difference the rules do not explain is listed in :data:`KNOWN_DIFFERENCES`
with what each side answers. A difference that is not listed fails with the
field's path and both values, and a listed one that is gone fails until its
entry is removed, so the list only shrinks.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api, ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import python_route_text, reply_error_code
from ltspice_mcp.lib import recent
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.pointers import POINTERS
from ltspice_mcp.lib.presenter import resolve_pointer
from ltspice_mcp.state import SessionState
from tests._asc_ops import DIVIDER_OPS, sha_of
from tests._schematic_fixtures import SUITE_LIBRARY_DIR
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    FakeSim,
    await_until,
    copied_sheet,
    dispatch,
    fake_simulator,
    job_that_ran,
    make_experiment_job,
    patch_stub_bootstrap,
    read_page_entry,
    recorded_fixture_simulator,
    replaying_simulator,
    stage_recorded_fixture,
)
from tests.test_edit_schematic import _UNTIDY_OPS, _many_labeled_ops
from tests.test_page_readers_unchanged import _Normal
from tests.test_refusal_at_both_entries import _without_reminder

OPERATIONS = (
    "run_experiments",
    "jobs",
    "analyze_results",
    "inspect",
    "edit_schematic",
    "verify_circuit",
)

# ---------------------------------------------------------------------------
# The rules of presentation (python_api.md, section 1)
# ---------------------------------------------------------------------------


@dataclass
class Reply:
    """What the MCP tool sent for one call: its ``structuredContent``, whether
    it set ``isError``, and the pages a cut list was read on with."""

    data: dict[str, Any]
    is_error: bool
    #: Each cut list's entries after the ones the reply holds, read with the
    #: page call the reply names, by the pointer of the object that holds the
    #: ``cut`` and the list's pointer within it.
    rest: dict[tuple[str, str], list[Any]] = field(default_factory=dict)
    #: The replies of the calls the same session answered before this one.
    earlier: list[dict[str, Any]] = field(default_factory=list)


def lists_read_to_the_end(reply: Reply) -> dict[str, Any]:
    """§1: "A result is complete: no list is cut and no page is stored (§5)."

    Each list the reply cut gets the entries the page call read after it; the
    ``cut`` and ``stored_answer`` that said where they were go, and the
    ``returned`` of the page object that holds the list counts them all, as
    §5 says: "The rows come in the same page object as on MCP, with
    ``returned == total`` and no ``cut``, since there is no further page."
    An ``edit_schematic`` view is read on the same way: "``edit_schematic``
    applies the batch once and returns its views whole."
    """
    data = copy.deepcopy(reply.data)
    for (holder, pointer), rest in reply.rest.items():
        node = resolve_pointer(data, holder)
        resolve_pointer(node, pointer).extend(rest)
        page = resolve_pointer(node, pointer.rsplit("/", 1)[0] or "")
        if isinstance(page, dict) and ("returned" in page or "total" in page):
            page["returned"] = len(resolve_pointer(node, pointer))
    for holder in {holder for holder, _pointer in reply.rest}:
        node = resolve_pointer(data, holder)
        for said in _SAID_OF_A_CUT:
            node.pop(said, None)
    return data


#: What a reply says of a list it cut: where its entries are (``cut``,
#: ``stored_answer``) or, for an ``edit_schematic`` view, that it has more
#: and the cursor that reads them.
_SAID_OF_A_CUT = ("cut", "stored_answer", "next_cursor", "truncated", "primary_truncated")


def without_the_guide_reminder(data: dict[str, Any]) -> dict[str, Any]:
    """§1: "The guide reminder, the text block and an inline image are MCP's."

    The reminder closes a reply's ``hint``; a hint that held nothing else goes.
    The text block and an image are not ``structuredContent`` and are never
    compared."""
    return _without_reminder(data)


def standing_notes_in_full(data: dict[str, Any], earlier: list[dict[str, Any]]) -> dict[str, Any]:
    """§1: "A standing note is sent in full to Python."

    A note the session sent in full before is sent by its code and
    ``said_before`` (or ``hint_said_before`` in place of a failure's hint);
    it is the note as an earlier reply of the session sent it whole. The
    sentence the reply says once to explain the short forms goes with them."""
    whole = [
        (place, node)
        for reply in earlier
        for place, node in _objects(reply, "")
        if "said_before" not in node
    ]

    def sent_whole(
        short: dict[str, Any], place: str, said: str, kept: str | None
    ) -> dict[str, Any]:
        named = {key: value for key, value in short.items() if key != said}
        for where, node in whole:
            if where == place and all(node.get(key) == value for key, value in named.items()):
                if kept is None:
                    return copy.deepcopy(node)
                return {**named, kept: node[kept]}
        raise AssertionError(f"no earlier reply sent {short} at {place} in full")

    def full(value: Any, place: str) -> Any:
        if isinstance(value, dict):
            if "said_before" in value:
                return sent_whole(value, place, "said_before", None)
            if "hint_said_before" in value:
                return sent_whole(value, place, "hint_said_before", "hint")
            return {key: full(item, f"{place}/{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [full(item, f"{place}/*") for item in value]
        return value

    data = full(data, "")
    return _without_sentence(data, POINTERS["notes_said_before"].text())


def _objects(value: Any, place: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each object in ``value``, with its place: its pointer, each list index
    written ``*``."""
    if isinstance(value, dict):
        yield place, value
        for key, item in value.items():
            yield from _objects(item, f"{place}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _objects(item, f"{place}/*")


def _without_sentence(data: dict[str, Any], sentence: str) -> dict[str, Any]:
    """``data`` with ``sentence`` taken out of its ``hint``; a hint that held
    nothing else goes."""
    hint = data.get("hint")
    if isinstance(hint, str) and sentence in hint:
        rest = hint.replace(sentence, "").strip()
        if rest:
            data["hint"] = rest
        else:
            del data["hint"]
    return data


def without_the_snippet_route(data: Any, state: SessionState) -> Any:
    """§1: "The sentence that names where a Python snippet runs is MCP's."

    Taken off wherever the reply says it, after the text it follows."""
    route = " " + python_route_text(state.tool_dispatch)
    if isinstance(data, dict):
        return {key: without_the_snippet_route(value, state) for key, value in data.items()}
    if isinstance(data, list):
        return [without_the_snippet_route(value, state) for value in data]
    if isinstance(data, str) and route in data:
        return data.replace(route, "")
    return data


#: The warning the Python API gives for each control it drops. §7 says only
#: that it "lists each dropped field in the result's ``warnings``"; the
#: wording, and that they follow the answer's own warnings in the order the
#: call names them, is pinned here.
_DROPPED = {
    "budget": "budget: budget ignored: it is MCP's presentation cap, and the Python API "
    "returns complete results",
    "wait_s": "execution.wait_s: execution.wait_s ignored: it is MCP's response dwell, "
    "and the Python API blocks until the job is done (wait=False for a receipt, or "
    "api.wait(job_id))",
}


def with_dropped_controls_warned(
    data: dict[str, Any], arguments: dict[str, Any]
) -> dict[str, Any]:
    """§1: "``budget`` and ``execution.wait_s`` are dropped, each with a warning (§7)."

    §7: automatic mode "lists each dropped field in the result's ``warnings``"."""
    dropped = []
    for key, value in arguments.items():
        if key == "budget":
            dropped.append(_DROPPED["budget"])
        elif key == "execution" and "wait_s" in value:
            dropped.append(_DROPPED["wait_s"])
    if dropped:
        data["warnings"] = [*data.get("warnings", []), *dropped]
    return data


def as_refused(data: dict[str, Any]) -> dict[str, Any]:
    """§1: "Calls are synchronous, and call-level errors raise exceptions."

    A reply that sets ``isError`` is the ``ApiCallError`` the Python API
    raises, compared by its class, code, message, hint and payload. §5: "A
    validation failure raises ``ApiValidationError`` (an ``ApiCallError`` and
    a ``ValueError``, code ``invalid_arguments``)"; §6 names
    ``ApiInternalError`` for ``internal_error``."""
    error = data["error"]
    code = reply_error_code(data)
    return {
        "raises": _REFUSAL_CLASSES.get(code or "", "ApiCallError"),
        "code": code,
        "message": error if isinstance(error, str) else error["message"],
        "hint": data.get("hint") or None,
        "payload": data,
    }


def as_the_api_answers(
    reply: Reply, arguments: dict[str, Any], state: SessionState
) -> dict[str, Any]:
    """The answer the Python API should give to the call the tool answered
    with ``reply``: the reply with each presentation rule of
    ``python_api.md`` section 1 applied, and nothing else changed."""
    data = lists_read_to_the_end(reply)
    data = without_the_guide_reminder(data)
    data = standing_notes_in_full(data, reply.earlier)
    data = without_the_snippet_route(data, state)
    if reply.is_error:
        return as_refused(data)
    return with_dropped_controls_warned(data, arguments)


#: The class of the refusal of each code that has one of its own.
_REFUSAL_CLASSES = {
    "invalid_arguments": "ApiValidationError",
    "internal_error": "ApiInternalError",
}


def as_answered(exc: ApiCallError) -> dict[str, Any]:
    """The refusal the Python API raised, in the shape :func:`as_refused` gives."""
    return {
        "raises": type(exc).__name__,
        "code": exc.code,
        "message": str(exc),
        "hint": exc.hint,
        "payload": json.loads(json.dumps(exc.payload)),
    }


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def differences(mcp: Any, api: Any, where: str = "") -> Iterator[tuple[str, Any, Any]]:
    """Each place ``mcp`` and ``api`` differ: its JSON Pointer and both values.
    A key one side lacks reads as ``<absent>``."""
    if isinstance(mcp, dict) and isinstance(api, dict):
        for key in sorted(mcp.keys() | api.keys()):
            yield from differences(mcp.get(key, ABSENT), api.get(key, ABSENT), f"{where}/{key}")
    elif isinstance(mcp, list) and isinstance(api, list):
        for index in range(max(len(mcp), len(api))):
            yield from differences(
                mcp[index] if index < len(mcp) else ABSENT,
                api[index] if index < len(api) else ABSENT,
                f"{where}/{index}",
            )
    elif mcp != api or type(mcp) is not type(api):
        yield where or "/", mcp, api


ABSENT = "<absent>"


def normal(value: Any, folder: Path, state: SessionState) -> Any:
    """``value`` with the folders, ids and times that differ between two runs
    replaced, as the reply records of ``tests/test_page_readers_unchanged.py``
    replace them."""
    places = {}
    for path, name in (
        (state.store.root, "<store>"),
        (folder, "<work>"),
        (folder.parent, "<side>"),
    ):
        places[str(path)] = name
        places[path.as_posix()] = name
    return _RunNormal(places).value(value)


class _RunNormal(_Normal):
    """``_Normal``, with the id an ``edit_schematic`` build mints numbered
    too, and how long a case has been running replaced, as a time is."""

    def text(self, text: str) -> str:
        text = _BUILD_ID.sub(self._id, super().text(text))
        return _RUNNING_FOR.sub("running for <elapsed>", text)

    def value(self, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("running_s"), int | float):
            value = {**value, "running_s": "<elapsed>"}
        return super().value(value)


_BUILD_ID = re.compile(r"build_\d{10}_[0-9a-f]{8}")
_RUNNING_FOR = re.compile(r"running for \d+s")


# ---------------------------------------------------------------------------
# The two doors
# ---------------------------------------------------------------------------


@dataclass
class Side:
    """One door's working folder and the session that answers in it."""

    folder: Path
    state: SessionState
    #: Finishes each run a held simulator was handed (:func:`_held`).
    held: list[Callable[[], None]] = field(default_factory=list)


ReadOn = Callable[[dict[str, str], dict[str, Any], str], dict[str, Any]]


def _views_read_on(
    cursors: dict[str, str], arguments: dict[str, Any], sha256: str
) -> dict[str, Any]:
    """The plain page call: the same sheet, no ops, the views' cursors."""
    return {
        "path": arguments["path"],
        "ops": [],
        "expected_sha256": sha256,
        "view_cursors": cursors,
        "view_limit": arguments.get("view_limit", 100),
    }


class ToolDoor:
    """The MCP tool, called as a client calls it: through the server's own
    dispatch, each list a reply cut read on with the page call it names."""

    def __init__(self, side: Side) -> None:
        self.side = side
        self.replies: list[dict[str, Any]] = []
        #: Whether the last answer's reply cut a list.
        self.cut = False
        #: The call that reads an ``edit_schematic`` view on, given the
        #: cursors of the views still cut, the answer's arguments and sheet.
        self.read_on: ReadOn = _views_read_on

    async def earlier(
        self, operation: str, arguments: dict[str, Any], *, at_once: bool
    ) -> dict[str, Any]:
        """A call that sets up the case, its reply as sent; a submission
        returns its receipt ``at_once`` instead of when the job is done."""
        if at_once:
            arguments = {**arguments, "execution": {**arguments.get("execution", {}), "wait_s": 0}}
        result = await dispatch(self.side.state, operation, arguments)
        assert result.structured_content is not None and not result.is_error, result.content
        self.replies.append(dict(result.structured_content))
        return dict(result.structured_content)

    async def answer(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await dispatch(self.side.state, operation, copy.deepcopy(arguments))
        assert result.structured_content is not None, result.content
        reply = Reply(
            dict(result.structured_content), bool(result.is_error), earlier=list(self.replies)
        )
        for holder, node in _holders_of_cuts(reply.data, ""):
            for pointer, held in node["cut"].items():
                rest: list[Any] = []
                cursor = held.get("next")
                while cursor is not None:
                    page = await read_page_entry(self.side.state, cursor)
                    rest.extend(resolve_pointer(page, pointer))
                    cursor = page["cut"][pointer].get("next")
                reply.rest[(holder, pointer)] = rest
        if operation == "edit_schematic" and not reply.is_error:
            await self._view_pages(reply, arguments)
        self.cut = bool(reply.rest)
        return as_the_api_answers(reply, arguments, self.side.state)

    async def _view_pages(self, reply: Reply, arguments: dict[str, Any]) -> None:
        """Every cut ``edit_schematic`` view read on to its end, with the call
        :attr:`read_on` makes of the cursors the views name."""
        views = {f"/views/{name}": name for name in reply.data.get("views", {})}
        views["/wiring/label_only_pins"] = "label_only_pins"
        rest: dict[str, list[Any]] = {holder: [] for holder in views}
        data = reply.data
        while True:
            cursors = {}
            for holder, name in views.items():
                node = resolve_pointer(data, holder, default=None)
                if isinstance(node, dict) and node.get("next_cursor") is not None:
                    cursors[name] = node["next_cursor"]
            if not cursors:
                break
            result = await dispatch(
                self.side.state,
                "edit_schematic",
                self.read_on(cursors, arguments, reply.data["sha256"]),
            )
            assert result.structured_content is not None and not result.is_error, result
            data = result.structured_content
            for holder, name in views.items():
                if name in cursors:
                    rest[holder].extend(resolve_pointer(data, holder).get("items", []))
        for holder, items in rest.items():
            if items:
                reply.rest[(holder, "/items")] = items

    async def close(self) -> None:
        return None


def _holders_of_cuts(node: Any, where: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each object of a reply that carries a ``cut``, with its pointer."""
    if isinstance(node, dict):
        if isinstance(node.get("cut"), dict):
            yield where, node
        for key, value in node.items():
            if key != "cut":
                yield from _holders_of_cuts(value, f"{where}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _holders_of_cuts(value, f"{where}/{index}")


class PythonDoor:
    """A real ``Api`` over the side's session, called as a caller calls it."""

    def __init__(self, side: Side, monkeypatch: pytest.MonkeyPatch) -> None:
        self.side = side
        patch_stub_bootstrap(monkeypatch, side.state)
        self.api: Api | None = None

    async def _api(self) -> Api:
        if self.api is None:
            self.api = await asyncio.to_thread(Api, working_dir=self.side.folder)
        return self.api

    async def earlier(
        self, operation: str, arguments: dict[str, Any], *, at_once: bool
    ) -> dict[str, Any]:
        """A call that sets up the case; a submission returns its receipt
        ``at_once`` instead of when the job is done."""
        method = getattr(await self._api(), operation)
        extra = {"wait": False} if at_once else {}
        return dict(await asyncio.to_thread(method, **arguments, **extra))

    async def answer(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """The call's result as sent, or the refusal it raised."""
        method = getattr(await self._api(), operation)
        try:
            answer = await asyncio.to_thread(method, **copy.deepcopy(arguments))
        except ApiCallError as exc:
            return as_answered(exc)
        return json.loads(json.dumps(answer))

    async def close(self) -> None:
        if self.api is not None:
            await asyncio.to_thread(self.api.close)


# ---------------------------------------------------------------------------
# The cases
# ---------------------------------------------------------------------------

Prepare = Callable[[Side, pytest.MonkeyPatch], None]
Earlier = Callable[[Side], tuple[str, dict[str, Any]]]
Arguments = Callable[[Side, dict[str, Any]], dict[str, Any]]
#: What each door's answer must hold, beyond being the other door's.
Expect = Callable[[dict[str, Any]], None]


def _nothing(_side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    return None


def _anything(_answer: dict[str, Any]) -> None:
    return None


@dataclass(frozen=True)
class Case:
    """One question: the files and jobs it starts from (``prepare``), an
    earlier call through the same door whose answer it uses (``earlier``),
    and its arguments, given the side and that answer."""

    operation: str
    name: str
    arguments: Arguments
    prepare: Prepare = _nothing
    earlier: Earlier | None = None
    #: Whether the earlier call submits to a simulator that holds its runs
    #: (:func:`_held`): it then returns once they started, not when they end.
    held: bool = False
    simulator: bool = False
    needs_ngspice: bool = False
    #: Whether the tool's reply cuts a list, which the case is there to show.
    cut: bool = False
    #: The call that reads a cut ``edit_schematic`` view on.
    read_on: ReadOn = _views_read_on
    #: Checked on each door's answer, so two doors that refuse alike do not
    #: pass a case that asks for an answer.
    expect: Expect = _anything

    @property
    def id(self) -> str:
        return f"{self.operation}:{self.name}"


RC_DECK = "* rc\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n"
#: A deck LTspice 26 refuses before it runs: a ``.meas`` named for the
#: constant ``pi`` (lint rule ``meas-name-ltspice``).
MEAS_PI_DECK = RC_DECK.replace(".end", ".meas tran pi max V(out)\n.end")


def _deck(side: Side, name: str = "rc.cir", text: str = RC_DECK) -> str:
    path = side.folder / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _then(*steps: Prepare) -> Prepare:
    def prepare(side: Side, monkeypatch: pytest.MonkeyPatch) -> None:
        for step in steps:
            step(side, monkeypatch)

    return prepare


def _rc(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    _deck(side)


def _meas_pi(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    _deck(side, text=MEAS_PI_DECK)


def _recorded_run(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorded LTspice run ``ltspice_tran_rc.raw`` and its log."""
    stage_recorded_fixture(side.folder, "ltspice_tran_rc")


def _notes(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A netlist in a file whose suffix no circuit has."""
    (side.folder / "notes.txt").write_text("R1 a 0 1k\n", encoding="utf-8")


def _replaying(side: Side, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded_fixture_simulator(monkeypatch)


def _held(side: Side, monkeypatch: pytest.MonkeyPatch) -> None:
    """A simulator whose runs come back only when the case is answered, or
    when the server kills them, as a killed simulator exits."""
    fake_simulator(monkeypatch, delay_s=None, held=side.held)

    async def exits(_runner: ExperimentRunner, _token: str) -> None:
        while side.held:
            side.held.pop()()

    monkeypatch.setattr(ExperimentRunner, "_kill_case", exits)


def _one_run_fails(side: Side, monkeypatch: pytest.MonkeyPatch) -> None:
    """Circuit ``good`` leaves the recorded run; circuit ``bad`` a run whose
    log says the simulator stopped on an error, with no results."""
    bad = side.folder / "recordings" / "bad.raw"
    bad.parent.mkdir()
    bad.write_bytes(b"")
    bad.with_suffix(".log").write_text(
        "Error: unknown subcircuit called in: xu1\n", encoding="utf-8"
    )
    replaying_simulator(
        monkeypatch,
        None,
        None,
        by_circuit={"good": FIXTURES_DIR / "ltspice_tran_rc.raw", "bad": bad},
    )


def _job(job_id: str, count: int = 1, raw: bool = True) -> Prepare:
    """A finished job ``job_id`` of ``count`` runs, each over the recorded
    run when ``raw``."""

    def prepare(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
        staged = stage_recorded_fixture(side.folder, "ltspice_tran_rc") if raw else None
        make_experiment_job(side.state, job_id=job_id, count=count, raw=staged)

    return prepare


def _recent_circuits(count: int) -> Prepare:
    def prepare(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
        for index in range(count):
            circuit = side.folder / f"c{index:02d}.cir"
            circuit.write_text(RC_DECK, encoding="utf-8")
            recent.touch(circuit)

    return prepare


def _ran_the_sheet(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A finished job ``placed`` that ran the sheet ``amp.asc``."""
    job_that_ran(side.state, copied_sheet(side.folder), side.folder)


def _sheet(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    copied_sheet(side.folder)


def _missing_model(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A deck whose diode names a model nothing defines (lint rule
    ``model-missing``, which stops a run)."""
    (side.folder / "nomodel.cir").write_text(
        "* nomodel\nV1 a 0 1\nR1 a b 1k\nD1 b 0 NOSUCH\n.op\n.end\n", encoding="utf-8"
    )


def _stopped_by_missing_model(answer: dict[str, Any]) -> None:
    """The answer names the preflight's error finding, the lint rule a run
    stops on, at the diode's card."""
    errors = [
        (finding["rule_id"], finding["at"].get("line"))
        for finding in answer.get("findings", ())
        if finding["severity"] == "error"
    ]
    assert errors == [("model_missing", 4)], answer
    assert "preflight" in answer["checks_run"], answer


def _many_resistors(count: int, name: str = "ohms.cir") -> Prepare:
    def prepare(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
        cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(count))
        (side.folder / name).write_bytes(f"* ohms\n{cards}.end\n".encode())

    return prepare


def _run(side: Side, request_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "circuits": [{"path": str(side.folder / "rc.cir"), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        **extra,
    }


def _submitted(side: Side) -> tuple[str, dict[str, Any]]:
    return "run_experiments", _run(side, "held")


def _two_circuits(side: Side) -> tuple[str, dict[str, Any]]:
    """A run of circuits ``good`` and ``bad`` (:func:`_one_run_fails`)."""
    return "run_experiments", {
        "request_id": "two",
        "circuits": [
            {"path": _deck(side, "good.cir"), "id": "good"},
            {"path": _deck(side, "bad.cir"), "id": "bad"},
        ],
        "execution": {"wait_s": LIVENESS_S},
    }


def _sweep(count: int) -> list[dict[str, Any]]:
    return [{"kind": "assign", "assign": {"R1": [f"{k}k" for k in range(1, count + 1)]}}]


_VALUE_AT = {"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}
# The edit_schematic cases send calls the tests of edit_schematic already send,
# on the same sheets, so the sheet edit record holds each of them
# (tests/sheet_edit_record.py compares a call by what it is, not by its test).
_SET_R1 = [{"op": "set_component_value", "reference": "R1", "value": "2k"}]
_SET_R999 = [{"op": "set_component_value", "reference": "R999", "value": "1k"}]
_ADD_R5 = [{"op": "add_component", "reference": "R5", "symbol": "res", "x": 1100, "y": 300}]


def _draft(side: Side, _monkeypatch: pytest.MonkeyPatch) -> None:
    """The sheet the ``asc_state`` fixture starts from."""
    shutil.copy(FIXTURES_DIR / "Draft1.asc", side.folder / "Draft1.asc")


def _draft_edit(side: Side, ops: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    sheet = side.folder / "Draft1.asc"
    return {"path": "Draft1.asc", "expected_sha256": sha_of(sheet), "ops": ops, **extra}


def _untidy(side: Side) -> tuple[str, dict[str, Any]]:
    """The untidy sheet of ``test_an_edit_reports_what_it_introduced_and_counts_the_rest``."""
    return "edit_schematic", {"path": "untidy-add.asc", "base": "blank", "ops": _UNTIDY_OPS}


def _pages_read_on(
    cursors: dict[str, str], arguments: dict[str, Any], sha256: str
) -> dict[str, Any]:
    """The page call of ``test_view_pagination_cursor_resumption``: a dry
    run that moves each part to where it is, so the paged lists stay the same."""
    return {
        "path": arguments["path"],
        "expected_sha256": sha256,
        "dry_run": True,
        "return_views": ["pin_legend"],
        "view_limit": 2,
        "view_cursors": cursors,
        "ops": [
            {"op": "move_component", "reference": f"R{i}", "x": 200 + 200 * i, "y": 300}
            for i in range(5)
        ],
    }


CASES: tuple[Case, ...] = (
    # -- run_experiments ----------------------------------------------------
    Case(
        "run_experiments",
        "plain",
        lambda side, _: _run(side, "plain"),
        _then(_rc, _replaying),
        simulator=True,
    ),
    Case(
        "run_experiments",
        "many runs, cut",
        lambda side, _: _run(side, "many", budget=1000, variations=_sweep(12)),
        _then(_rc, _replaying),
        simulator=True,
        cut=True,
    ),
    Case(
        "run_experiments",
        "one run of two fails",
        lambda side, _: _two_circuits(side)[1],
        _one_run_fails,
        simulator=True,
    ),
    Case(
        "run_experiments",
        "lint finding, warned",
        lambda side, _: _run(side, "lint", lint="warn"),
        _then(_meas_pi, _replaying),
        simulator=True,
    ),
    Case(
        "run_experiments",
        "lint finding, blocked",
        lambda side, _: _run(side, "blocked"),
        _then(_meas_pi, _replaying),
        simulator=True,
    ),
    Case(
        "run_experiments", "refused argument", lambda side, _: {"request_id": "x", "circuits": []}
    ),
    Case(
        "run_experiments",
        "missing circuit",
        lambda side, _: {
            "request_id": "missing",
            "circuits": [{"path": str(side.folder / "absent.cir")}],
        },
        simulator=True,
    ),
    Case(
        "run_experiments",
        "path outside the sandbox",
        lambda side, _: {
            "request_id": "outside",
            "circuits": [{"path": str(side.folder.parent / "outside.cir")}],
        },
        simulator=True,
    ),
    Case(
        "run_experiments",
        "ngspice run",
        lambda side, _: {
            **_run(side, "ng"),
            "execution": {"simulator": "ngspice", "wait_s": LIVENESS_S},
        },
        _rc,
        needs_ngspice=True,
    ),
    # -- jobs ------------------------------------------------------------------
    Case(
        "jobs",
        "status",
        lambda side, _: {"action": "status", "job_id": "exp_one"},
        _job("exp_one"),
    ),
    Case(
        "jobs",
        "status of a job with a failed run",
        lambda side, receipt: {"action": "status", "job_id": receipt["job_id"]},
        _one_run_fails,
        earlier=_two_circuits,
        simulator=True,
    ),
    Case(
        "jobs",
        "runs, cut",
        lambda side, _: {"action": "runs", "job_id": "exp_many", "budget": 1000},
        _job("exp_many", count=40, raw=False),
        cut=True,
    ),
    Case(
        "jobs",
        "runs of a job with a failed run",
        lambda side, receipt: {"action": "runs", "job_id": receipt["job_id"]},
        _one_run_fails,
        earlier=_two_circuits,
        simulator=True,
    ),
    Case("jobs", "list", lambda side, _: {"action": "list"}, _recent_circuits(2)),
    Case(
        "jobs",
        "list, cut",
        lambda side, _: {"action": "list", "budget": 1000},
        _recent_circuits(40),
        cut=True,
    ),
    Case(
        "jobs",
        "wait that ends before the job",
        # timing: the job is held until the case ends, so the wait always ends first
        lambda side, receipt: {"action": "wait", "job_id": receipt["job_id"], "wait_s": 0.2},
        _then(_rc, _held),
        earlier=_submitted,
        held=True,
        simulator=True,
    ),
    Case(
        "jobs",
        "wait after a run with a lint finding",
        lambda side, receipt: {
            "action": "wait",
            "job_id": receipt["job_id"],
            "wait_s": LIVENESS_S,
        },
        _then(_meas_pi, _replaying),
        earlier=lambda side: ("run_experiments", _run(side, "lint", lint="warn")),
        simulator=True,
    ),
    Case(
        "jobs",
        "cancel",
        lambda side, receipt: {
            "action": "cancel",
            "job_id": receipt["job_id"],
            "control_token": receipt["control_token"],
        },
        _then(_rc, _held),
        earlier=_submitted,
        held=True,
        simulator=True,
    ),
    Case(
        "jobs",
        "cancel a finished job",
        lambda side, _: {
            "action": "cancel",
            "job_id": "exp_one",
            "control_token": "control-token",
        },
        _job("exp_one"),
        simulator=True,
    ),
    Case(
        "jobs",
        "place results beside the sheet",
        lambda side, _: {"action": "place_beside_sheet", "job_id": "placed"},
        _ran_the_sheet,
    ),
    Case("jobs", "refused argument", lambda side, _: {"action": "status"}),
    Case(
        "jobs",
        "job that does not exist",
        lambda side, _: {"action": "status", "job_id": "exp_nope"},
    ),
    # -- analyze_results -----------------------------------------------------
    Case(
        "analyze_results",
        "plain",
        lambda side, _: {
            "sources": [{"job_id": "exp_ar", "label": "dut"}],
            "recipes": [_VALUE_AT],
        },
        _job("exp_ar", count=3),
    ),
    Case(
        "analyze_results",
        "every run, cut",
        lambda side, _: {
            "sources": [{"job_id": "exp_ar", "label": "dut"}],
            "recipes": [_VALUE_AT],
            "include": {"per_run": True},
            "budget": 1000,
        },
        _job("exp_ar", count=30),
        cut=True,
    ),
    Case(
        "analyze_results",
        "one source of two missing",
        lambda side, _: {
            "sources": [
                {"path": str(side.folder / "ltspice_tran_rc.raw"), "label": "here"},
                {"path": str(side.folder / "absent.raw"), "label": "gone"},
            ],
            "recipes": [_VALUE_AT],
        },
        _recorded_run,
    ),
    Case(
        "analyze_results",
        "signal that is not there",
        lambda side, _: {
            "sources": [{"job_id": "exp_ar", "label": "dut"}],
            "recipes": [{**_VALUE_AT, "expr": "V(nowhere)"}],
        },
        _job("exp_ar"),
    ),
    Case(
        "analyze_results",
        "signal that is an expression",
        lambda side, _: {
            "sources": [{"job_id": "exp_ar", "label": "dut"}],
            "recipes": [{"key": "w", "metric": "waveform", "signals": ["2*V(out)"]}],
        },
        _job("exp_ar"),
    ),
    Case(
        "analyze_results",
        "job that does not exist",
        lambda side, _: {
            "sources": [{"job_id": "exp_nope", "label": "x"}],
            "recipes": [_VALUE_AT],
        },
    ),
    Case("analyze_results", "refused argument", lambda side, _: {"sources": [], "recipes": "x"}),
    # -- inspect ---------------------------------------------------------------
    Case(
        "inspect",
        "components",
        lambda side, _: {"queries": [{"kind": "components", "path": _deck(side)}]},
    ),
    Case(
        "inspect",
        "many components, cut",
        lambda side, _: {
            "queries": [{"kind": "components", "path": str(side.folder / "ohms.cir")}],
            "budget": 1000,
        },
        _many_resistors(150),
        cut=True,
    ),
    Case(
        "inspect",
        "one query of two fails",
        lambda side, _: {
            "queries": [
                {"kind": "components", "path": _deck(side)},
                {"kind": "components", "path": str(side.folder / "absent.cir")},
            ]
        },
    ),
    Case(
        "inspect",
        "results of a run",
        lambda side, _: {
            "queries": [
                {
                    "kind": "results",
                    "view": "signals",
                    "path": str(side.folder / "ltspice_tran_rc.raw"),
                }
            ]
        },
        _recorded_run,
    ),
    Case(
        "inspect",
        "job that does not exist",
        lambda side, _: {"queries": [{"kind": "results", "job_id": "exp_nope"}]},
    ),
    Case(
        "inspect",
        "reference of an operation",
        lambda side, _: {"queries": [{"kind": "reference", "query": "jobs"}]},
    ),
    Case(
        "inspect",
        "net of a sheet's pin",
        lambda side, _: {
            "queries": [{"kind": "net", "path": str(side.folder / "amp.asc"), "at": "C1.1"}]
        },
        _sheet,
    ),
    Case(
        "inspect",
        "components of a sheet",
        lambda side, _: {
            "queries": [
                {"kind": "components", "path": str(side.folder / "amp.asc"), "detail": "full"}
            ]
        },
        _sheet,
    ),
    Case(
        "inspect",
        "symbol of a sheet",
        lambda side, _: {
            "queries": [{"kind": "symbol", "name": "res", "path": str(side.folder / "amp.asc")}]
        },
        _sheet,
    ),
    Case("inspect", "query of no kind", lambda side, _: {"queries": [{"kind": "nope"}]}),
    Case("inspect", "refused argument", lambda side, _: {"queries": "components"}),
    # -- edit_schematic ------------------------------------------------------
    Case(
        "edit_schematic",
        "build a sheet",
        lambda side, _: {"path": "parity_edit.asc", "base": "blank", "ops": DIVIDER_OPS},
    ),
    Case(
        "edit_schematic",
        "many parts, views cut",
        lambda side, _: {
            "path": "pages.asc",
            "base": "blank",
            "ops": _many_labeled_ops(5),
            "return_views": ["pin_legend"],
            "view_limit": 2,
        },
        cut=True,
        read_on=_pages_read_on,
    ),
    Case(
        "edit_schematic",
        "edit with findings",
        lambda side, _: {
            "path": "untidy-add.asc",
            "ops": _ADD_R5,
            "expected_sha256": sha_of(side.folder / "untidy-add.asc"),
        },
        earlier=_untidy,
    ),
    Case(
        "edit_schematic",
        "dry run with a failing op",
        lambda side, _: _draft_edit(side, _SET_R999, dry_run=True),
        _draft,
    ),
    Case("edit_schematic", "op fails", lambda side, _: _draft_edit(side, _SET_R999), _draft),
    Case(
        "edit_schematic",
        "revision conflict",
        lambda side, _: {"path": "Draft1.asc", "expected_sha256": "0" * 64, "ops": _SET_R1},
        _draft,
    ),
    Case(
        "edit_schematic",
        "expected_sha256 missing",
        lambda side, _: {"path": "Draft1.asc", "ops": _SET_R1},
        _draft,
    ),
    Case(
        "edit_schematic",
        "path outside the sandbox",
        lambda side, _: {
            "path": str(side.folder.parent / "x.asc"),
            "base": "blank",
            "ops": DIVIDER_OPS,
        },
    ),
    Case("edit_schematic", "refused argument", lambda side, _: {"path": "a.asc", "ops": "x"}),
    # -- verify_circuit ------------------------------------------------------
    Case(
        "verify_circuit",
        "findings",
        lambda side, _: {"path": str(side.folder / "ohms.cir")},
        _many_resistors(2),
    ),
    Case(
        "verify_circuit",
        "many findings, cut",
        lambda side, _: {"path": str(side.folder / "ohms.cir")},
        _many_resistors(90),
        cut=True,
    ),
    Case(
        "verify_circuit",
        "a sheet",
        lambda side, _: {"path": str(side.folder / "amp.asc")},
        _sheet,
    ),
    Case(
        "verify_circuit",
        "missing circuit",
        lambda side, _: {"path": str(side.folder / "absent.cir")},
    ),
    Case(
        "verify_circuit",
        "wrong suffix",
        lambda side, _: {"path": str(side.folder / "notes.txt")},
        _notes,
    ),
    Case(
        "verify_circuit",
        "path outside the sandbox",
        lambda side, _: {"path": str(side.folder.parent / "outside.cir")},
    ),
    Case(
        "verify_circuit",
        "a run would not start it",
        lambda side, _: {"path": str(side.folder / "nomodel.cir"), "checks": ["preflight"]},
        _missing_model,
        simulator=True,
        expect=_stopped_by_missing_model,
    ),
    Case("verify_circuit", "refused argument", lambda side, _: {}),
)

_CUT_HINT = (
    "The tool's hint says how many entries the reply left out and names the page call "
    "that reads them; the Python API's hint, of the whole answer, does not."
)
_EVERY_ROW = (
    "The tool states once, under runs.every_row, a field every run row holds with one "
    "value and leaves it out of the rows it sent; the Python API keeps it on every row."
)
_LINT_FILE = (
    "The tool states a lint group's file once, as the group's file, and leaves it out "
    "of each finding's at; the Python API gives each finding's at.file and no group file."
)

#: What still differs between the two doors, by operation, case and field,
#: each with what the tool and the Python API answer. The list only shrinks.
#: A ``*`` in a field's path stands for any index of a list: how many rows a
#: cut reply keeps depends on how long the machine's paths are.
KNOWN_DIFFERENCES: dict[tuple[str, str, str], str] = {
    ("run_experiments", "many runs, cut", "/hint"): _CUT_HINT
    + " The tool's also says what runs.every_row means.",
    ("run_experiments", "many runs, cut", "/runs/every_row"): _EVERY_ROW,
    ("run_experiments", "many runs, cut", "/runs/items/*/diagnostics_coverage"): _EVERY_ROW,
    ("run_experiments", "many runs, cut", "/runs/items/*/simulator_version"): _EVERY_ROW,
    ("run_experiments", "lint finding, warned", "/lint/0/file"): _LINT_FILE,
    ("run_experiments", "lint finding, warned", "/lint/0/findings/0/at/file"): _LINT_FILE,
    ("run_experiments", "lint finding, blocked", "/lint/0/file"): _LINT_FILE,
    ("run_experiments", "lint finding, blocked", "/lint/0/findings/0/at/file"): _LINT_FILE,
    ("jobs", "wait after a run with a lint finding", "/hint"): (
        "The tool sends the hint's pointer to the measurements recipe in its short form "
        "after the run's reply said it; the Python API sends it in full, as mcp_surface.md "
        "says. python_api.md section 1 names only standing notes, so no rule step applies."
    ),
    ("jobs", "wait after a run with a lint finding", "/lint/0/file"): _LINT_FILE,
    ("jobs", "wait after a run with a lint finding", "/lint/0/findings/0/at/file"): _LINT_FILE,
    ("jobs", "runs, cut", "/hint"): (
        "The tool's hint says which run rows it read from the record and names the page "
        "call for the rest; the Python API's says it returned all recorded runs."
    ),
    ("jobs", "list, cut", "/hint"): _CUT_HINT,
    ("analyze_results", "every run, cut", "/hint"): (
        "The tool's hint says the reply is cut and names the page call; the Python API "
        "sends no hint."
    ),
    ("inspect", "many components, cut", "/results/0/data/hint"): (
        "The tool's entry hint says how many components it sent and names the page call; "
        "the Python API's entry has no hint."
    ),
    ("verify_circuit", "many findings, cut", "/findings_omitted"): (
        "The tool counts, by rule, the findings its reply left out; the Python API, which "
        "sends every finding, has no such count."
    ),
    ("verify_circuit", "many findings, cut", "/hint"): _CUT_HINT
    + " The tool's also names the file that holds the complete answer.",
}

#: Cases compared and differences pinned, by operation.
COUNTS: dict[str, tuple[int, int]] = {
    "run_experiments": (9, 8),
    "jobs": (13, 5),
    "analyze_results": (7, 1),
    "inspect": (11, 1),
    "edit_schematic": (9, 0),
    "verify_circuit": (8, 2),
}


def test_cases_compared_and_differences_pinned_per_operation() -> None:
    """How many cases each operation is asked at both doors, and how many
    differences still stand; every pinned difference names a case."""
    counted = {
        operation: (
            sum(case.operation == operation for case in CASES),
            sum(key[0] == operation for key in KNOWN_DIFFERENCES),
        )
        for operation in OPERATIONS
    }
    assert counted == COUNTS
    names = {(case.operation, case.name) for case in CASES}
    assert len(names) == len(CASES)
    assert {key[:2] for key in KNOWN_DIFFERENCES} <= names


async def _launched(state: SessionState, job_id: str) -> None:
    """Wait until every run of the job the earlier call submitted was handed
    to the simulator, so both doors ask about a job in one state."""

    def launched() -> bool:
        job = state.all_jobs.get(job_id)
        return job is not None and all(case.status == "running" for case in job.cases)

    await await_until(launched, what=f"the runs of {job_id} to start")


def _side(root: Path, case: Case) -> Side:
    folder = root / "work"
    folder.mkdir(parents=True)
    config = ServerConfig(
        working_dir=folder,
        allowed_paths=[folder],
        log_level="DEBUG",
        config_path=root / "ltspice-mcp.toml",
        write_config=False,
        symbol_paths=[SUITE_LIBRARY_DIR],
    )
    available = {"fake": FakeSim} if case.simulator else {}
    return Side(folder, SessionState.create(config, available=available))


def _shown(mcp: Any, api: Any) -> tuple[str, str]:
    """Both values as a failure shows them: whole when short, else each the
    same window around the first character where they differ."""
    one, two = repr(mcp), repr(api)
    if max(len(one), len(two)) <= 400:
        return one, two
    at = next(
        (i for i, (a, b) in enumerate(zip(one, two, strict=False)) if a != b),
        min(len(one), len(two)),
    )
    start = max(0, at - 150)

    def window(said: str) -> str:
        return (
            ("..." if start else "")
            + said[start : at + 250]
            + ("..." if len(said) > at + 250 else "")
        )

    return window(one), window(two)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
async def test_both_doors_give_one_answer(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asc_symbols: Path
) -> None:
    if case.needs_ngspice and shutil.which("ngspice") is None:
        pytest.skip("ngspice is not on PATH")
    seen: dict[str, Any] = {}
    # Two folders of one length, so a reply's size, and so where it is cut,
    # is the same at both doors.
    for door in ("mcp", "api"):
        side = _side(tmp_path / door, case)
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(side.folder.parent / "home"))
        case.prepare(side, monkeypatch)
        entry = ToolDoor(side) if door == "mcp" else PythonDoor(side, monkeypatch)
        if isinstance(entry, ToolDoor):
            entry.read_on = case.read_on
        try:
            earlier: dict[str, Any] = {}
            if case.earlier is not None:
                earlier = await entry.earlier(*case.earlier(side), at_once=case.held)
                if case.held:
                    await _launched(side.state, earlier["job_id"])
            answer = await entry.answer(case.operation, case.arguments(side, earlier))
            case.expect(answer)
            if isinstance(entry, ToolDoor):
                assert entry.cut == case.cut, f"the tool's reply cut a list: {entry.cut}"
        finally:
            while side.held:
                side.held.pop()()
            await entry.close()
        seen[door] = normal(answer, side.folder, side.state)
    found = {where: (mcp, api) for where, mcp, api in differences(seen["mcp"], seen["api"])}
    listed = {
        where
        for (operation, name, where) in KNOWN_DIFFERENCES
        if (operation, name) == (case.operation, case.name)
    }
    patterns = {
        pinned: re.compile(re.escape(pinned).replace(r"\*", r"\d+") + "$") for pinned in listed
    }
    unlisted = [
        "{}: tool {}, Python API {}".format(where, *_shown(mcp, api))
        for where, (mcp, api) in found.items()
        if not any(pattern.match(where) for pattern in patterns.values())
    ]
    gone = sorted(
        pinned
        for pinned, pattern in patterns.items()
        if not any(pattern.match(where) for where in found)
    )
    assert not unlisted, "differences no rule explains:\n" + "\n".join(unlisted)
    assert not gone, "listed differences that are gone; remove them: " + ", ".join(gone)
