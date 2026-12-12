"""The way on from every reply: one table of pointers, and how each code goes on.

A reply that ends a path names the way on: a refused argument, a raised error,
a failure in an envelope, a finding, a coverage observation, an empty answer.
This module holds the two tables that say how.

:data:`POINTERS` holds every sentence a reply says to point the caller on,
with the scope it is said once in (:class:`Pointer`): a ``reply`` pointer is
part of the reply's facts and always sent; a ``job`` pointer is a standing
note about one job; a ``session`` pointer holds no fact of the reply, so it is
one note across jobs and sheets. Answer code renders a pointer with
:func:`say`, which also records the use for the presenter: on MCP a job or
session pointer the session was already sent in full goes out in its short
form or not at all (``lib/said_once.py``); the Python API's automatic mode
gets every pointer in full. A pointer that names a route is said only where
the function the route itself uses to refuse says yes.

:data:`WAY_ON` classifies every code a reply can carry (every error,
failure and observation code, every lint rule id and every sheet rule id)
by how its reply goes on (:class:`Way`). ``tests/test_pointers_ways_on.py``
holds the table to the codes the package emits, and the reply check holds
every reply of the suite to it.

The call that reads a page of a cut reply is written by
``lib/continuation.page_call``; its wording stays there, and the
``page_call`` pointer here references it.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Literal

from ltspice_mcp.lib.continuation import PAGE_CALL, Unfilled, mcp_call

#: The scope a session pointer is remembered under, in place of a job id.
SESSION: Final = "session"

Scope = Literal["reply", "job", "session"]


def _no_calls(**_facts: Any) -> tuple[str, ...]:
    return ()


@dataclass(frozen=True)
class Pointer:
    """One sentence that points a caller on.

    ``text`` renders the full sentence from the reply's facts; ``short`` is
    what a repeat sends once the session was sent it in full, and None leaves
    it out; ``calls`` gives every call the sentence writes, which the tests
    validate and follow. A session pointer's text holds no fact of the reply:
    a call that needs one writes a placeholder (``<the job's id>``).
    """

    code: str
    scope: Scope
    text: Callable[..., str]
    short: str | None = None
    calls: Callable[..., tuple[str, ...]] = _no_calls


def _measurements_call(job_id: str) -> str:
    """The call that reads every ``.meas`` value of a job's runs."""
    return mcp_call(
        "analyze_results",
        {"sources": [{"job_id": job_id}], "recipes": [{"key": "meas", "metric": "measurements"}]},
    )


def _measurements_route(job_id: str, **_facts: Any) -> str:
    return (
        "A run row names a .meas that gave no value (failed_measurements, "
        "measurements_not_established, measurements_not_printed); read every value "
        f"with {_measurements_call(job_id)}, or api.analyze_results in Python."
    )


def _measurements_cards_route(job_id: str, **_facts: Any) -> str:
    return (
        f"The deck has .meas cards; read their values with {_measurements_call(job_id)}, "
        "or api.analyze_results in Python."
    )


#: The status call as a session pointer writes it: the job is the reply's.
_STATUS_CALL_ANY_JOB = 'jobs(action="status", job_id=<the job\'s id>)'

#: The guide's core, as the reminder names it.
_GUIDE_CALL = mcp_call("inspect", {"queries": [{"kind": "guide"}]})

#: The route to the measurements recipe once this session was sent it in full.
_SHORT_MEASUREMENTS_ROUTE: Final = (
    "The measurements recipe over this job reads every .meas value (said before)."
)

POINTERS: Final[Mapping[str, Pointer]] = {
    pointer.code: pointer
    for pointer in (
        # A run row names a .meas that gave no value, and the log of at least
        # one run printed a measurement, so the recipe reads it
        # (log_types.measurements_printed).
        Pointer(
            "measurements_route",
            "job",
            _measurements_route,
            short=_SHORT_MEASUREMENTS_ROUTE,
            calls=lambda job_id, **_: (_measurements_call(job_id),),
        ),
        # The deck has .meas cards, no row names one that gave no value, and
        # the recipe reads the log.
        Pointer(
            "measurements_cards_route",
            "job",
            _measurements_cards_route,
            short=_SHORT_MEASUREMENTS_ROUTE,
            calls=lambda job_id, **_: (_measurements_call(job_id),),
        ),
        # No run's log printed a measurement, so the recipe has nothing to
        # read: the simulator's own message is the way on.
        Pointer(
            "measurements_not_printed",
            "job",
            lambda **_: (
                "Run rows name a .meas the log printed nothing for "
                "(measurements_not_printed); each row's diagnostics give the "
                "simulator's message."
            ),
        ),
        # The last sentence of meas_failed_in_every_run, where the recipe
        # reads the runs' logs.
        Pointer(
            "measurements_recipe_reads",
            "reply",
            lambda **_: "The measurements recipe reads each run's values.",
        ),
        # Its last sentence where no run's log printed a measurement.
        Pointer(
            "measurements_diagnostics",
            "reply",
            lambda **_: "Each run's diagnostics give the simulator's message.",
        ),
        # The last sentence of first_step_read.
        Pointer(
            "first_step_read_route",
            "reply",
            lambda **_: "Name one with step, or set all_steps, to read the others.",
        ),
        # What a reply that shortened a standing note says once per session.
        Pointer(
            "notes_said_before",
            "session",
            lambda **_: (
                "Standing notes sent in full earlier in this session are sent by their "
                "code (said_before) or a shorter sentence; "
                f"{_STATUS_CALL_ANY_JOB} sends every note in full."
            ),
            calls=lambda **_: (_STATUS_CALL_ANY_JOB,),
        ),
        # The first reply of a server no guide read has reached.
        Pointer(
            "guide_reminder",
            "session",
            lambda **_: (
                "This server has not been asked for the guide since it started. If you "
                f"have not read it, read its core first: {_GUIDE_CALL}, or api.guide() "
                "in Python. Its index names the section for this task."
            ),
            calls=lambda **_: (_GUIDE_CALL,),
        ),
        # The call that reads the rest of a cut reply (lib/continuation.py).
        Pointer(
            "page_call",
            "reply",
            lambda **_: PAGE_CALL,
            calls=lambda **_: (
                mcp_call(
                    "inspect",
                    {"queries": [{"kind": "page", "cursor": Unfilled("the cut entry's next")}]},
                ),
            ),
        ),
    )
}


@dataclass(frozen=True)
class PointerUse:
    """One pointer said in a call: its code, the scope it is remembered under
    (the job id, or :data:`SESSION`), its full sentence and its short form."""

    code: str
    key: str
    full: str
    short: str | None


_USES: contextvars.ContextVar[list[PointerUse] | None] = contextvars.ContextVar(
    "pointer_uses", default=None
)


@contextlib.contextmanager
def collecting() -> Iterator[list[PointerUse]]:
    """Record the pointers said inside, for the presenter of this call.

    Set by the one frame around a call: the tool call's registry wrapper and
    the Python API's automatic entry. A frame that opens inside another keeps
    the list already set. The list is appended to and never rebound, so a use
    made in a worker thread (``asyncio.to_thread`` copies the context) is
    seen.
    """
    uses = _USES.get()
    if uses is not None:
        yield uses
        return
    uses = []
    token = _USES.set(uses)
    try:
        yield uses
    finally:
        _USES.reset(token)


def uses() -> tuple[PointerUse, ...]:
    """The pointers said so far in this call; none outside a call's frame."""
    return tuple(_USES.get() or ())


def say(code: str, **facts: Any) -> str:
    """The full sentence of pointer ``code``, rendered from ``facts``.

    A job or session pointer said inside a call's frame is recorded for the
    presenter (:func:`collecting`); a job pointer takes the job's id as
    ``job_id``. Outside a frame the sentence is rendered and nothing is
    recorded.
    """
    pointer = POINTERS[code]
    full = pointer.text(**facts)
    recorded = _USES.get()
    if recorded is not None and pointer.scope != "reply":
        key = SESSION if pointer.scope == "session" else str(facts["job_id"])
        recorded.append(PointerUse(code, key, full, pointer.short))
    return full


class Way(Enum):
    """How the reply that carries a code goes on."""

    #: A pointer of :data:`POINTERS` says it; the entry names it.
    POINTER = "pointer"
    #: The text that carries the code names the way: it writes a call the
    #: tool takes, or names an argument of the tool or a field of the reply.
    OWN_MESSAGE = "own_message"
    #: The recovery hint of the error's family gives it
    #: (``errors.hint_for_type``).
    ERROR_HINT = "error_hint"
    #: A fact with nothing to do; the entry gives the reason.
    ENDS_NO_PATH = "ends_no_path"


#: How each code a reply can carry goes on: its way, and the pointer's code
#: (``POINTER``), what names the way (``OWN_MESSAGE``, ``ERROR_HINT``) or why
#: nothing is left to do (``ENDS_NO_PATH``).
WAY_ON: Final[Mapping[str, tuple[Way, str]]] = {}
