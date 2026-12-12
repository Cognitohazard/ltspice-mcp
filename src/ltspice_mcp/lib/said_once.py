"""Standing notes and pointers, said in full once per session and short after.

A standing note describes a job or the request that made it and reads the same
on every reply about that job: a micro sign folded at staging, a run whose
ngspice mode could not be checked, results left in the job folder, a build
other than the circuit's last job's, the request's lint findings, and its
source block. A pointer (``lib/pointers.py``) is a sentence of a reply's hint
that points the caller on; one of job or session scope reads the same on every
reply of its scope. A caller that waits on a job sees each one on every reply,
so after the first time a note is sent as its code and how many replies
carried it before (``said_before``), and a pointer in its short form or not at
all; the first reply of the session that shortens anything says so once
(the ``notes_said_before`` pointer).

One table says which deliveries shorten (:data:`SHORTENS`):
``jobs(action="status")`` always sends every note in full, which is how a
caller that lost its context reads them again; a wait and a run receipt
shorten. :func:`shortened` is the one decision, and takes the delivery as its
argument; :func:`plan` asks it for each note and pointer of an answer,
:func:`apply` sends the shortened ones by code or short form, and
:func:`commit` remembers what the reply sent carried.

The memory (:class:`NotesSent`) is the session's: one stdio session is one
caller, so it is keyed by the scope (the job, or the session), the note's code
and a digest of its text, and needs no caller identity. A note whose text
changed is a new note and is sent in full. The memory is bounded and never
written to disk, so a new session starts with nothing remembered.

Never shortened, because they are about this reply's outcome: failures, run
rows and their diagnostics and measurement fields, progress, and every
observation whose code is not in :data:`STANDING_CODES`.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from ltspice_mcp.lib.cursor_codec import canonical_hash
from ltspice_mcp.lib.pointers import SESSION, PointerUse, say

#: How an answer is delivered: a job's (status, wait, run receipt, replay,
#: resume), an analysis, or a check of a circuit (``verify_circuit``,
#: ``edit_schematic``).
Delivery = Literal["status", "wait", "run", "replay", "resume", "analysis", "check"]

#: Which deliveries send a note already sent in full by its code. A status
#: call sends every note in full, so a caller that lost its context reads
#: them there; so does a replay by ``request_id``, which is how a caller
#: recovers a reply it lost. ``analyze_results`` sends its answer in full; an
#: analysis inside a receipt follows the receipt's delivery.
SHORTENS: Final[Mapping[Delivery, bool]] = {
    "status": False,
    "replay": False,
    "analysis": False,
    "wait": True,
    "run": True,
    "resume": True,
    "check": True,
}

#: The observations that describe the job or its request and do not change
#: between replies about it.
STANDING_CODES: Final = frozenset(
    {
        "build_differs_from_last_job",
        "micro_sign_folded",
        "ngspice_mode_unverified",
        "results_not_beside_sheet",
        "value_read_otherwise",
    }
)

#: The code the request's lint findings for one circuit are remembered by.
LINT_CODE: Final = "lint"

#: The code a source entry is remembered by.
SOURCE_CODE: Final = "source"

#: How many notes a session remembers; the oldest is forgotten first, and is
#: then sent in full again.
MEMORY_LIMIT: Final = 4096


def digest(text: Any) -> str:
    """The digest a note is remembered by: its canonical JSON's hash."""
    return canonical_hash(text)[:16]


#: A note as the memory names it: its scope (the job's id, or
#: ``pointers.SESSION``), the note's code and its digest.
_Key = tuple[str, str, str]


class NotesSent:
    """What this session has sent: per (scope, code, digest), how many replies
    carried the note. Bounded at :data:`MEMORY_LIMIT` notes."""

    def __init__(self, limit: int = MEMORY_LIMIT) -> None:
        self._limit = limit
        self._sent: OrderedDict[_Key, int] = OrderedDict()
        # Replies are presented off the loop, so two may read and write at once.
        self._lock = threading.Lock()

    def before(self, key: _Key) -> int:
        """How many replies carried the note before; 0 for a new one."""
        with self._lock:
            return self._sent.get(key, 0)

    def carried(self, key: _Key) -> None:
        """Record one more reply carrying the note."""
        with self._lock:
            count = self._sent.pop(key, 0)
            self._sent[key] = count + 1
            while len(self._sent) > self._limit:
                self._sent.popitem(last=False)

    def __len__(self) -> int:
        return len(self._sent)


def shortened(memory: NotesSent | None, delivery: Delivery, key: _Key) -> int | None:
    """How many replies carried this note before, when this delivery sends it
    by its code; None when it goes out in full: a new note, a delivery that
    sends every note in full, or no memory (the Python API, which returns
    everything in full)."""
    if memory is None:
        return None
    before = memory.before(key)
    return before if before and SHORTENS[delivery] else None


@dataclass(frozen=True)
class Plan:
    """The standing notes and pointers of one answer, and which of them this
    delivery shortens. Made once per reply, applied to each candidate the
    reply is built from, and remembered (:func:`commit`) for the reply sent.
    ``explain`` is the sentence that says notes were shortened, when the
    session has not been sent it yet."""

    seen: tuple[_Key, ...]
    short: Mapping[_Key, int]
    said: Mapping[_Key, PointerUse]
    explain: str | None = None


def _pointer_key(use: PointerUse) -> _Key:
    return (use.key, use.code, digest(use.full))


def _notes(answer: Mapping[str, Any], said: Sequence[PointerUse]) -> list[_Key]:
    keys: list[_Key] = []
    job_id = answer.get("job_id")
    if isinstance(job_id, str):
        for item in answer.get("observations") or ():
            if isinstance(item, dict) and item.get("code") in STANDING_CODES:
                keys.append((job_id, str(item["code"]), digest(item)))
        for field, code in (("lint", LINT_CODE), ("source", SOURCE_CODE)):
            for entry in answer.get(field) or ():
                if isinstance(entry, dict) and "circuit" in entry:
                    keys.append((job_id, code, digest(entry)))
    keys.extend(_pointer_key(use) for use in said)
    return keys


def plan(
    answer: Mapping[str, Any],
    *,
    memory: NotesSent | None,
    delivery: Delivery,
    said: Sequence[PointerUse] = (),
) -> Plan | None:
    """Which standing notes of ``answer``, and which pointers of ``said``
    (``pointers.uses``) its hint holds, this delivery sends by code or short
    form. None with no memory (the Python API, which returns everything in
    full)."""
    if memory is None:
        return None
    hint = answer.get("hint")
    held = {
        _pointer_key(use): use
        for use in said
        if isinstance(hint, str) and use.full in hint
    }
    seen = tuple(dict.fromkeys(_notes(answer, list(held.values()))))
    short = {
        key: before for key in seen if (before := shortened(memory, delivery, key)) is not None
    }
    explain = None
    if short:
        sentence = say("notes_said_before")
        key = (SESSION, "notes_said_before", digest(sentence))
        if not memory.before(key):
            explain = sentence
            seen = (*seen, key)
    return Plan(seen, short, held, explain)


def _without(hint: str, full: str, short: str | None) -> str:
    """``hint`` with the sentence ``full`` replaced by ``short``, or taken out
    with the space beside it."""
    if short:
        return hint.replace(full, short)
    for spaced in (f" {full}", f"{full} ", full):
        if spaced in hint:
            return hint.replace(spaced, "")
    return hint


def apply(answer: dict[str, Any], planned: Plan | None) -> int:
    """Send the notes ``planned`` shortens by code or short form, in place;
    how many."""
    if planned is None or not planned.short:
        return 0
    short = planned.short
    count = 0

    def said(scope: str, code: str, text: Any) -> int | None:
        nonlocal count
        before = short.get((scope, code, digest(text)))
        if before is not None:
            count += 1
        return before

    job_id = answer.get("job_id")
    observations = answer.get("observations")
    if isinstance(observations, list) and isinstance(job_id, str):
        kept: list[Any] = []
        for item in observations:
            if isinstance(item, dict) and item.get("code") in STANDING_CODES:
                code = str(item["code"])
                before = said(job_id, code, item)
                if before is not None:
                    item = {"code": code, "kind": item.get("kind", ""), "said_before": before}
            kept.append(item)
        answer["observations"] = kept
    for field, code in (("lint", LINT_CODE), ("source", SOURCE_CODE)):
        entries = answer.get(field)
        if not isinstance(entries, list) or not isinstance(job_id, str):
            continue
        rendered: list[Any] = []
        for entry in entries:
            if isinstance(entry, dict) and "circuit" in entry:
                before = said(job_id, code, entry)
                if before is not None:
                    entry = {"circuit": entry["circuit"], "said_before": before}
            rendered.append(entry)
        answer[field] = rendered
    hint = answer.get("hint")
    if isinstance(hint, str):
        for key, use in planned.said.items():
            if key in short and use.full in hint:
                count += 1
                hint = _without(hint, use.full, use.short)
        if planned.explain is not None:
            hint = f"{hint} {planned.explain}" if hint else planned.explain
        if hint:
            answer["hint"] = hint
        else:
            answer.pop("hint", None)
    return count
def commit(planned: Plan | None, memory: NotesSent | None) -> None:
    """Remember that the reply sent carried each of ``planned``'s notes."""
    if planned is None or memory is None:
        return
    for key in planned.seen:
        memory.carried(key)
