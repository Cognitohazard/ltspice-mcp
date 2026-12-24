"""Standing notes and pointers, said in full once per session and short after.

A standing note describes a job or the request that made it and reads the same
on every reply about that job: each observation of the job's answer, each row
of what its circuit checks did not read (``circuit_checks.not_checked``), each
failure's recovery hint, the request's lint findings, and its source block. A
pointer (``lib/pointers.py``) is a sentence of a reply's hint that points the
caller on; one of job or session scope reads the same on every reply of its
scope. A caller that waits on a job sees each one on every reply, so after the
first time a note is sent as its code and how many replies carried it before
(``said_before``, or ``hint_said_before`` in place of a failure's hint), and a
pointer in its short form or not at all; the first reply of the session that
shortens anything says so once (the ``notes_said_before`` pointer).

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

Never shortened, because they are about this reply's outcome or a short form
could not tell them apart: failures (their code, message and case ids), run
rows and their diagnostics and measurement fields, progress, every observation
whose kind is in :data:`NOT_NOTES_KINDS`, and an observation whose code, or a
row not checked whose circuit, check and reason, occurs more than once in the
reply.
"""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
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

#: The kinds of observation that are about the reply that carries them (a
#: reply over its target says so), not about the job: never a note.
NOT_NOTES_KINDS: Final = frozenset({"presentation"})

#: The code a row of what a circuit check did not read is remembered by.
NOT_CHECKED_CODE: Final = "not_checked"

#: The code a failure's recovery hint is remembered by.
FAILURE_HINT_CODE: Final = "failure_hint"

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


def _observation_codes(answer: Mapping[str, Any]) -> Counter[str]:
    return Counter(
        str(item.get("code"))
        for item in answer.get("observations") or ()
        if isinstance(item, dict)
    )


def _observation_key(job_id: str, item: Any, codes: Counter[str]) -> _Key | None:
    """An observation as a note: not one about the reply itself, and not one
    whose code the reply carries twice, which its short form could not tell
    apart."""
    if not isinstance(item, dict) or item.get("kind") in NOT_NOTES_KINDS:
        return None
    code = str(item.get("code"))
    return (job_id, code, digest(item)) if codes[code] == 1 else None


def _short_row(entry: Mapping[str, Any]) -> dict[str, Any]:
    """What the short form of a row not checked keeps of it."""
    return {name: entry.get(name) for name in ("circuit", "check", "reason")}


def _short_rows(answer: Mapping[str, Any]) -> Counter[str]:
    return Counter(
        digest(_short_row(entry)) for entry in _not_checked(answer) if isinstance(entry, dict)
    )


def _not_checked_key(job_id: str, entry: Any, rows: Counter[str]) -> _Key | None:
    """A row not checked as a note: not one whose short form another row of
    the reply has too (a ``subcircuit_not_read`` for each cause)."""
    if not isinstance(entry, dict) or rows[digest(_short_row(entry))] > 1:
        return None
    return (job_id, NOT_CHECKED_CODE, digest(entry))


def _failure_hint_key(job_id: str, failure: Any) -> _Key | None:
    """A failure's hint as a note, by the failure's code and the hint's text:
    a hint that changed (the sandbox guidance of a denied path) is new."""
    if not isinstance(failure, dict) or not isinstance(failure.get("hint"), str):
        return None
    return (job_id, FAILURE_HINT_CODE, digest([failure.get("code"), failure["hint"]]))


def _entry_key(job_id: str, code: str, entry: Any) -> _Key | None:
    """A ``lint`` or ``source`` entry as a note."""
    if not isinstance(entry, dict) or "circuit" not in entry:
        return None
    return (job_id, code, digest(entry))


def _not_checked(answer: Mapping[str, Any]) -> list[Any]:
    checks = answer.get("circuit_checks")
    rows = checks.get("not_checked") if isinstance(checks, Mapping) else None
    return rows if isinstance(rows, list) else []


def _notes(answer: Mapping[str, Any], said: Sequence[PointerUse]) -> list[_Key]:
    keys: list[_Key | None] = []
    job_id = answer.get("job_id")
    if isinstance(job_id, str):
        codes = _observation_codes(answer)
        keys.extend(
            _observation_key(job_id, item, codes) for item in answer.get("observations") or ()
        )
        rows = _short_rows(answer)
        keys.extend(_not_checked_key(job_id, entry, rows) for entry in _not_checked(answer))
        keys.extend(_failure_hint_key(job_id, failure) for failure in answer.get("failures") or ())
        for field, code in (("lint", LINT_CODE), ("source", SOURCE_CODE)):
            keys.extend(_entry_key(job_id, code, entry) for entry in answer.get(field) or ())
    keys.extend(_pointer_key(use) for use in said)
    return [key for key in keys if key is not None]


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
    held = {_pointer_key(use): use for use in said if isinstance(hint, str) and use.full in hint}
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

    def said(key: _Key | None) -> int | None:
        nonlocal count
        before = None if key is None else short.get(key)
        if before is not None:
            count += 1
        return before

    job_id = answer.get("job_id")
    if isinstance(job_id, str):
        codes = _observation_codes(answer)
        observations = answer.get("observations")
        if isinstance(observations, list):
            kept: list[Any] = []
            for item in observations:
                before = said(_observation_key(job_id, item, codes))
                if before is not None:
                    item = {
                        "code": item["code"],
                        "kind": item.get("kind", ""),
                        "said_before": before,
                    }
                kept.append(item)
            answer["observations"] = kept
        rows = _not_checked(answer)
        if rows:
            short_rows = _short_rows(answer)
            shown: list[Any] = []
            for entry in rows:
                before = said(_not_checked_key(job_id, entry, short_rows))
                if before is not None:
                    entry = {**_short_row(entry), "said_before": before}
                shown.append(entry)
            answer["circuit_checks"] = {**answer["circuit_checks"], "not_checked": shown}
        failures = answer.get("failures")
        if isinstance(failures, list):
            rendered_failures: list[Any] = []
            for failure in failures:
                before = said(_failure_hint_key(job_id, failure))
                if before is not None:
                    failure = {
                        **{name: value for name, value in failure.items() if name != "hint"},
                        "hint_said_before": before,
                    }
                rendered_failures.append(failure)
            answer["failures"] = rendered_failures
        for field, code in (("lint", LINT_CODE), ("source", SOURCE_CODE)):
            entries = answer.get(field)
            if not isinstance(entries, list):
                continue
            rendered: list[Any] = []
            for entry in entries:
                before = said(_entry_key(job_id, code, entry))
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
