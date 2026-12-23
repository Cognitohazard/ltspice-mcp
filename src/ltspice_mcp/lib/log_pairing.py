"""Whether a log beside a results file is the log of the run that wrote it.

A ``.raw`` read by path is paired with the ``.log`` of its name, and every fact
read from that log (measurements, the ``.step`` rows a stepped plot's steps take
their values from, conditions, errors, the device table, the build) is the
raw's only if both files come from one run. Each names its run: the raw's first
plot carries the deck's title (``Title:``) and the log carries it again after
``Circuit:``. LTspice 26 writes the deck's path in both, LTspice XVII and ngspice
the deck's first line (recorded: ``raw/step_tran`` and ``raw/step_temp`` on both
builds).

:func:`pair_log` is the one answer to the question, and only the parser worker
calls it, once for each capture that holds a raw and a log
(``parser_worker.parse_request``). The names cannot tell apart two LTspice
XVII decks with the same first line, titles that differ only in characters
outside printable ASCII, or the same deck run again with other step values:
each such pair agrees. A deck run again and refused leaves its log beside the
raw of the run before it under the same name; the log says so itself
(``log_conditions.run_wrote_no_results``), and is another run's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ltspice_mcp.lib.log_conditions import run_wrote_no_results

PairingStatus = Literal["agrees", "other_run", "not_checked", "no_raw"]
#: Why a log is another run's: the two runs' names differ, or they agree and
#: the log shows its run wrote no results file, so the raw beside it is a
#: run's before it (``log_conditions.run_wrote_no_results``).
OtherRunReason = Literal["names_differ", "log_run_wrote_no_results"]
NotCheckedReason = Literal[
    "check_off",
    "simulator_not_covered",
    "simulator_unknown",
    "raw_names_no_run",
    "log_names_no_run",
]

#: Why a pairing was not checked, as an observation words it.
NOT_CHECKED_BECAUSE: dict[str, str] = {
    "check_off": "[analysis] check_log_pairing is off",
    "simulator_not_covered": (
        "only LTspice and ngspice runs are checked, and this raw was written by another simulator"
    ),
    "simulator_unknown": (
        "the raw's header does not tell which simulator wrote it; "
        "give dialect to have the pairing checked"
    ),
    "raw_names_no_run": "the raw's first plot gives no title that names its run",
    "log_names_no_run": "the log gives no Circuit: line that names its run",
}

#: The simulators whose raw and log both name the run (recorded for LTspice 26
#: and XVII; ngspice writes the deck's first line after ``Title:`` and
#: ``Circuit:``).
COVERED_DIALECTS = ("ltspice", "ngspice")

#: How long a name must be for a whole prefix of the other side's name to
#: agree with it: one side can cut a long title short, but a short prefix is
#: shared by too many runs to say anything.
PREFIX_AGREES_FROM = 64

#: How many characters of a run's name a reply shows; the comparison reads
#: the whole name, and the stored record keeps it.
SHOWN_NAME_CHARS = 200

#: How many letters or digits a name needs to tell one run from another.
_MIN_ALNUM = 3

_WHITESPACE = re.compile(r"\s+")
_OUTSIDE = re.compile(r"[^\x20-\x7e]|\?")


@dataclass(frozen=True)
class LogPairing:
    """The answer for one raw and the log read beside it.

    ``raw_names`` is the run the raw names (None when it names none),
    ``log_names`` the run the log names, given only when it is another's.
    ``reason`` says why it was not checked, or why the log is another run's."""

    status: PairingStatus
    reason: NotCheckedReason | OtherRunReason | None = None
    raw_names: str | None = None
    log_names: str | None = None

    @property
    def other_run(self) -> tuple[str, str] | None:
        """The run the raw names and the one the log names, when they differ,
        as a reply shows them (:func:`shown_name`)."""
        if self.status != "other_run" or self.raw_names is None or self.log_names is None:
            return None
        return shown_name(self.raw_names), shown_name(self.log_names)

    def as_record(self) -> dict[str, str]:
        record = {"status": self.status}
        if self.reason is not None:
            record["reason"] = self.reason
        if self.raw_names is not None:
            record["raw_names"] = self.raw_names
        if self.log_names is not None:
            record["log_names"] = self.log_names
        return record

    def other_run_facts(self) -> str:
        """Why the log is another run's, as a clause that does not restate
        that it is: the one source of every text that says why
        (:meth:`other_run_said`, and the readers that already said the log
        is another run's). A log of a run that wrote no results file names
        the same run as the raw, and replaced, under the same name, the log
        of the run that wrote the raw."""
        raw_names, log_names = self.other_run or ("", "")
        if self.reason == "log_run_wrote_no_results":
            return (
                "it is the log of a later run that LTspice refused before it solved "
                "anything, which writes no results file, and it replaced the log of the "
                f"run that wrote the raw, though both name {raw_names!r}"
            )
        return f"the raw names {raw_names!r}, the log {log_names!r}"

    def other_run_way_on(self) -> str:
        """What a reader can do about a log that is another run's: put the
        raw's own log beside it, or, where a later run's log replaced it,
        nothing, since no log of that run is left."""
        if self.reason == "log_run_wrote_no_results":
            return "how the run that wrote the raw ended is not known"
        return "put this run's log beside the raw, under the raw's name"

    @staticmethod
    def read_anyway(*, plot_chosen: bool = False) -> str:
        """How a reader refused because the log is another run's can still have
        what the log holds, as a sentence. ``plot_chosen``: the request sent
        ``plot_index``, which a log read alone does not take."""
        alone = "by its path and without plot_index" if plot_chosen else "by its path"
        return (
            f"Read the log that is there on its own, {alone}, or set [analysis] "
            "check_log_pairing = false to turn this check off."
        )

    def step_way_on(self) -> str:
        """What a reader can do to name a step of a raw whose steps carry no
        values because its log is another run's: read every step, or, where
        the raw's own log can still be put beside it, that too."""
        if self.reason == "log_run_wrote_no_results":
            return "read every step (all_steps)"
        return f"{self.other_run_way_on()}, or read every step (all_steps)"

    def other_run_said(self, log: str) -> tuple[str, str]:
        """That ``log`` is another run's and why, as a sentence, and what a
        reader can do about it: the wording of a reply that says so first."""
        return f"{log} is another run's log: {self.other_run_facts()}.", self.other_run_way_on()


NO_RAW = LogPairing("no_raw")


def shown_name(name: str) -> str:
    """``name``, or another text a log printed, as a reply shows it: its first :data:`SHOWN_NAME_CHARS`
    characters and a cut mark when it is longer."""
    if len(name) <= SHOWN_NAME_CHARS:
        return name
    return f"{name[:SHOWN_NAME_CHARS]}… [cut at {SHOWN_NAME_CHARS} of {len(name)} characters]"


def _normal(name: str) -> str | None:
    """``name`` as compared: printable ASCII only, without ``?`` (the stand-in
    a codec writes for a character it cannot encode), single spaces, no
    case. None when it holds too few letters or digits to name a run."""
    text = _WHITESPACE.sub(" ", _OUTSIDE.sub("", _WHITESPACE.sub(" ", name))).strip().casefold()
    return text if sum(char.isalnum() for char in text) >= _MIN_ALNUM else None


def log_circuit_names(log_text: str) -> list[str]:
    """The text after ``Circuit:`` on each line of ``log_text`` that opens with it."""
    return [
        line[len("Circuit:") :].strip()
        for line in log_text.splitlines()
        if line.startswith("Circuit:")
    ]


def pair_log(
    raw_title: str | None,
    raw_dialect: str | None,
    log_text: str,
    *,
    enabled: bool,
) -> LogPairing:
    """Whether ``log_text`` is the log of the run whose raw's first plot is
    titled ``raw_title`` and was written by ``raw_dialect`` (None when the raw
    does not tell which simulator wrote it).

    It agrees when the raw's title equals a name the log gives after
    ``Circuit:``, or one is a whole prefix of the other at least
    :data:`PREFIX_AGREES_FROM` characters long, compared as :func:`_normal`
    spells them, unless the log is an LTspice log that shows its run wrote no
    results file (``log_conditions.run_wrote_no_results``): then the raw is
    a run's before it, and the log is another run's though the names agree.
    A raw or log that names no run, a simulator outside
    :data:`COVERED_DIALECTS` and a check turned off are not checked."""
    if not enabled:
        return LogPairing("not_checked", "check_off")
    if raw_dialect is None:
        return LogPairing("not_checked", "simulator_unknown")
    if raw_dialect not in COVERED_DIALECTS:
        return LogPairing("not_checked", "simulator_not_covered")
    raw = None if raw_title is None else _normal(raw_title)
    if raw is None:
        return LogPairing("not_checked", "raw_names_no_run")
    logged = [
        (text, name)
        for name in log_circuit_names(log_text)
        if (text := _normal(name)) is not None
    ]
    if not logged:
        return LogPairing("not_checked", "log_names_no_run", raw_names=raw_title)
    for text, name in logged:
        shorter, longer = sorted((text, raw), key=len)
        if text == raw or (len(shorter) >= PREFIX_AGREES_FROM and longer.startswith(shorter)):
            if raw_dialect == "ltspice" and run_wrote_no_results(log_text):
                # The same deck run again in the same folder and refused: its
                # log stands beside the raw of a run before it.
                return LogPairing(
                    "other_run", "log_run_wrote_no_results", raw_names=raw_title, log_names=name
                )
            return LogPairing("agrees", raw_names=raw_title)
    return LogPairing("other_run", "names_differ", raw_names=raw_title, log_names=logged[0][1])
