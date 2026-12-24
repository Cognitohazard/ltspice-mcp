"""Result observation surfacing: report the facts, do not rate the result.

The consumer of a simulation result here is an LLM agent with its own physics
knowledge: it already knows 1e30 V is a floating node. So this layer does NOT
render a trust verdict (a ``confidence: degraded`` label would inject our
subjective judgment in place of the model's better-informed one, and a wrong
label is a false accusation the model may parrot or learn to ignore). Instead it
*surfaces facts* the model would otherwise miss or have to dig for, and lets the
model judge.

This module holds the project's rules for reporting a result: report the
facts, do not rate them. The rules:
- **Severity is relayed, never invented.** Relay observations carry the
  simulator's own classification (it called it an error). Value observations
  carry none — just the fact and its evidence; the magnitude speaks for itself.
- **Surfacing dissolves the false-positive problem.** A surfaced fact is never a
  false accusation — at worst it is one redundant true fact the model dismisses
  cheaply. So the salience thresholds below decide only "is this worth lifting
  into view", not "is this wrong"; being slightly off is nearly free.
- **No ``ok`` signal.** Absence of observations means "nothing tripped a check",
  never "verified correct". Coverage gaps (a scan we skipped) are themselves
  surfaced as observations so an empty-looking result can't masquerade as a
  clean bill of health.

The output is ``list[Observation]`` (empty when nothing was surfaced). It rides
on the run summary as ``summary["observations"]`` and is the curated "look here"
layer above the always-available raw ``warnings``/``errors`` lists.

Two surfacing channels, deliberately kept distinct (do not merge them):

- ``observations`` answer *is the underlying data/solve trustworthy?* — facts
  about the result and the simulator's own behavior (a relayed log error, a
  non-finite or rail-pinned value, a coverage gap). Structured, code-tagged,
  governed by the rules in this module.
- ``warnings`` (on the analysis tools — ``signal_stats``, ``edge_metrics``,
  ``bode_metrics``, ...) answer *did this measurement have to make assumptions?*
  — per-request caveats about the measurement just performed (a clamped window,
  an ambiguous edge, a Hann-window approximation), free-text and actionable.

These answer different questions and call for different consumer responses, so a
single value can legitimately appear in different channels across tools. A
*run-level solve failure* (singular matrix, non-convergence) is a data/solve
fact: it goes to ``observations`` where a tool has that channel, and otherwise
to that tool's ``warnings`` list (the channel it already surfaces). Folding the
two channels into one would conflate "your data is garbage" with "I approximated
your window" and force bespoke free-text guidance into a code taxonomy. The
metric tools simply lack an ``observations`` channel today; add one there (and
move their solve-failure relay onto it) only when a second data-fact needs a
home — not via a breaking ``warnings``→``observations`` migration.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, TypeVar

import numpy as np

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.cache import FileCache
from ltspice_mcp.lib.deck_staging import (
    DEFAULT_INCLUDE_DEPTH,
    LibraryReader,
    locate_reference,
    scan_include_references,
)
from ltspice_mcp.lib.device_names import (
    DevicePath,
    spelled_name,
    split_path,
    trace_keys,  # noqa: TID251 - a deck's own .save names and cards, one reading each
)
from ltspice_mcp.lib.encoding import eight_bit_reading_note, read_spice_text
from ltspice_mcp.lib.format import parse_spice_value
from ltspice_mcp.lib.log_conditions import (
    operating_points_not_found,  # noqa: TID251 - sweep_values_missing is its one caller
    rules_for,
    said_lines,
)
from ltspice_mcp.lib.log_pairing import NOT_CHECKED_BECAUSE, LogPairing
from ltspice_mcp.lib.log_types import (
    MEASUREMENTS_UNREAD,
    given_no_value,
    measurement_named,
    run_measurement_facts,
)
from ltspice_mcp.lib.netlist_graph import inner_net_prefix
from ltspice_mcp.lib.ngspice_driver import interp_option, read_option_cards
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.spice_lex import (
    EditCards,
    SpiceLexError,
    directive_head,
    extract_meas_name,
    lex_deck,
    lex_for_edit,
)
from ltspice_mcp.lib.spice_lex_views import directive_args, read_instance
from ltspice_mcp.lib.spice_validator import leading_numeric_tokens
from ltspice_mcp.lib.trace_names import is_node_voltage

if TYPE_CHECKING:
    from ltspice_mcp.lib.decoded_log import DecodedLog
    from ltspice_mcp.lib.decoded_raw import DecodedRaw
    from ltspice_mcp.lib.device_names import Naming
    from ltspice_mcp.lib.lint_rules import SaveList
    from ltspice_mcp.lib.netlist_graph import FlatNetlist
    from ltspice_mcp.lib.raw_header import RawPlotHeader
    from ltspice_mcp.lib.result_kinds import Analysis
    from ltspice_mcp.lib.simulator_build import Producer

_T = TypeVar("_T")

# Salience threshold for lifting a node value into view. The gmin/floating-node
# artifact lands at ~1e30, so 1e8 has enormous headroom; a legitimate HV design
# may also clear it, but surfacing the value is a fact the model reconciles
# against intent, not an accusation — so a loose threshold is fine by design.
_EXTREME_VALUE_SALIENCE = 1e8

# Self-relative blow-up signature, for divergences that stay under the absolute
# floor (e.g. a switching node ringing to ~1e7 V on a 12 V rail). A divergence
# reaches a large magnitude that dwarfs the trace's own typical operating level,
# whatever fraction of the samples it occupies — so we compare the peak to the
# trace's median. Two gates keep it precise: the peak must clear an absolute
# floor (so a legitimate small-signal swing — a 0→12 V step has peak ≈ 12 — is
# never even considered), AND the ratio is large enough that only a node both
# reaching ≥10 kV and standing ~1e5× its own median trips it. The ratio is set
# below the cited buck's actual peak/median (~9e5 rail-dominant, ~1.8e6 idle-
# dominant) with margin, so detection does not hinge on which regime the median
# lands in. Rule: a relative signature, surfaced as a fact, not a verdict.
_EXTREME_VALUE_FLOOR = 1e4  # below this a spike is never "diverged", whatever the ratio
_EXTREME_VALUE_RATIO = 1e5  # peak ≥ this many × the trace's own median ⇒ blow-up signature

# Source-relative signature: a node voltage that dwarfs every independent
# voltage source in the deck (supply rails included, since those are V-cards
# too). Catches moderate-magnitude divergences the absolute/self-relative
# gates can't see — e.g. an undamped LC growing to ~1 kV from a 0.1 V drive
# stays far below the 1e4 absolute floor but is 10^4× the largest source.
# 20× keeps ordinary step-up quiet (switch-node ringing and boost ratios sit
# under ~10×) while still catching a moderate runaway measured against the
# supply rail — an 850 V runaway on a 12 V-railed deck is only ~71×, invisible
# at a 100× cutoff. Resonant/transformer step-up past 20× gets a true fact
# surfaced, which the model dismisses cheaply in context (rule above).
_SOURCE_RELATIVE_RATIO = 20.0  # peak |V| ≥ this many × the largest V-source amplitude

# Transient-function keywords a V-card may carry; used by the best-effort
# source-amplitude parser below.
_SOURCE_FUNCTION_KEYWORDS = frozenset({"sin", "sine", "pulse", "exp", "pwl", "sffm", "am"})


#: A compressed transient whose widest gap between stored points spans more
#: than this share of its time is coarser than twenty evenly spaced points.
_COARSE_GAP_SHARE = 1 / 20


class Observation(TypedDict, total=False):
    """One surfaced fact about a result.

    ``kind`` groups by where the fact came from (and how authoritative it is):
    ``relay`` (the simulator said so), ``reconciliation`` (you asked X, got Y),
    ``value`` (a number in the data), ``coverage`` (a check we did NOT run).
    ``severity`` is present ONLY for ``relay`` items — inherited from the
    simulator, never invented here.
    """

    code: str
    kind: str
    detail: str
    severity: str
    evidence: dict[str, Any]


#: A count on a ``.four`` card. LTspice's form is ``.four <freq> [Nharmonics]
#: [Nperiods] <trace> ...``, so up to two integers (Nperiods may be -1, the
#: whole run) sit between the frequency and the traces; a trace is never a
#: bare integer.
_FOUR_COUNT_RE = re.compile(r"[+-]?\d+")


def parse_requested_outputs(netlist_text: str) -> dict[str, list[str]]:
    """Extract requested ``.meas``/``.four`` names from a netlist deck.

    Returns ``{"meas": [name, ...], "four": [signal, ...]}`` preserving the
    original-case tokens. The deck is read as the simulator reads it
    (``spice_lex.lex_deck``): a card continued on ``+`` lines is one card, a
    comment is no part of it, and neither the title nor a card after ``.END``
    is read. A ``.meas`` name is the lexer's (``SpiceCard.name``), so
    reconciliation matches how produced names are derived elsewhere.
    Best-effort — reconciliation is advisory.
    """
    meas: list[str] = []
    four: list[str] = []
    for card in lex_deck(netlist_text).cards:
        if card.kind == "meas":
            if card.name:
                meas.append(card.name)
            continue
        if card.kind != "directive" or directive_head(card) not in (".four", ".fourier"):
            continue
        try:
            args = directive_args(card)
        except SpiceLexError:
            continue  # best effort: a card no rule reads names no output
        if args:
            rest = args[1:]
            counts = 0
            while counts < min(2, len(rest)) and _FOUR_COUNT_RE.fullmatch(rest[counts]):
                counts += 1
            four.extend(rest[counts:])
    return {"meas": meas, "four": four}


def _v_card_amplitude(spec: list[str]) -> float | None:
    """Peak |V| a voltage-source card can drive, from its value tokens.

    ``spec`` is the token list after ``Vname n+ n-`` with parentheses/commas
    already stripped. Returns the parsed peak drive level (0.0 for a card that
    demonstrably drives nothing — an AC-only source or a 0 V sense source), or
    ``None`` when the card could NOT be bounded (behavioral value, unresolved
    ``{param}``, PWL ``file=`` form, a function spec cut short by a
    non-numeric argument). The caller must treat None as poisoning the deck's
    ``max()`` — the dropped card might have been the largest source.
    """
    fn: str | None = None
    fn_args: list[float] = []
    spec_cut_short = False
    dc_val: float | None = None
    saw_ac = False
    i = 0
    while i < len(spec):
        tok = spec[i]
        if "=" in tok:  # Rser=1, Cpar=…, value={…} — not a drive level
            i += 1
            continue
        low = tok.lower()
        if low in _SOURCE_FUNCTION_KEYWORDS:
            fn = low
            # The function's argument run: consecutive numeric tokens after the
            # keyword. A non-numeric token ({param}, REPEAT, file=) ends it —
            # and any non-key=value remainder means the spec was cut short, so
            # the card can't be bounded.
            rest = spec[i + 1 :]
            for arg in rest:
                try:
                    fn_args.append(parse_spice_value(arg))
                except ValueError:
                    break
            spec_cut_short = any("=" not in t for t in rest[len(fn_args) :])
            break
        if low == "dc":
            i += 1
            continue  # the DC value itself is picked up as the next numeric
        if low == "ac":
            # Skip the small-signal spec (mag + optional phase). An AC-only
            # source drives nothing in .tran/.op, so it contributes no
            # amplitude of its own.
            saw_ac = True
            i += 1
            while i < len(spec):
                try:
                    parse_spice_value(spec[i])
                except ValueError:
                    break
                i += 1
            continue
        try:
            v = parse_spice_value(tok)
        except ValueError:
            return None  # a token we can't read might BE the drive level
        if dc_val is None:
            dc_val = v
        i += 1

    if fn is not None:
        if spec_cut_short:
            return None  # the missing argument may be the drive level
        if fn in ("sin", "sine", "sffm", "am"):
            # (offset, amplitude, …) — peak drive is |offset| + |amplitude|.
            return abs(fn_args[0]) + abs(fn_args[1]) if len(fn_args) >= 2 else None
        if fn in ("pulse", "exp"):
            # (V1, V2, …) — the drive swings between the two levels.
            return max(abs(fn_args[0]), abs(fn_args[1])) if len(fn_args) >= 2 else None
        # pwl: (t1, v1, t2, v2, …) — values sit at the odd positions.
        values = fn_args[1::2]
        return max(abs(v) for v in values) if values else None
    if dc_val is not None:
        return abs(dc_val)
    return 0.0 if saw_ac else None


_PARAM_ASSIGN_RE = re.compile(r"(\w+)\s*=\s*([^\s{}(),]+)")
_PARAM_REF_RE = re.compile(r"\{(\w+)\}\Z")


def _resolve_param_ref(tok: str, params: dict[str, float]) -> str:
    """A ``{name}`` reference to a literal ``.param`` constant becomes its
    value; any other token passes through unchanged."""
    m = _PARAM_REF_RE.match(tok)
    if m and m.group(1).lower() in params:
        return str(params[m.group(1).lower()])
    return tok


def parse_source_amplitudes(netlist_text: str) -> dict[str, float]:
    """Peak drive |V| of each independent voltage source in a deck, or ``{}``.

    Supply rails are V-cards too, so ``max()`` over the result is the deck's
    excitation scale — the reference the source-relative ``extreme_value``
    trigger compares node voltages against. Handles DC, SIN/SINE, PULSE, EXP,
    PWL, SFFM and AM specs, bare ``5V`` unit tails, and simple ``{name}``
    references to literal ``.param`` constants. The deck is read as the
    simulator reads it (``spice_lex.lex_deck``): a card continued on ``+``
    lines is one card, a comment is no part of it, and neither the title nor
    a card after ``.END`` is read.

    All-or-nothing: if ANY V-card cannot be bounded (behavioral, unresolvable
    ``{expr}``, a spec cut short, a card that cannot be read), the whole
    result is ``{}`` and the trigger stays disarmed — the dropped card might
    have been the deck's largest source, and a max() over the remainder would
    state a false "largest independent voltage source" fact. Quieter, never
    wrong.
    """
    cards = lex_deck(netlist_text).cards

    # Literal .param constants, for resolving {name} source values — the
    # common parameterized-rail idiom (.param vdd=12 / V1 vdd 0 {vdd}).
    # Non-numeric params (expressions) are simply absent from the map.
    params: dict[str, float] = {}
    for card in cards:
        if card.kind == "instance" or not card.body.lstrip().lower().startswith(".param"):
            continue
        for name, value in _PARAM_ASSIGN_RE.findall(card.body):
            try:
                params[name.lower()] = parse_spice_value(value)
            except ValueError:
                continue

    out: dict[str, float] = {}
    for card in cards:
        if card.kind != "instance" or not card.name or card.name[0] not in "Vv":
            continue
        line = read_instance(card)
        if line is None or len(line.nodes) < 2 or (line.value is None and line.source is None):
            # Unreadable, or a source that plays a .wav file, whose second word
            # is a node: it might be the largest source.
            return {}
        # The value is the source spec (``DC 5``, ``SIN(0 1 1k)``); its own
        # parameters after it (``Rser=1``, ``AC 2``) are never a drive level.
        # A source with no value drives nothing, an ``AC 1`` read as such.
        spec = line.value if line.value is not None else " ".join(line.own_words)
        tokens = spec.replace("(", " ").replace(")", " ").replace(",", " ").split()
        if not tokens:
            continue
        amp = _v_card_amplitude([_resolve_param_ref(tok, params) for tok in tokens])
        if amp is None or not math.isfinite(amp):
            return {}  # an unbounded V-card poisons the max — disarm entirely
        if amp > 0:
            out[line.ref] = amp
    return out


def _first_directive(netlist_text: str, head: str) -> list[str] | None:
    """The words of a deck's first ``head`` directive (``.tran``, ``.ac``)
    that the simulator reads, its name first (``directive_args``); None when
    it has none, or when that card cannot be read."""
    for card in lex_deck(netlist_text).cards:
        if card.kind == "directive" and directive_head(card) == head:
            try:
                return [head, *directive_args(card)]
            except SpiceLexError:
                return None
    return None


def _read_deck(netlist: Path, parse: Callable[[str], _T | None]) -> _T | None:
    """``parse`` of the deck at ``netlist``; None when it cannot be read."""
    try:
        return parse(read_spice_text(netlist))
    except OSError:
        return None


def tran_max_step(netlist_text: str) -> float | None:
    """The maximum time step a deck's first ``.tran`` asks for, its fourth
    number (``.tran <Tstep> <Tstop> <Tstart> <Tmax>``). None when the card
    gives none, or a value that is not a number, or the deck has no ``.tran``."""
    tokens = _first_directive(netlist_text, ".tran")
    numbers = leading_numeric_tokens(tokens[1:5]) if tokens else []
    return numbers[3] if len(numbers) == 4 and numbers[3] > 0 else None


def deck_ngspice_interp(netlist: Path) -> tuple[bool | None, str | None]:
    """Whether the deck at ``netlist`` sets ngspice's ``interp`` option
    (``ngspice_driver.interp_option``) on a card ngspice reads
    (``ngspice_driver.read_option_cards``), in the deck or a file it
    ``.include``s.

    ``(True, None)`` when one does; ``(False, None)`` when every file the deck
    reads was read and no card it reads does; ``(None, why)`` otherwise: an
    option card setting it in a file read through ``.lib``, which part of such
    a file ngspice reads turning on its mode (a section, or the whole file);
    a ``.control`` block, which can set it as a command; a file that could not
    be read or lies deeper than ``deck_staging.DEFAULT_INCLUDE_DEPTH``."""
    files: list[EditCards] = []
    through_lib: list[bool] = []
    unread: str | None = None
    pending: list[tuple[Path, int, bool]] = [(netlist, 0, False)]
    seen: set[Path] = set()
    # Which file a name is does not turn on the mode.
    reader = LibraryReader("ngspice", "")
    while pending:
        path, depth, lib = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        try:
            lexed = lex_for_edit(read_spice_text(path), deck=depth == 0)
            references = scan_include_references(lexed.read, path, family="ngspice", depth=depth)
        except (OSError, SpiceLexError):
            unread = unread or f"the file {path.name} could not be read"
            continue
        files.append(lexed)
        through_lib.append(lib)
        if any(card.kind == "control" for card in lexed.read):
            unread = unread or "a .control block can set it as a command, and is not read here"
        for reference in references:
            located = locate_reference(
                path,
                reference.raw_path,
                reader,
                head=reference.head,
                deck=None if depth == 0 else netlist,
            )
            target = located.card_file
            if located.refused is not None:
                unread = unread or located.refused
            elif target is None:
                unread = unread or f"the file {reference.raw_path} the deck reads was not found"
            elif depth + 1 > DEFAULT_INCLUDE_DEPTH:
                unread = unread or (
                    f"the file {reference.raw_path} is more than {DEFAULT_INCLUDE_DEPTH} "
                    "includes deep, and is not read here"
                )
            else:
                pending.append((target, depth + 1, lib or reference.head == ".lib"))
    for index, card in read_option_cards(files):
        sets = interp_option(card)
        if sets is None:
            unread = unread or "an option card could not be read"
        elif sets and through_lib[index]:
            unread = unread or (
                "an option card in a file the deck reads through .lib sets it, and "
                "whether ngspice reads that card turns on the section and the mode"
            )
        elif sets:
            return True, None
    return (None, unread) if unread else (False, None)


def one_ac_frequency(netlist_text: str) -> float | None:
    """The one frequency a deck's first ``.ac`` names as ``.ac list <f>``: the
    frequency of a stepped ``.ac`` at one frequency, which its raw does not
    store (``result_kinds.STEPPED_AC_ONE_FREQUENCY``, recorded as
    ``raw/step_ac_one_freq``). None for any other form, or a value that is not
    a number."""
    tokens = _first_directive(netlist_text, ".ac")
    if tokens is None or len(tokens) != 3 or tokens[1].casefold() != "list":
        return None
    numbers = leading_numeric_tokens(tokens[2:])
    return numbers[0] if numbers and numbers[0] > 0 else None


#: Each deck's ``one_ac_frequency``, kept while the deck is unchanged: a
#: stepped run asks it once for every step it reads.
_ONE_AC_FREQUENCIES: FileCache[float | None] = FileCache(maxsize=64)


def deck_one_ac_frequency(netlist: Path) -> float | None:
    """``one_ac_frequency`` of the deck at ``netlist``; None when it cannot be read."""
    return _ONE_AC_FREQUENCIES.get(netlist, lambda path: _read_deck(path, one_ac_frequency))


#: Each deck's ``tran_max_step``, kept while the deck is unchanged.
_TRAN_MAX_STEPS: FileCache[float | None] = FileCache(maxsize=64)


def deck_tran_max_step(netlist: Path) -> float | None:
    """``tran_max_step`` of the deck at ``netlist``; None when it cannot be read."""
    return _TRAN_MAX_STEPS.get(netlist, lambda path: _read_deck(path, tran_max_step))


@dataclass(frozen=True)
class DcSweep:
    """The one ``.dc`` card of a deck. ``asked`` is how many values it asks
    for, ``start`` and every ``step`` after it; None for a card of a form no
    recording shows (:func:`dc_sweep`), whose values are not known."""

    text: str
    source: str
    start: float = 0.0
    step: float = 0.0
    asked: int | None = None

    def value(self, index: int) -> float:
        """The sweep's value ``index``, without the last digits adding up steps
        leaves: ``0.6`` for ``0 + 6 * 0.1``."""
        digits = 9 - math.floor(math.log10(self.step))
        return round(self.start + index * self.step, digits) + 0.0


#: How far from a whole number of steps a ``.dc`` card's range can be, as a
#: share of its step, and still be divided by it: what reading and dividing
#: decimals leaves. A step that does not divide the range (``0 1 0.3``) has no
#: recording that shows its last value.
_STEP_DIVIDES = 1e-6


def dc_sweep(netlist_text: str) -> DcSweep | None:
    """The ``.dc`` card of a deck; None when the simulator reads none, or more
    than one. LTspice stops on a deck with two analyses, in an ``.include``
    too, so a finished sweep's deck has no second one.

    Its values are given for the one form recorded, ``.dc <source> <start>
    <stop> <step>``: a voltage or current source, three numbers, ascending,
    the step dividing the range (every deck of the recordings that sweeps:
    ``raw/dc``, ``raw/step_dc``, ``raw/trace_grid_section_dc``)."""
    cards = [
        card
        for card in lex_deck(netlist_text).cards
        if card.kind == "directive" and directive_head(card) == ".dc"
    ]
    if len(cards) != 1:
        return None
    try:
        args = directive_args(cards[0])
    except SpiceLexError:
        return None
    text = " ".join([".dc", *args])
    unknown = DcSweep(text, args[0] if args else "")
    numbers = leading_numeric_tokens(args[1:])
    if len(args) != 4 or len(numbers) != 3 or args[0][0] not in "VvIi":
        return unknown
    start, stop, step = numbers
    if not all(map(math.isfinite, numbers)) or step <= 0 or stop <= start:
        return unknown
    steps = (stop - start) / step
    if not math.isfinite(steps) or abs(steps - round(steps)) > _STEP_DIVIDES:
        return unknown
    return DcSweep(text, args[0], start, step, round(steps) + 1)


#: Each deck's ``dc_sweep``, kept while the deck is unchanged.
_DC_SWEEPS: FileCache[DcSweep | None] = FileCache(maxsize=64)


def deck_dc_sweep(netlist: Path) -> DcSweep | None:
    """``dc_sweep`` of the deck at ``netlist``; None when it cannot be read."""
    return _DC_SWEEPS.get(netlist, lambda path: _read_deck(path, dc_sweep))


#: How far a stored sweep value can be from the value of the card it is, as a
#: share of the card's step. LTspice stores the axis as doubles, so a value
#: differs from the card's by rounding alone (``0.30000000000000004`` for 0.3,
#: ``log/dc_sweep_fails_part_way`` on both builds), and more where many steps
#: were added up. A share of the step, and not ``format.same_value``'s of the
#: value: that has no width at 0, where a sweep from -1 can store 1e-16, and
#: is wider than a small step far from 0. A hundredth is far above any
#: rounding and far below the half step where a value could be either of two.
_ON_GRID = 0.01

#: How many missing sweep values a reply names.
_MISSING_SHOWN = 20

#: Why which values have no point is not known (``SweepValuesMissing.reason``).
WHICH_VALUES_UNKNOWN: dict[str, str] = {
    "deck_not_known": "the deck is not known here",
    "card_not_in_deck": "the deck's own text holds no single .dc card",
    "form_not_recorded": "this form of .dc has no recording",
    "stepped": "the run is stepped",
    "values_not_of_card": "the results hold values the deck's .dc card does not ask for",
    "part_read": "this read holds part of the sweep's axis",
    "results_not_read": "this read did not read the results file",
}


@dataclass(frozen=True)
class SweepValuesMissing:
    """The values of a DC sweep with no point in its results: ``total`` of
    them. ``sweep`` and the first of the ``values`` where which is known, else
    ``reason``, a key of :data:`WHICH_VALUES_UNKNOWN`."""

    total: int
    sweep: DcSweep | None = None
    values: tuple[float, ...] = ()
    reason: str | None = None

    def missing(self) -> dict[str, Any]:
        """The values as an observation's evidence gives them."""
        return {**({"values": list(self.values)} if self.values else {}), "total": self.total}


def sweep_values_missing(
    raw: DecodedRaw | None,
    deck: Path | None,
    logs: DecodedLog | None,
    producer: Producer,
    *,
    part_read: bool = False,
) -> SweepValuesMissing | None:
    """Which values of an LTspice DC sweep its results hold no point at; None
    when none is missing, and when nothing says that one is. LTspice goes on
    past a value it finds no operating point for, writes no point for it and
    ends as any run does (``log/dc_sweep_fails_part_way``, both builds).

    The one answer, and only ``services.sweep_values_without_a_point`` asks
    it, which knows whether the plot is a DC sweep whose run is not said to have
    stopped, and finds the deck and the producer. ``part_read``: ``raw`` holds
    a window of the axis.

    - Where the deck's card is of the recorded form (:func:`dc_sweep`) and
      every stored value is one it asks for, the missing ones are those not
      stored. Of a stepped plot this says only that none is missing: no
      recording shows how its steps are told apart when one lacks a value.
    - Else, on a recorded build, how many: the line it writes once for each
      value it gave up on (``log_conditions.operating_points_not_found``).

    ngspice stops a sweep at the first value it cannot solve, and a ``.control``
    script of it can sweep otherwise than the deck's card; no other simulator
    has a recording. Blocking: it may read the deck."""
    if producer.family != "ltspice":
        return None
    given_up = _values_given_up(logs, producer)
    if raw is None and not given_up:
        return None
    # Imported here: the raw decoder imports the raw parser, which imports this module.
    from ltspice_mcp.lib.decoded_raw import stepped

    sweep = deck_dc_sweep(deck) if deck is not None else None
    if deck is None or (sweep is None and _read_deck(deck, len) is None):
        reason = "deck_not_known"
    elif sweep is None:
        reason = "card_not_in_deck"
    elif sweep.asked is None:
        reason = "form_not_recorded"
    elif raw is None:
        reason = "results_not_read"
    elif part_read:
        reason = "part_read"
    else:
        steps = list(raw.get_steps())
        if all(
            (held := _values_held(sweep, raw, step)) is not None and held.size == sweep.asked
            for step in steps
        ):
            return None
        if stepped(raw.descriptor):
            reason = "stepped"
        elif len(steps) != 1 or (held := _values_held(sweep, raw, steps[0])) is None:
            reason = "values_not_of_card"
        else:
            # The first missing ones are among as many values as are held and shown.
            first = np.arange(min(sweep.asked, held.size + _MISSING_SHOWN))
            absent = np.setdiff1d(first, held, assume_unique=True)[:_MISSING_SHOWN]
            values = tuple(sweep.value(index) for index in absent.tolist())
            return SweepValuesMissing(sweep.asked - held.size, sweep, values)
    return SweepValuesMissing(given_up, reason=reason) if given_up else None


def _values_given_up(logs: DecodedLog | None, producer: Producer) -> int:
    """How many operating points the log of a recorded build says LTspice gave
    up on; 0 where the log was not read or the build has no recording."""
    if logs is None or logs.section("diagnostics")["status"] != "parsed":
        return 0
    rules, coverage = rules_for(producer)
    if coverage is not None:
        return 0
    return operating_points_not_found(logs.section("diagnostics")["value"]["conditions"], rules)


def _values_held(sweep: DcSweep, raw: DecodedRaw, step: int) -> np.ndarray | None:
    """The values of ``sweep`` one step of ``raw`` holds a point at, by index,
    each once and in order; None when it holds any other value, or sweeps
    another source."""
    axis = raw.descriptor.axis
    if axis is None or axis.name.casefold() != sweep.source.casefold():
        return None
    assert sweep.asked is not None
    stored = np.real(np.asarray(raw.get_axis(step))).astype(float)
    index = np.rint((stored - sweep.start) / sweep.step)
    on_grid = (
        (np.abs(stored - (sweep.start + index * sweep.step)) <= _ON_GRID * sweep.step)
        & (index >= 0)
        & (index < sweep.asked)
    )
    return np.unique(index.astype(np.int64)) if on_grid.all() else None


def sweep_values_missing_observation(
    runs: Sequence[tuple[Mapping[str, Any], SweepValuesMissing]],
    *,
    read_log: str | None = None,
    run_cap: int | None = None,
) -> Observation:
    """What a read says of the values :func:`sweep_values_missing` found, of
    one run or of several that share a card or a reason, each with what names
    it (``run``, its label, and a job's ``case_id``).
    ``read_log`` is the sentence that names the call that reads what the log
    says of them. With ``run_cap`` the evidence names the runs, up to that
    many, and where the runs lack different values, each run's in ``held``.
    The one wording of every route."""
    first = runs[0][1]
    alike = all(found == first for _, found in runs)
    many = len(runs) > 1
    evidence: dict[str, Any] = {}
    if first.sweep is not None:
        evidence = {"card": first.sweep.text, "asked": first.sweep.asked}
        lacking = "at some of them; each run's are in evidence.held."
        if alike:
            named = ", ".join(f"{value:.15g}" for value in first.values)
            more = first.total - len(first.values)
            lacking = f"at {first.total} of them: {named}{f' and {more} more' if more else ''}."
            evidence["missing"] = first.missing()
        whose = f"the results of each of these {len(runs)} runs" if many else "the results"
        detail = (
            f"The sweep `{first.sweep.text}` asks for {_counted(first.sweep.asked or 0, 'value')}, "
            f"and {whose} hold no point {lacking}{f' {read_log}' if read_log else ''}"
        )
    else:
        assert first.reason is not None
        count = _counted(first.total, "value") if alike else "some values"
        whose = f"the DC sweep of each of these {len(runs)} runs" if many else "this DC sweep"
        each = "" if alike else " How many of each run's is in evidence.held."
        detail = (
            f"LTspice found no operating point for {count} of {whose}, and the results hold no "
            f"point there.{each} Which values is not known, because "
            f"{WHICH_VALUES_UNKNOWN[first.reason]}. Compare the points with the deck's .dc card."
        )
        evidence = {**(first.missing() if alike else {}), "reason": first.reason}
    if run_cap is not None:
        evidence["runs"] = [run["run"] for run, _ in runs[:run_cap]]
        evidence["run_count"] = len(runs)
        if not alike:
            evidence["held"] = [
                {**run, "missing": found.missing()} for run, found in runs[:run_cap]
            ]
    return Observation(
        code="sweep_values_missing", kind="coverage", detail=detail, evidence=evidence
    )


def compressed_transient(raw: DecodedRaw) -> bool:
    """Whether ``raw`` is an LTspice transient saved with waveform compression
    on, the plot ``coarse_compressed_waveform`` judges. LTspice adds
    ``nocompression`` to a transient's flags when compression is off
    (``raw/compress_*``). The flag shows the setting, not that points were
    dropped: LTspice 26 stores every point of ``raw/compress_1mv`` with it on.

    It reads the decoded plot, its dialect established, so it answers for the
    plot a read holds. ``raw_parser.may_hold_compressed_transient`` asks the
    same of the header alone, before anything is decoded, and answers True
    where it cannot tell, so a recipe that reads only the log decodes the raw
    only when it may need to. The two differ on purpose: one is a cheap,
    conservative pre-check, this is the answer."""
    descriptor = raw.descriptor
    return (
        descriptor.dialect == "ltspice"
        and descriptor.analysis == "transient"
        and not any(flag.lower() == "nocompression" for flag in raw.header.flags)
    )


def coarse_compressed_waveform(
    raw: DecodedRaw, *, max_step: float | None = None
) -> dict[str, float] | None:
    """The first step of a compressed LTspice transient whose widest gap
    between stored points spans more than a twentieth of its time, and more
    than ``max_step``, the step its deck asked the solver not to exceed: the
    step, its points and span, and where the gap lies. None for any other
    plot. A gap no wider than the deck's own maximum step is what it asked for.

    """
    if not compressed_transient(raw):
        return None
    try:
        for step in raw.get_steps():
            times = np.asarray(raw.get_axis(step))
            if times.size < 2:
                continue
            span = float(times[-1] - times[0])
            gaps = np.diff(times)
            widest = int(np.argmax(gaps))
            # A stored time can round past the step by a few parts in a billion.
            limit = max(span * _COARSE_GAP_SHARE, (max_step or 0.0) * (1 + 1e-6))
            if span > 0 and gaps[widest] > limit:
                return {
                    "step": step,
                    "points": times.size,
                    "span_s": span,
                    "gap_from_s": float(times[widest]),
                    "gap_to_s": float(times[widest + 1]),
                }
    except ResultError:
        return None  # step boundaries unresolved: no step to read
    return None


#: What the recordings show of LTspice's own ``.meas`` on a compressed
#: transient, by build (``raw/compress_1mv`` and ``raw/compress_1mv_off``).
_XVII_MEAS = (
    "LTspice XVII's own .meas results read points its raw does not hold: in a recorded "
    "RC charge they came within 0.25% of the uncompressed run's, while a trapezoid "
    "average over the 13 stored points was 0.41%, and interpolation at 1 ms 1.15%, "
    "below them. LTspice 26 stored every point of the same run."
)


def eight_bit_names_observation(
    plots: Sequence[tuple[str, RawPlotHeader]], *, run_cap: int
) -> Observation | None:
    """The observation for the plots, each with its run's label, whose header
    was read as 8-bit text (``raw_header.header_text_codec``) and whose
    variable names hold a byte above 0x7F, which a name shown here reads as
    Windows-1252: the first such run's names, up to ``run_cap`` of them, and
    up to ``run_cap`` labels. None when no plot is one. A title alone that
    needed the 8-bit reading says nothing, as a deck of the same bytes says
    nothing (``encoding.eight_bit_reading_note``)."""
    found: list[tuple[str, list[str], str]] = []
    for label, header in plots:
        names = [v.name for v in header.variables if not v.name.isascii()]
        note = eight_bit_reading_note(
            "".join(names).encode(), header.text_codec, of="results file's header"
        )
        if note is not None:
            found.append((label, names, note))
    if not found:
        return None
    label, names, note = found[0]
    labels = [run for run, _, _ in found]
    return Observation(
        code="eight_bit_names",
        kind="provenance",
        detail=note,
        evidence={
            "run": label,
            "names": names[:run_cap],
            "name_count": len(names),
            "runs": labels[:run_cap],
            "run_count": len(labels),
        },
    )


def _counted(count: int, noun: str) -> str:
    """``count`` and ``noun``, the noun plural unless the count is 1."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def results_tail_not_read_observation(
    plots: Sequence[tuple[str, RawPlotHeader]], *, run_cap: int
) -> Observation | None:
    """The observation for the results files, each by its file name with the
    header of a plot a read took from it, whose last plot holds bytes that
    were not read (``raw_header.readable_points``): what the first such file
    holds after the points read, and up to ``run_cap`` file names. None when
    no file holds any. A read of part of the axis or of some signals says it
    too: the bytes are a fact of the file, not of the points a read keeps."""
    found = [(name, header) for name, header in plots if header.bytes_not_read > 0]
    if not found:
        return None
    name, header = found[0]
    declared = header.declared_points if header.declared_points is not None else 0
    unread = header.bytes_not_read
    evidence: dict[str, Any] = {"declared_points": declared, "bytes_not_read": unread}
    if declared == 0:
        evidence["points_read"] = header.point_count
        read = header.point_count
        detail = (
            f"{name}'s plot declares no point; {_counted(read, 'whole point')} after its "
            f"header {'was' if read == 1 else 'were'} read, and the "
            f"{_counted(unread, 'byte')} after {'it' if read == 1 else 'them'} "
            f"{'was' if unread == 1 else 'were'} not."
        )
    else:
        detail = (
            f"{name}'s plot declares {_counted(declared, 'point')}; "
            f"{'it was' if declared == 1 else 'they were'} read, and the "
            f"{_counted(unread, 'byte')} after {'it' if declared == 1 else 'them'} "
            f"{'was' if unread == 1 else 'were'} not."
        )
    if len(found) > 1:
        evidence["files"] = [file for file, _ in found[:run_cap]]
        evidence["file_count"] = len(found)
    return Observation(code="results_tail_not_read", kind="coverage", detail=detail, evidence=evidence)


def compressed_xvii_observation(labels: Sequence[str], *, run_cap: int) -> Observation:
    """The observation for LTspice XVII transient runs, each by its label,
    whose samples a read took from a raw saved with waveform compression on
    (``services.compression_drops_points``) and not already said to be coarse
    (``coarse_waveform_observation``)."""
    return Observation(
        code="compressed_transient",
        kind="value",
        detail=(
            f"{len(labels)} LTspice XVII transient run(s) read here were saved with "
            "waveform compression on, which in every recorded XVII run stored fewer "
            "points than it computed, so a value read from the samples is interpolated "
            f"across points the raw does not hold. {_XVII_MEAS} '.options plotwinsize=0' stores every "
            "point."
        ),
        evidence={"runs": list(labels[:run_cap]), "run_count": len(labels)},
    )


def coarse_waveform_observation(
    coarse: Sequence[tuple[str, Mapping[str, float]]], *, run_cap: int
) -> Observation:
    """The observation for the transient runs ``coarse_compressed_waveform``
    found coarse, each with its label: the first one's evidence, and up to
    ``run_cap`` labels."""
    label, first = coarse[0]
    span = first["span_s"]
    gap = first["gap_to_s"] - first["gap_from_s"]
    labels = [label for label, _ in coarse]
    return Observation(
        code="coarse_compressed_waveform",
        kind="value",
        detail=(
            f"{len(labels)} LTspice transient run(s) read here were saved with "
            f"waveform compression on and store few points. In {label}, "
            f"{first['points']:.0f} points span {span:.3g} s, and the widest gap "
            f"between two, from {first['gap_from_s']:.3g} s to "
            f"{first['gap_to_s']:.3g} s, is {gap / span:.0%} of that time. A value "
            f"read between stored points is interpolated across the gap. {_XVII_MEAS} "
            "'.options plotwinsize=0' stores every point."
        ),
        evidence={
            "run": label,
            **first,
            "runs": labels[:run_cap],
            "run_count": len(labels),
        },
    )


def deck_observation_inputs(
    netlist: Path,
) -> tuple[dict[str, list[str]] | None, dict[str, float] | None]:
    """Read a deck once and parse both observation inputs derived from it:
    the requested ``.meas``/``.four`` names (reconciliation) and the
    independent voltage-source amplitudes (source-relative trigger).

    The one call every summary path shares, so run-completion and later
    re-inspection feed the surfacer identically. ``(None, None)`` when the
    deck can't be read. Kept while the deck is unchanged, since a summary of
    each run, and of each step, asks again; each caller gets its own copy.
    """
    requested, amplitudes = _OBSERVATION_INPUTS.get(netlist, _observation_inputs)
    return (
        None if requested is None else {kind: list(names) for kind, names in requested.items()},
        None if amplitudes is None else dict(amplitudes),
    )


def _observation_inputs(
    netlist: Path,
) -> tuple[dict[str, list[str]] | None, dict[str, float] | None]:
    try:
        text = read_spice_text(netlist)
    except OSError:
        return None, None
    return parse_requested_outputs(text), parse_source_amplitudes(text)


#: Each deck's ``deck_observation_inputs``, kept while the deck is unchanged.
_OBSERVATION_INPUTS: FileCache[tuple[dict[str, list[str]] | None, dict[str, float] | None]] = (
    FileCache(maxsize=64)
)


def relay_observations(summary: dict, said: Sequence[Mapping[str, Any]] = ()) -> list[Observation]:
    """Promote the simulator's own error diagnostics to surfaced observations.

    These are the highest-authority facts — the simulator classified them, we
    only relay. They are also the gap (b) fix: a ``completed`` run with a
    ``singular matrix`` line now surfaces it prominently instead of leaving it
    buried in ``errors`` while the headline says success.

    Each carries the ``severity`` the simulator wrote on its line, read off
    the run's condition that holds it (``said``, the run row's diagnostics),
    or none where no condition names one: a line relayed without its
    condition (a solve-failure line) carries none rather than one the server
    made up.
    """
    severity = {
        line["text"]: line["severity"]
        for c in said
        for line in said_lines(c)
        if isinstance(line.get("severity"), str)
    }

    def with_severity(item: Observation, text: str) -> Observation:
        if text in severity:
            item["severity"] = severity[text]
        return item

    obs: list[Observation] = []
    # An error that names a ``.meas`` is relayed once, as the measurement that
    # failed (below), not again as a log line.
    seen: set[str] = set()
    measured = {
        str(entry.get("raw_block"))
        for entry in summary.get("meas_errors", []) or []
        if isinstance(entry, dict)
    }
    for err in summary.get("errors", []) or []:
        first_line = err.splitlines()[0] if err else err
        if err in measured or first_line in seen:
            continue
        seen.add(first_line)
        obs.append(
            with_severity(
                {
                    "code": "log_error",
                    "kind": "relay",
                    "detail": first_line,
                    "evidence": {"log": err},
                },
                err,
            )
        )
    for entry in summary.get("meas_errors", []) or []:
        directive = entry.get("directive", "") if isinstance(entry, dict) else str(entry)
        obs.append(
            with_severity(
                {
                    "code": "meas_parse_error",
                    "kind": "relay",
                    "detail": f".meas failed to parse: {directive}",
                    "evidence": entry if isinstance(entry, dict) else {"directive": directive},
                },
                str(entry.get("raw_block", "")) if isinstance(entry, dict) else "",
            )
        )
    return obs


#: The codes of what a run's case observed that every read of its results by
#: job repeats (``services.experiment_run_context``): facts about what the
#: raw holds, or how its names are spelled, which a read of one signal would
#: otherwise not see. ``partial_raw`` (a stopped run's kept raw) is added to
#: the read by ``services.partial_raw_observation`` itself.
READ_BY_JOB = frozenset(
    {"subcircuit_nodes_not_saved", "raw_names_disagree", "saves_not_stored"}
)

#: Every other code a run's case can carry, and why a read of the run by job
#: does not repeat it. A case's observations are on the job's receipt
#: (``run_experiments``, ``jobs``); ``tests/test_replies_name_what_they_left_out.py``
#: fails a code a case can carry that is on neither list.
NOT_READ_BY_JOB: Mapping[str, str] = {
    # What the run did, which its receipt says and no read of the raw changes.
    "control_write_injected": "how the run was launched; the raw it wrote is read as written",
    "late_simulator_exit": "when the simulator exited; the raw it left is read as written",
    "kill_unconfirmed": "a run with no confirmed exit leaves no raw a read takes",
    "kill_attempt_failed": "a failed kill attempt; the run's raw, if any, is read as written",
    "partial_progress": "how far a stopped run got; partial_raw says it of the raw a read takes",
    "run_progress": "how far a running case has got, said only while it runs",
    # What the run's log says; a read of the raw does not read the log.
    "logopinfo_withheld": (
        "the log's device table, not the raw: every read of that table by job "
        "gives it with an empty table (services.device_table_unread), and no other read"
    ),
    "native_log_output": "a run that wrote no raw, so no read of a raw by job is made",
    "missing_required_raw": "a run that wrote no raw, so no read of a raw by job is made",
    "ngspice_mode_unverified": (
        "how ngspice read the deck, which the server's deck models use; the raw's traces "
        "are read as the raw spells them"
    ),
    "include_mode_not_checked": (
        "how the server read an included file before the run; the raw holds what ngspice "
        "made of it, and is read as written"
    ),
    # Where the deck came from; the staged copy is what ran.
    "circuit_id_derived": "how the circuit was named, not what its run wrote",
    "micro_sign_folded": "how the staged deck spells a suffix, not what its run wrote",
    "value_read_otherwise": "how another build reads the source, not what its run wrote",
    "live_include": "which input the run read live, not what its run wrote",
    "live_data_file": "which input the run read live, not what its run wrote",
    "library_file_read": "which library file staging read for a card, not what its run wrote",
    "source_unavailable_after_staging": "the source after staging; the staged copy ran",
    "source_modified_after_staging": "the source after staging; the staged copy ran",
}


def saves_not_stored(
    saves: SaveList,
    traces: Sequence[tuple[str, str | None]],
    naming: Naming,
    *,
    circuit: str,
) -> Observation | None:
    """Name each entry of a deck's ``.save`` list (``saves``, from
    ``lint_rules.save_list``, the reading the lint makes before the run) that
    the run's results do not hold, and each this check could not settle; None
    when every entry is held.

    ``traces`` is the raw's first plot (``raw_parser.first_plot_traces``),
    each read as ``naming`` writes a raw (``device_names.trace_keys``). An
    entry is not stored where the reader is known to store nothing for it (an
    ngspice ``.save`` of a colon path, another LTspice build's spelling, both
    measured or recorded), or where it is a node voltage whose trace the raw
    lacks. A current or device value the raw does not hold under the ``.save``'s
    own spelling (ngspice writes ``v1#branch`` for ``i(v1)``), an entry whose
    reading is not established, and a pattern (``V(x1:*)``) are not checked:
    which name the run would store is not established, so none is guessed."""
    # Read as a deck's run names them, each instance its card, as the .save
    # entries are the deck's own names: a sheet's export is a deck too, whose
    # card XMB1 XVII writes mb1 (export/sheet_part_names).
    stored = {
        key for name, _ in traces for key in trace_keys(name, xvii=naming.xvii, schematic=False)
    }
    missing: list[dict[str, str]] = []
    unchecked: list[dict[str, str]] = []
    if naming.family not in ("ltspice", "ngspice"):
        # No recording or live run shows what this simulator's .save stores
        # (Xyce's .SAVE writes an initial-condition file), so nothing is
        # said to be missing.
        reason = (
            f"what {naming.family or 'this simulator'}'s .save stores is not recorded"
        )
        entries = [text for text, _ in saves.entries] + list(saves.patterns)
        if saves.unreadable:
            entries.append(".save")
        if not entries:
            return None
        return Observation(
            code="saves_not_stored",
            kind="coverage",
            detail=f"{circuit}: not checked against the results: .save {', '.join(entries)}.",
            evidence={
                "circuit": circuit,
                "not_checked": [{"save": text, "reason": reason} for text in entries],
            },
        )
    if saves.unreadable:
        unchecked.append({"save": ".save", "reason": "a .save card could not be read"})
    for text, signal in saves.entries:
        if signal.key is not None:
            if signal.key in stored:
                continue
            if signal.key[0] == "v":
                missing.append(
                    {"save": text, "reason": f"the results hold no trace that {text} names"}
                )
            else:
                unchecked.append(
                    {
                        "save": text,
                        "reason": (
                            "which name the run stores for a current or a device value is "
                            "not established, and the results hold none spelled as the "
                            ".save spells it"
                        ),
                    }
                )
        elif not signal.established:
            unchecked.append({"save": text, "reason": signal.why or "not established"})
        elif (
            saves.includes
            and naming.family == "ltspice"
            and signal.spelled is None
            and not signal.voids_save
        ):
            unchecked.append(
                {
                    "save": text,
                    "reason": (
                        "the deck reads other files, whose subcircuit instances this check "
                        f"did not read ({signal.why})"
                    ),
                }
            )
        else:
            missing.append({"save": text, "reason": signal.why or "it stores nothing"})
    for pattern in saves.patterns:
        unchecked.append(
            {"save": pattern, "reason": "which signals a pattern saves is not recorded"}
        )
    if not missing and not unchecked:
        return None
    parts = []
    if missing:
        names = ", ".join(item["save"] for item in missing)
        parts.append(
            f"{circuit}: the run's results hold nothing for .save {names}, so a .meas "
            "or a read of it gives no value."
        )
    if unchecked:
        names = ", ".join(item["save"] for item in unchecked)
        parts.append(f"Not checked against the results: .save {names}.")
    evidence: dict[str, Any] = {"circuit": circuit}
    if missing:
        evidence["not_stored"] = missing
    if unchecked:
        evidence["not_checked"] = unchecked
    return Observation(
        code="saves_not_stored", kind="coverage", detail=" ".join(parts), evidence=evidence
    )


def subcircuit_nodes_not_saved(
    flat: FlatNetlist,
    traces: Sequence[tuple[str, str | None]],
    naming: Naming,
    *,
    saves: int,
    save_refused: bool | None,
    circuit: str,
) -> Observation | None:
    """Say that a run's raw holds no node inside the deck's subcircuits, or
    None.

    It applies where the deck calls a subcircuit whose body has a net that is
    not a port (``flat``, from ``netlist_graph.flatten_graph``, names such a
    net ``<instance path>/<net>``) and no trace of ``traces`` (the raw's first
    plot, as ``raw_parser.first_plot_traces`` reads it) is a node voltage
    inside any instance it calls, its path read as ``naming`` writes a raw
    (``device_names.trace_keys``). A deck whose subcircuits have only ports
    (``raw/op_subckt``) is never said to miss one.

    The causes are the recorded ones: what the deck's ``.save`` cards name
    (``saves``, how many it has), or that LTspice refused one
    (``save_refused``, from the run's own log, None where that was not read)
    and saved as if the deck had none (``raw/save_subckt_names`` on XVII), and,
    on LTspice, the "Save subcircuit node voltages" setting, off by default
    (``raw/subckt_names_tran`` and its ``_saved`` recording, on LTspice 26 and
    XVII). A ``.save`` with
    a wildcard, ``V(x1:*)``, saves that instance's nodes on LTspice 26, and
    XVII refuses the card (``raw/save_subckt_wildcard``). Whether a deck can
    turn the setting on is not recorded, and the detail does not claim it."""
    inner: list[tuple[DevicePath, str]] = []
    holding: set[str] = set()
    for call in flat.calls:
        # The nets by the prefix flattening gives them, and the instances
        # counted so (``XA`` and ``X§A`` are two); each instance by its path
        # as a raw names it, without the ``§`` (``device_names``).
        prefix = inner_net_prefix(call.written)
        path = split_path(call.ref)
        nets = [(path, net[len(prefix) :]) for net in sorted(flat.nets) if net.startswith(prefix)]
        if nets:
            holding.add(prefix)
        inner.extend(nets)
    if not inner:
        return None
    instances = {split_path(call.ref) for call in flat.calls}
    for name, declared in traces:
        if not is_node_voltage(name, declared or None):
            continue
        # As a deck's run names it, each instance its card: ``calls`` are the
        # deck's own cards (see saves_not_stored).
        ((_, path),) = trace_keys(name, xvii=naming.xvii, schematic=False)
        if len(path) > 1 and path[:-1] in instances:
            return None
    scope, net = inner[0]
    example = f"V({spelled_name(scope, net, naming)})"
    causes = []
    refusal = '("Invalid .save command. Just saving everything...")'
    if saves and save_refused is None and naming.family == "ltspice":
        causes.append("the deck's .save cards, if LTspice took them: the run's log was not read")
    elif saves == 1 and save_refused:
        causes.append(
            f"LTspice refused the deck's .save {refusal} and saved as if the deck had none"
        )
    elif saves and save_refused:
        causes.append(
            f"LTspice refused a .save of the deck {refusal}, and what it does with the others "
            "is not recorded"
        )
    elif saves:
        causes.append("the deck's .save cards, which leave out every such node")
    if naming.family == "ltspice":
        causes.append(
            "LTspice's 'Save subcircuit node voltages' setting, off by default, without "
            "which LTspice stores a subcircuit's inner node only where a .save names it "
            "in the build's own spelling"
        )
    detail = (
        f"The raw of {circuit} holds no node voltage inside the deck's subcircuit "
        f"instances, whose bodies have nets of their own ({example} among them), so a "
        "read of such a node finds no trace."
    )
    if causes:
        detail += " What decides it: " + "; and ".join(causes) + "."
    return Observation(
        code="subcircuit_nodes_not_saved",
        kind="coverage",
        detail=detail,
        evidence={
            "circuit": circuit,
            "example": example,
            "instances": len(holding),
            "inner_nets": len(inner),
            "saves": saves > 0,
        },
    )


def measurements_failed_in_every_run(
    failed_by_run: Sequence[Collection[str]],
    requested: Collection[str] | None,
    *,
    printed: bool,
    circuit: str | None = None,
) -> Observation | None:
    """The ``.meas`` that gave no value in any run read, or None for none.

    ``failed_by_run`` holds, for each run whose measurements were read, the
    names it gave no value for at any step (``log_types.given_no_value``:
    printed failed at every step, or not printed at all); ``requested`` the
    names the deck's own text asks for (:func:`parse_requested_outputs`), or
    None where the deck was not read. A name is matched as the log reader
    holds it (``log_types.measurement_named``). The one answer to "which
    measurements did no run give": the analysis and the job receipt both ask
    it, each over the runs it read. When the names cover every requested
    ``.meas``, the detail says so, and that a ``.meas`` in an included file
    is not counted among them. ``printed`` says whether the log of any of
    the runs printed a measurement (``log_types.measurements_printed``): the
    detail then names the recipe that reads the values, and otherwise the
    runs' diagnostics, which give the simulator's message."""
    runs = [list(names) for names in failed_by_run]
    if not runs:
        return None
    common = [
        name
        for name in runs[0]
        if all(measurement_named(name, others) is not None for others in runs[1:])
    ]
    if not common:
        return None
    asked = list(requested) if requested is not None else None
    # Named as the deck spells them where it asks for them.
    names = [name for name in asked or () if measurement_named(name, common) is not None]
    names += [name for name in common if measurement_named(name, names) is None]
    every = bool(asked) and all(
        measurement_named(name, common) is not None for name in asked or ()
    )
    where = f" of {circuit}" if circuit is not None else ""
    detail = (
        f".meas {', '.join(names)} gave no value in any of the {len(runs)} run(s){where} "
        "read: the simulator printed "
        + ("it" if len(names) == 1 else "each")
        + " as failed, or printed nothing for it"
        + (
            ". That is every requested .meas the deck's own text holds (one in an "
            "included file is not counted)."
            if every
            else "."
        )
        + " "
        + say("measurements_recipe_reads" if printed else "measurements_diagnostics")
    )
    evidence: dict[str, Any] = {"measurements": names, "runs": len(runs)}
    if asked is not None:
        evidence["requested"] = len(asked)
    if circuit is not None:
        evidence["circuit"] = circuit
    return Observation(
        code="meas_failed_in_every_run",
        kind="reconciliation",
        detail=detail,
        evidence=evidence,
    )


def measurements_not_read_observation(
    reason: str, requested: Sequence[str] | None
) -> Observation:
    """Say that the run's measurements have no value here because they were
    not read, and why (``reason``, from ``services.measurements_unread``, the
    run row's ``measurements_coverage``); ``requested`` is the ``.meas`` the
    deck requests, None where the deck was not read."""
    asked = (
        f"The deck requests {len(requested)} .meas, and none is reported"
        if requested is not None
        else "No .meas result of this run is reported"
    )
    evidence: dict[str, Any] = {"reason": reason}
    if requested is not None:
        evidence["requested"] = list(requested)
    return {
        "code": "measurements_not_read",
        "kind": "coverage",
        "detail": f"{asked}: {MEASUREMENTS_UNREAD[reason]} ({reason}).",
        "evidence": evidence,
    }


def reconciliation_observations(
    summary: dict, requested: dict[str, list[str]], said: Sequence[Mapping[str, Any]] = ()
) -> list[Observation]:
    """Surface requested ``.meas``/``.four`` outputs that were not produced.

    Classifies each miss as ``failed`` (LTspice printed it failed at every
    step — in ``failed_measurements``), ``skipped_in_batch_mode`` (ngspice
    can't evaluate in batch mode — its ``measurement_skipped_batch`` condition
    in ``said``), or ``missing`` (silently absent — the real trust gap). A
    measurement that failed at some steps of a stepped run and was taken at the
    others was produced. The fact, not a verdict: the model decides whether a
    missing measurement matters.
    """
    obs: list[Observation] = []

    # Which requested .meas the run gave no value for, and which of those it
    # printed failed, is run_measurement_facts' answer, the one the run row
    # and the every-run observation read; this only adds why.
    facts = run_measurement_facts(summary, requested.get("meas") or [])
    no_value = given_no_value(facts)
    failed = facts.get("failed") or []
    # Whether ngspice skipped a .meas or .four in batch mode is read off the
    # run's conditions by their codes (``said``), not the warnings list: its
    # lines saying so carry no severity word (log_conditions).
    skipped = {str(c.get("code")) for c in said}
    meas_batch_skipped = "measurement_skipped_batch" in skipped
    four_batch_skipped = "fourier_skipped_batch" in skipped

    for name in requested.get("meas", []):
        if measurement_named(name, no_value) is None:
            continue
        if measurement_named(name, failed) is not None:
            reason = "failed"
        elif meas_batch_skipped:
            reason = "skipped_in_batch_mode"
        else:
            reason = "missing"
        obs.append(
            {
                "code": "unmet_request",
                "kind": "reconciliation",
                "detail": f".meas '{name}' was requested but not produced ({reason})",
                "evidence": {"name": name, "request_kind": "meas", "reason": reason},
            }
        )

    # Fourier is reconciled coarsely: parse_fourier_data does not reliably carry
    # the per-signal name, so we only flag when NO Fourier block was produced at
    # all for a deck that asked for one.
    if requested.get("four") and not summary.get("fourier"):
        reason = "skipped_in_batch_mode" if four_batch_skipped else "missing"
        for signal in requested["four"]:
            obs.append(
                {
                    "code": "unmet_request",
                    "kind": "reconciliation",
                    "detail": f".four '{signal}' was requested but no Fourier data was produced ({reason})",
                    "evidence": {"name": signal, "request_kind": "four", "reason": reason},
                }
            )
    return obs


def value_observations(
    value_traces: dict[str, np.ndarray],
    *,
    source_reference: tuple[str, float] | None = None,
    node_voltages: Collection[str] | None = None,
) -> list[Observation]:
    """Surface salient numbers in the trace data: non-finite samples and
    extreme magnitudes.

    Pure fact-surfacing. ``non_finite`` (NaN/Inf) is unambiguous; ``extreme_value``
    lifts a |value| past the salience threshold into view with a neutral note
    that it is *often* a gmin/floating-node artifact — phrased as something to
    verify, never as a verdict that the run is wrong.

    ``source_reference`` — ``(name, amplitude)`` of the deck's largest
    independent voltage source — arms a third ``extreme_value`` trigger: a
    node voltage whose peak dwarfs every source in the deck (see
    ``_SOURCE_RELATIVE_RATIO``). Passed only for real-valued analyses
    (.tran/.op) where "node voltage vs. drive level" is meaningful.
    ``node_voltages`` names the traces that hold one, as the plot's declared
    types say (``raw_parser.node_voltages``); without it a trace is read by
    its name alone, as ``trace_names.trace_quantity`` reads an untyped trace.
    """
    if node_voltages is None:
        node_voltages = [name for name in value_traces if is_node_voltage(name, None)]
    voltages = frozenset(node_voltages)
    obs: list[Observation] = []
    for name, arr in value_traces.items():
        if arr.size == 0:
            continue
        # Complex AC traces: reason about magnitude.
        mag = np.abs(arr)
        finite = np.isfinite(mag)
        if not finite.all():
            n_bad = int((~finite).sum())
            obs.append(
                {
                    "code": "non_finite",
                    "kind": "value",
                    "detail": f"{name} contains {n_bad} non-finite (NaN/Inf) sample(s) of {arr.size}",
                    "evidence": {"trace": name, "non_finite_count": n_bad, "total": int(arr.size)},
                }
            )
        if finite.any():
            finite_mag = mag[finite]
            peak = float(finite_mag.max())
            flagged_before = len(obs)
            if peak >= _EXTREME_VALUE_SALIENCE:
                obs.append(
                    {
                        "code": "extreme_value",
                        "kind": "value",
                        "detail": (
                            f"{name} reaches |{peak:.3g}| (≥ {_EXTREME_VALUE_SALIENCE:.0g}); "
                            "often a gmin/floating-node artifact — verify the node has a DC "
                            "path to ground"
                        ),
                        "evidence": {"trace": name, "peak_abs": peak},
                    }
                )
            elif peak >= _EXTREME_VALUE_FLOOR:
                # Self-relative blow-up: a peak past the floor that dwarfs the
                # trace's typical level. Median over ALL finite samples (zeros
                # included), not just nonzero — otherwise a node that idles at
                # exactly 0 and then explodes leaves only the spike in the
                # sample set, so center == peak and the divergence hides. A zero
                # median (the trace is 0 for most of the run) means any peak past
                # the floor rose from a flat baseline — itself the signature.
                center = float(np.median(finite_mag))
                zero_baseline = center == 0.0  # ratio → ∞; short-circuits the divide below
                if zero_baseline or peak / center >= _EXTREME_VALUE_RATIO:
                    if zero_baseline:
                        detail = (
                            f"{name} peaks at |{peak:.3g}| from a flat ~0 baseline; often a "
                            "numerical divergence — verify the solve converged"
                        )
                    else:
                        detail = (
                            f"{name} peaks at |{peak:.3g}|, ~{peak / center:.0g}× its typical "
                            f"magnitude (~{center:.3g}); often a numerical divergence — verify "
                            "the solve converged"
                        )
                    obs.append(
                        {
                            "code": "extreme_value",
                            "kind": "value",
                            "detail": detail,
                            "evidence": {"trace": name, "peak_abs": peak, "median_abs": center},
                        }
                    )
            # Source-relative trigger — only when the absolute/self-relative
            # gates stayed quiet (one extreme_value per trace is enough) and
            # only for node voltages, whose scale the V-source reference
            # actually bounds: not a current, nor a device's parameter such
            # as ngspice's v(@m1[vth]).
            if len(obs) == flagged_before and source_reference is not None and name in voltages:
                src_name, src_amp = source_reference
                if peak >= src_amp * _SOURCE_RELATIVE_RATIO:
                    obs.append(
                        {
                            "code": "extreme_value",
                            "kind": "value",
                            "detail": (
                                f"{name} reaches |{peak:.3g}|, ~{peak / src_amp:.0g}× the "
                                f"largest independent voltage source in the deck "
                                f"({src_name} = {src_amp:.3g} V); often a diverging solve "
                                "or an unintended operating point (legitimate for "
                                "transformer/resonant step-up) — verify against the "
                                "intended drive level"
                            ),
                            "evidence": {
                                "trace": name,
                                "peak_abs": peak,
                                "source_name": src_name,
                                "source_amplitude": src_amp,
                            },
                        }
                    )
    return obs


#: What a recording establishes about a ``.meas`` that cannot be taken, by the
#: rules a run's log was read with (``log_conditions.rules_for``), and the
#: recording that shows it. A reading not listed has nothing established.
_FAILED_MEAS_ESTABLISHED: dict[str, str] = {
    "ltspice26": (
        "LTspice 26 refuses a deck whose .meas card does not parse, and a refused "
        "run measures nothing (recorded: log/meas_bad_syntax)"
    ),
}

#: The recording that would settle whether a failed ``.meas`` leaves the
#: others unmeasured where none is established.
_FAILED_MEAS_UNSETTLED = (
    "Whether the other .meas go unmeasured because one failed is not established: "
    "LTspice XVII takes the others in log/meas_bad_syntax, and no recording shows a "
    "build leaving them unmeasured; a recording of a deck with a failing .meas beside "
    "ones that would measure, whose log holds no measurement, would settle it"
)


def _failed_meas_cards(obs: list[Observation], said: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ``.meas`` cards a run's log says failed: those the summary relays as
    ``meas_errors``, and each ``measurement_error`` condition's card where the
    simulator gave it no word (LTspice 26's refusal), in order, once each."""
    cards: list[str] = [
        str(o.get("evidence", {}).get("directive", o.get("detail")))
        for o in obs
        if o.get("code") == "meas_parse_error"
    ]
    for condition in said:
        if condition.get("code") != "measurement_error":
            continue
        texts = [line["text"] for line in said_lines(condition)] or [str(condition["first_text"])]
        cards.extend(
            line.strip()
            for text in texts
            for line in text.splitlines()
            if line.strip().casefold().startswith(".meas")
        )
    return list(dict.fromkeys(cards))


def meas_batch_abort_observation(
    obs: list[Observation],
    *,
    measured: bool = False,
    said: Sequence[Mapping[str, Any]] = (),
    reading: str | None = None,
) -> Observation | None:
    """Link requested ``.meas`` the log does not hold to the ``.meas`` the log
    says failed, saying only what a recording establishes for the build that
    wrote it (``reading``, the rules its log was read with).

    It fires only when the log holds no measurement (``measured`` false): a
    log that holds one shows the ``.meas`` were evaluated, as LTspice XVII's
    log/meas_bad_syntax does around the one it cannot take. A failed
    directive's own miss is explained by its own error and is not counted.
    Correlates across families, so it runs over the assembled list.
    """
    if measured:
        return None
    cards = _failed_meas_cards(obs, said)
    failed = [name for card in cards if (name := extract_meas_name(card))]
    # request_kind gate: .four misses also carry reason="missing", but the
    # Fourier pipeline is unrelated to a failed .meas.
    missing = [
        o
        for o in obs
        if o.get("code") == "unmet_request"
        and o.get("evidence", {}).get("reason") == "missing"
        and o.get("evidence", {}).get("request_kind") == "meas"
        and measurement_named(str(o.get("evidence", {}).get("name", "")), failed) is None
    ]
    if not (cards and missing):
        return None
    established = _FAILED_MEAS_ESTABLISHED.get(reading or "")
    evidence: dict[str, Any] = {
        "missing": [o.get("evidence", {}).get("name") for o in missing],
        "failed_directives": cards,
        "established": established is not None,
    }
    detail = (
        f"{len(missing)} .meas requested were not produced and the log holds no "
        f"measurement, while {len(cards)} .meas directive(s) failed; fix the failing "
        "directive first. "
    )
    if established is not None:
        detail += established + "."
    else:
        detail += _FAILED_MEAS_UNSETTLED + "."
        evidence["settled_by"] = (
            "a recording of a deck with a failing .meas beside ones that would "
            "measure, whose log holds no measurement"
        )
    return {
        "code": "meas_batch_abort",
        "kind": "reconciliation",
        "detail": detail,
        "evidence": evidence,
    }


def surface_observations(
    summary: dict,
    *,
    analysis: Analysis | None = None,
    requested: dict[str, list[str]] | None = None,
    value_traces: dict[str, np.ndarray] | None = None,
    source_amplitudes: dict[str, float] | None = None,
    node_voltages: Collection[str] | None = None,
    measurements_unread: str | None = None,
    said: Sequence[Mapping[str, Any]] = (),
    reading: str | None = None,
) -> list[Observation]:
    """Assemble the full observation list for a result summary.

    ``said`` is the run's conditions with their worded lines, and ``reading``
    the rules its log was read with (``log_conditions.rules_for``).

    ``measurements_unread`` is why the log's measurements were not read
    (``services.measurements_unread``): the requested ``.meas`` are then said
    once to be unread for that reason (``measurements_not_read_observation``),
    never each "missing".

    Passing ``value_traces`` is the decision to surface value facts: a caller
    that loaded them wants them scanned, and one that did not passes None.

    ``source_amplitudes`` (from ``parse_source_amplitudes``) arms the
    source-relative ``extreme_value`` trigger for the selected plot's decoded
    ``analysis`` when that is a transient or an operating point, for the
    traces ``node_voltages`` names (``value_observations``).
    """
    obs: list[Observation] = []
    obs.extend(relay_observations(summary, said))
    if measurements_unread is not None and (
        requested.get("meas")
        if requested is not None
        # A summary of a raw by path has no deck to say what it requests: it
        # still says a simulator's measurements are not read, and that a log
        # of another run was not read. A log that was not read is said by the
        # summary's diagnostics_coverage.
        else measurements_unread in ("simulator_unsupported", "log_of_another_run")
    ):
        asked = None if requested is None else requested["meas"]
        obs.append(measurements_not_read_observation(measurements_unread, asked))
        if requested is not None:
            requested = {**requested, "meas": []}
    if requested:
        obs.extend(reconciliation_observations(summary, requested, said))
        abort = meas_batch_abort_observation(
            obs, measured=bool(summary.get("measurements")), said=said, reading=reading
        )
        if abort is not None:
            obs.append(abort)
    if value_traces is not None:
        source_reference: tuple[str, float] | None = None
        # Only where "node voltage vs. drive level" is meaningful: transient
        # and operating point. AC/noise traces are per-frequency small-signal
        # gains, and a .dc sweep's source range comes from the .dc line, not
        # the V-card this parser read.
        if source_amplitudes and analysis in ("transient", "op"):
            source_reference = max(source_amplitudes.items(), key=lambda kv: kv[1])
        obs.extend(
            value_observations(
                value_traces, source_reference=source_reference, node_voltages=node_voltages
            )
        )
    return obs


def log_pairing_observation(
    pairing: LogPairing, log: Path | None, *, reads_log: bool, trusted: bool
) -> Observation | None:
    """What a read says of whether ``log``, read beside a raw, is that raw's
    run's (``DecodedLog.pairing``, decided by ``log_pairing.pair_log``).

    A log of another run is said wherever it lies, a job's included
    (``log_of_another_run``): nothing was read from it. A pairing that was not
    checked is said only by a read that takes something from the log
    (``reads_log``). Of a job's own files (``trusted``), whose log is its run's
    by how they were written, it is said only when the check is turned off: a
    file put in a job's folder later is then read unchecked too. That names no
    log, so a reply over a job's many runs says it once. The one wording of
    both."""
    name = log.name if log is not None else "the log"
    if pairing.other_run is not None:
        raw_names, log_names = pairing.other_run
        reason = pairing.reason or "names_differ"
        why, way_on = pairing.other_run_said(name)
        return {
            "code": "log_of_another_run",
            "kind": "provenance",
            "detail": (
                f"{why} Nothing was read from it, so no measurement, step value, "
                f"condition, error or build is given from it: {way_on}."
            ),
            "evidence": {
                "log": name,
                "reason": reason,
                "raw_names": raw_names,
                "log_names": log_names,
            },
        }
    if pairing.status != "not_checked" or not reads_log:
        return None
    reason = pairing.reason or "raw_names_no_run"
    if trusted:
        if reason != "check_off":
            return None
        return {
            "code": "log_pairing_not_checked",
            "kind": "coverage",
            "detail": (
                "Whether the log beside a job's results is that run's was not checked: "
                f"{NOT_CHECKED_BECAUSE[reason]}. What is read from it is given as the run's."
            ),
            "evidence": {"reason": reason},
        }
    return {
        "code": "log_pairing_not_checked",
        "kind": "coverage",
        "detail": (
            f"Whether {name} is this run's log was not checked: "
            f"{NOT_CHECKED_BECAUSE[reason]}. What is read from it is given as its own."
        ),
        "evidence": {"log": name, "reason": reason},
    }


def _file_holds(held: Mapping[str, Any] | None) -> str:
    """What a results file holds, as a sentence of a run-end observation:
    its points and the last axis value, or for a stepped file its steps and
    where the last one ends. Empty when the results were not read."""
    # Imported here: the raw parser imports this module.
    from ltspice_mcp.lib.raw_parser import points_reached

    if not held:
        return ""
    axis, last = held.get("axis"), held.get("last_axis_value")
    steps = held.get("steps")
    if steps is not None:
        ends = f"; the last ends at {axis} = {last:g}" if axis and last is not None else ""
        return f" The results file holds {steps} step{'' if steps == 1 else 's'}{ends}."
    reached = points_reached(held.get("points"), axis, last)
    return f" The results file holds {reached}."


def _of_job(
    job_id: str,
    case_id: str | None,
    reason: str | None,
    run_end: str | None,
    no_results_file: bool,
) -> str:
    """Whose results a file at a job's case's path holds: the case, or, where
    one observation stands for several runs (``case_id`` None), the job's
    cases, each run's in ``evidence.held``. With ``no_results_file``, that
    there are none."""
    why = reason if run_end is None else f"{reason}, run_end {run_end}"
    if no_results_file and case_id is None:
        return (
            f"These cases of job {job_id} left no results file and did not count as "
            f"produced ({why}); each run's case is in evidence.held."
        )
    if no_results_file:
        return (
            f"Case {case_id} of job {job_id} left no results file and did not count as "
            f"produced ({why})."
        )
    if case_id is None:
        return (
            f"These results are cases of job {job_id}, which did not count them as "
            f"produced ({why}); each run's case is in evidence.held."
        )
    return (
        f"These results are case {case_id} of job {job_id}, which did not count them "
        f"as produced ({why})."
    )


def run_end_observation(
    status: str,
    *,
    held: Mapping[str, Any] | None = None,
    reason: str | None = None,
    line: str | None = None,
    log: str | None = None,
    job_id: str | None = None,
    case_id: str | None = None,
    run_end: str | None = None,
    file_reason: str | None = None,
    no_results_file: bool = False,
    simulator: str | None = None,
    runs: int = 1,
    files_read: bool = True,
) -> Observation | None:
    """What a read of a results file says of whether the run that wrote it
    ended (``services.result_run_end``): nothing for a run that ended, else
    one observation. ``held`` is what the file holds (``points``, ``axis``,
    ``last_axis_value``, and ``steps`` for a stepped file), None when the read
    did not read the results. ``log`` is the name of the run's log, and
    ``line`` the line of it that ended an analysis. ``job_id``, ``case_id``,
    ``reason`` and ``run_end`` name a job's case its job did not count as
    produced, and ``file_reason`` (``log_has_no_end``,
    ``raw_declares_no_point``) why its files show its run did not end, where
    the record does not. ``no_results_file``: that case's run left none.
    ``simulator`` is the one that ended an analysis on a failure.

    With ``runs`` above one, the observation stands for that many runs of
    which it says the same, and each run's own facts (its log, its line, its
    case and what its file holds) are in ``evidence.held``, which its caller
    adds: ``held``, ``log`` and ``case_id`` are then None, and ``line`` is
    given only where every run's line is the same. ``files_read`` False: the
    read of none of them read its results file, so ``evidence.held`` does not
    say what any holds. The one wording of every route."""
    # Imported here: run_end imports the raw parser, which imports this module.
    from ltspice_mcp.lib.run_end import RUN_END_UNKNOWN

    one = runs == 1
    facts = {key: value for key, value in (held or {}).items() if value is not None}
    holds = _file_holds(held)
    each_holds = "" if one or not files_read else " What each run's file holds is in evidence.held."
    job = (
        {
            "job_id": job_id,
            **({"case_id": case_id} if case_id is not None else {}),
            "reason": reason,
            **({"run_end": run_end} if run_end is not None else {}),
        }
        if job_id is not None
        else {}
    )
    status_call = f" {say('job_case_status', job_id=job_id)}" if job_id is not None else ""
    of_job = (
        _of_job(job_id, case_id, reason, run_end, no_results_file) if job_id is not None else ""
    )
    if status == "not_ended" and job_id is not None and file_reason is not None:
        # What its files say, as of a copy of them, then the job's facts.
        own = run_end_observation("not_ended", held=held, reason=file_reason, log=log, runs=runs, files_read=files_read)
        assert own is not None
        said = own.get("evidence") or {}
        files = {key: value for key, value in said.items() if key != "reason"}
        return {
            "code": "run_not_ended",
            "kind": "coverage",
            "detail": (
                f"{own.get('detail', '')} {of_job}{status_call}"
            ),
            "evidence": {**job, "file_reason": file_reason, **files},
        }
    if status == "not_ended" and job_id is not None:
        ran = "Its run stopped, failed or is still running" if one else (
            "Their runs stopped, failed or are still running"
        )
        return {
            "code": "run_not_ended",
            "kind": "coverage",
            "detail": (
                f"{of_job} {ran}.{holds}{each_holds}{status_call}"
            ),
            "evidence": {**job, **facts},
        }
    if status == "not_ended" and reason == "raw_declares_no_point":
        plot = "The results plot declares" if one else "Each run's results plot declares"
        return {
            "code": "run_not_ended",
            "kind": "coverage",
            "detail": (
                f"{plot} no point, a count ngspice writes once a plot is over: the run "
                f"that wrote {'it' if one else 'each'} stopped, failed or is still "
                f"running.{holds}{each_holds}"
            ),
            "evidence": {"reason": reason, **facts},
        }
    if status == "not_ended":
        the_log = f"The log {log}" if log else "The run's log"
        has = f"{the_log} has no line" if one else "No run's log has the line"
        its_file = ", and what its file holds," if files_read else ""
        named = "" if one else f" Each run's log{its_file} is in evidence.held."
        return {
            "code": "run_not_ended",
            "kind": "coverage",
            "detail": (
                f"{has} 'Total elapsed time'. Every recorded LTspice run that "
                "ran its analyses to their end writes it; a run LTspice refused, or "
                f"that was killed or stopped, has none.{holds}{named}"
            ),
            "evidence": {**({"log_file": log} if log else {}), "reason": reason, **facts},
        }
    if status == "stopped_on_failure":
        if one:
            the_log = f"the log {log}" if log else "the run's log"
            said = f"{the_log} says: '{line}'.{holds}"
        elif line is not None:
            said = f"each run's log says: '{line}'.{each_holds}"
        else:
            said = (
                "the line each run's log says it with, and what its file holds, are "
                "in evidence.held."
                if files_read
                else "the line each run's log says it with is in evidence.held."
            )
        subject = "this run" if one else "each of these runs"
        return {
            "code": "run_stopped_on_failure",
            "kind": "relay",
            "detail": (
                f"{simulator} ended an analysis of {subject} on a failure, and wrote no later "
                f"point of that analysis; {said}{f' {of_job}' if of_job else ''}{status_call}"
            ),
            "evidence": {**({"log": line} if line is not None else {}), **job, **facts},
        }
    if status == "not_produced":
        assert job_id is not None
        return {
            "code": "case_not_produced",
            "kind": "coverage",
            "detail": (
                f"{of_job}{holds}{each_holds}{status_call}"
            ),
            "evidence": {**job, **facts},
        }
    if status == "unknown":
        assert reason is not None
        wrote = (
            "the run that wrote this file ended is"
            if one
            else "the runs that wrote these files ended is"
        )
        each = "" if one else " Each run is in evidence.held."
        return {
            "code": "run_end_unknown",
            "kind": "coverage",
            "detail": f"Whether {wrote} not known: {RUN_END_UNKNOWN[reason]}.{each}",
            "evidence": {"reason": reason},
        }
    return None
