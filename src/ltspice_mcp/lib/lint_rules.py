"""Deterministic preflight lint registry for experiment decks."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

from ltspice_mcp.lib.deck_nodes import is_ground
from ltspice_mcp.lib.deck_staging import (
    DEFAULT_INCLUDE_DEPTH,
    IncludeReference,
    LibraryRead,
    LibraryReader,
    Located,
    card_sections,
    is_absolute_reference,
    library_read,
    locate_reference,
    read_in_another_mode,
    scan_include_references,
    unreadable_references,
)
from ltspice_mcp.lib.device_names import DeckSignal, Naming, deck_signal, fold_name, naming_for
from ltspice_mcp.lib.encoding import latin1_reading, read_circuit_text
from ltspice_mcp.lib.families import DISPLAY
from ltspice_mcp.lib.ngspice_compat import reads_lib_as_includes
from ltspice_mcp.lib.redirect import canonical, same_location
from ltspice_mcp.lib.simulator import (
    DEFAULT_FAMILY,
    LtspiceLibrary,
    SearchPath,
    family_for,
    run_ngbehavior,
)
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_lex import (
    DefinitionRule,
    SpiceCard,
    SpiceLexError,
    definition_rule,
    directive_head,
    include_head,
    lex,
    lex_deck,
    subckt_definitions,
    unreadable_cards,
)
from ltspice_mcp.lib.spice_lex_ops import (
    MICRO_SIGN_READERS,
    ValueSuffixSite,
    exported_names,
    exported_part,
    value_suffix_sites,
)
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    MeasCard,
    ProbeRef,
    assigned_params,
    may_connect_nodes,
    probe_is_pattern,
    probe_refs,
    read_instance,
    save_cards,
    unread_node_names,
)
from ltspice_mcp.lib.spice_validator import (
    ARITY_CHECKS,
    EXCLUSIVE_ANALYSIS_KINDS,
    meas_functions_refused,
    meas_name_refused,
    meas_unclosed_paren_refused,
    step_refused,
    validate_netlist_arity,
    validate_netlist_duplicate_params,
    validate_netlist_repeated_references,
)

Disposition = Literal["blocking", "warning", "observation"]
LintFinding = dict[str, Any]

linter_version = "16"

# A capital M straight after a number is milli unless the letters after it
# make it Meg or mil. Other letters do not: LTspice reads 1MHz as a millihertz.
_MILLI_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)M(?![Ee][Gg]|[Ii][Ll])\w*"
)
_MODEL_PREFIXES = frozenset({"D", "M", "Q", "J", "X", "S", "W"})

RuleCheck = Callable[["_LintContext", "LintRule"], list[LintFinding]]


@dataclass(frozen=True)
class LintRule:
    """Metadata and implementation for one deterministic lint rule.

    ``family`` is the simulator family whose reading of a deck the rule
    models, None for a rule that holds for every family. ``lint_deck`` runs a
    rule only for its family, and the capability table (``capabilities``)
    says a family has lint rules only when a rule declares it.
    """

    rule_id: str
    disposition: Disposition
    check: RuleCheck
    family: str | None = None
    #: What to do about any finding of the rule, the same text for every one,
    #: said once in a reply's hint (``pointers.remedies``) and in no finding;
    #: None where what to do depends on the finding.
    remedy: str | None = None


class _LintFile(NamedTuple):
    """One file a rule reads: the deck or a staged include, lexed once."""

    path: Path
    text: str
    cards: list[SpiceCard]
    # The codec it was decoded in (``StagedFile.codec``). Only an 8-bit file
    # (``cp1252``) can hold a byte UTF-8 would not.
    codec: str


#: The reader of a deck nothing names.
_NO_READER = Producer(None, None, None)


@dataclass(frozen=True)
class _LintContext:
    text: str
    path: Path
    # The deck's cards the simulator reads (``spice_lex.lex_deck``): not its
    # line-1 title, which is prose whatever it says (``Diode clamp test``),
    # nor a card after ``.END``, so no rule refuses a card no run reads.
    cards: list[SpiceCard]
    # The simulator family the deck is linted for (see ``lint_deck``).
    family: str
    # The staged include closure, as (staged path, staged text, codec)
    # snapshots. On a deck staged for a Windows simulator the rewritten
    # references cannot be re-read from the Linux side, so the snapshots are
    # the authoritative source for declarations the deck reaches through an
    # include.
    includes: tuple[tuple[Path, str, str], ...] = ()
    ngbehavior: str | None = None
    # The codec the deck itself was decoded in.
    codec: str = "utf-8"
    # An LTspice the session knows reads decks as cp1252 (XVII or earlier),
    # with the evidence; None when nothing shows one.
    cp1252_reader: str | None = None
    # Which definition of a subcircuit defined twice the deck's reader keeps
    # (``spice_lex.definition_rule``); None reads as the family's reader of
    # no known build.
    definitions: DefinitionRule | None = None
    # Who reads the deck: the run's Producer (``services.deck_producer``), or
    # the family's reader of no known build.
    reader: Producer = _NO_READER
    # Where the LTspice that runs finds a bare name (``locate_reference``).
    library: LtspiceLibrary | None = None
    search_path: SearchPath | None = None
    # Each staged file mapped to the file the user wrote
    # (``StagedDeck.authored_files``): a card left as written is read live,
    # so the file it names is looked for from there, never from the staging
    # folder. A staged file is read from its staged copy.
    authored: Mapping[Path, Path] = field(default_factory=dict)

    def authored_file(self, path: Path) -> Path:
        """The file the user wrote that ``path``, a staged file, copies,
        however either is spelled (``redirect.same_location``); ``path``
        itself for a file not staged."""
        if (found := self._authored_by_location.get(canonical(path))) is not None:
            return found
        for staged, file in self.authored.items():
            if same_location(path, staged):
                return file
        return path

    @functools.cached_property
    def _authored_by_location(self) -> dict[Path, Path]:
        """``authored`` by the one spelling of each staged file, so finding a
        file the lint reached does not compare it with every other."""
        return {canonical(staged): file for staged, file in self.authored.items()}

    @functools.cached_property
    def arity_issues(self) -> list[dict[str, object]]:
        """``validate_netlist_arity`` over the deck, run once for every arity rule.

        Its one simulator-specific check (a C=/L= primary value) is LTspice's, so
        only an LTspice deck is held to it.
        """
        return validate_netlist_arity(self.cards, simulator=DISPLAY[self.family])

    @property
    def library_reader(self) -> LibraryReader:
        """Who reads the deck's ``.lib`` cards: its family and, for ngspice,
        the mode the run passes (``simulator.run_ngbehavior``)."""
        if self.family == "ngspice":
            return LibraryReader("ngspice", run_ngbehavior(mode=self.ngbehavior))
        return LibraryReader(self.family, library=self.library, search_path=self.search_path)

    @functools.cached_property
    def reached_models(self) -> _ReachedModels:
        """The models the deck reaches through its includes, read once for
        model-missing and the unreadable-card rule."""
        return _models_from_staged_dependencies(self)

    @functools.cached_property
    def files(self) -> tuple[_LintFile, ...]:
        """The deck, then each staged include snapshot, lexed once for every rule."""
        return (
            _LintFile(self.path, self.text, self.cards, self.codec),
            *(
                _LintFile(path, text, lex(text).cards, codec)
                for path, text, codec in self.includes
            ),
        )


# The severity a finding reports for its rule's disposition.
DISPOSITION_SEVERITY: dict[Disposition, str] = {
    "blocking": "error",
    "warning": "warning",
    "observation": "observation",
}


def rule_severity(rule_id: str) -> str:
    """The severity a finding of ``rule_id`` reports."""
    return DISPOSITION_SEVERITY[RULES_BY_ID[rule_id].disposition]


def _finding(
    context: _LintContext,
    rule: LintRule,
    *,
    line: int,
    subject: str,
    evidence: Any,
    file: Path | None = None,
) -> LintFinding:
    return {
        "rule_id": rule.rule_id,
        "severity": DISPOSITION_SEVERITY[rule.disposition],
        "ok": False,
        "evidence": evidence,
        "at": {"file": str(file or context.path), "line": line},
        "subject": subject,
    }


def _probe_signals(probe: ProbeRef, context: _LintContext) -> list[str]:
    """The signals a probe asks for in a ``.meas``, or saves in a ``.save``.

    A voltage between two nodes is its two nodes: both LTspice builds measure
    ``V(a,b)`` from a saved ``V(a)`` and ``V(b)``, and ``.save V(a,b)`` saves
    ``V(a)`` and ``V(b)`` (recorded deck/save_pair_both_nodes and
    deck/save_pair_as_pair). Any other probe stands as written, a voltage
    against ground among them: neither build measures ``V(a,0)`` with only
    ``V(a)`` saved (deck/save_pair_to_ground).
    """
    if (
        probe.kind == "V"
        and len(probe.names) == 2
        and not any(
            is_ground(
                name,
                simulator=context.family,
                # The mode a run passes, as the other ngspice rules read it.
                ngbehavior=run_ngbehavior(mode=context.ngbehavior),
            )
            for name in probe.names
        )
    ):
        return [f"V({name})" for name in probe.names]
    return [probe.text]


def _shown(signal: str) -> str:
    """A signal as a finding lists it: without spaces, folded."""
    return fold_name(re.sub(r"\s+", "", signal))


@dataclass(frozen=True)
class _Read:
    """What the run's reader makes of one signal a card names."""

    card: SpiceCard
    text: str
    read: DeckSignal


class _Coverage(NamedTuple):
    """What the run's reader stores of a deck's ``.save`` list and reads for
    its ``.meas`` cards: the one reading of a ``.save``'s coverage every rule
    below reports.

    ``saves`` is each ``.save`` signal, ``measured`` each ``.meas`` signal, as
    the reader reads it (``device_names.deck_signal``). ``listed`` says the
    deck has a ``.save`` list that names its signals one by one; ``patterns``
    are the ones that name signals by a pattern. Without a list, every signal
    is saved but the nodes LTspice keeps inside subcircuits only on a setting.
    """

    saves: list[_Read]
    measured: list[_Read]
    listed: bool
    patterns: list[str]


def _instances(context: _LintContext) -> tuple[frozenset[str], frozenset[str]]:
    """The subcircuit instances at the top level of the deck and of each
    file of its staged closure, folded, and the names of those LTspice
    exported with a ``§`` (``X§U1``), both its own (``u1``, as LTspice 26
    names the block in its results) and the export's without the marker
    (``xu1``): which of them a ``.save`` takes is not recorded. Asked of
    either simulator's copy of an export (``spice_lex_ops.exported_part``),
    so an ngspice copy, which takes the marker out, answers the same; only an
    LTspice run's reading (``device_names.deck_signal``) uses the names."""
    names: set[str] = set()
    marked: set[str] = set()
    for file in context.files:
        exported = exported_names(file.cards)
        for card in file.cards:
            if card.kind != "instance" or card.scope != () or not card.name:
                continue
            part = exported_part(card.name, exported)
            bare = fold_name(part.bare if part else card.name)
            if not bare.startswith("x"):
                continue
            names.add(bare)
            if part:
                marked.update((bare, fold_name(part.own)))
    return frozenset(names), frozenset(marked)


def _top_level_words(context: _LintContext) -> frozenset[str] | None:
    """Every folded word a top-level card of the deck or its staged includes
    may connect or define as a node (``spice_lex_views.unread_node_names``),
    a superset of the circuit's top-level nodes; None when the deck reaches
    a file that is not a staged snapshot (a live include, one that is
    missing, or one whose reference cannot be read), whose nodes are not
    known."""
    if not context.reached_models.staged_only:
        return None
    words: set[str] = set()
    for file in context.files:
        for card in file.cards:
            if card.scope == () and may_connect_nodes(card):
                words |= unread_node_names(card)
    return frozenset(words)


def _absent_node(xvii: bool, node: str) -> DeckSignal:
    """What an LTspice build stores for a ``.save`` of a top-level node the
    circuit lacks (recorded: raw/save_one_missing, raw/save_only_missing)."""
    if xvii:
        return DeckSignal(
            None,
            f"the circuit has no node {node}: XVII stores nothing for it, and a .save "
            "naming only such nodes it refuses (\"Invalid .save command\") and saves "
            "every signal instead",
        )
    return DeckSignal(
        None,
        f"the circuit has no node {node}: LTspice 26 stores nothing for it, and a "
        ".save naming only such nodes stores no signal, without a word in its log",
    )


def _read_absent_nodes(
    context: _LintContext, saved: list[_Read], naming: Naming
) -> tuple[list[_Read], set[int]]:
    """``saved`` with each top-level node voltage the circuit lacks read as
    LTspice stores it (:func:`_absent_node`), and the indices of those
    entries; unchanged where the deck's nodes are not known or its reader is
    not LTspice."""
    if naming.family != "ltspice":
        return saved, set()
    words = _top_level_words(context)
    if words is None:
        return saved, set()
    read = []
    absent = set()
    for index, entry in enumerate(saved):
        key = entry.read.key
        if key is not None and key[0] == "v" and len(key[1]) == 1:
            (node,) = key[1]
            if (
                node not in words
                and not set(node) & set(":.")
                and not is_ground(node, simulator=context.family)
            ):
                entry = _Read(entry.card, entry.text, _absent_node(naming.xvii, node))
                absent.add(index)
        read.append(entry)
    return read, absent


def _coverage(context: _LintContext) -> _Coverage | None:
    """The deck's ``.save`` and ``.meas`` signals as the run's reader reads
    them, or None when a ``.save`` saves everything or cannot be read: such
    a ``.save`` may save any signal, so none is reported on a guess."""
    saves = save_cards(context.cards)
    measurements = [card for card in context.cards if card.kind == "meas"]
    if any(save.saves_all for save in saves) or unreadable_cards(save.card for save in saves):
        return None
    naming = naming_for(context.reader)
    instances, marked = _instances(context)

    def read(card: SpiceCard, text: str, *, saved: bool) -> _Read:
        signal = deck_signal(text, naming, instances, saved=saved, marked=marked)
        return _Read(card, text, signal)

    probes = [(save.card, probe) for save in saves for probe in save.probes]
    saved = [
        read(card, text, saved=True)
        for card, probe in probes
        if not probe_is_pattern(probe)
        for text in _probe_signals(probe, context)
    ]
    measured = [
        read(card, text, saved=False)
        for card in measurements
        for probe in probe_refs(card)
        for text in _probe_signals(probe, context)
    ]
    patterns = [probe.text for _card, probe in probes if probe_is_pattern(probe)]
    saved, absent = _read_absent_nodes(context, saved, naming)
    if (
        naming.xvii
        and absent
        and not patterns
        and all(index in absent or entry.read.voids_save for index, entry in enumerate(saved))
    ):
        # A .save list naming nothing XVII stores, as with a path it does not
        # store: it refuses the list and saves every signal (recorded:
        # raw/save_only_missing on XVII; beside V(b), raw/save_one_missing,
        # it stores V(b) alone).
        saved = [
            _Read(entry.card, entry.text, replace(entry.read, voids_save=True))
            for entry in saved
        ]
    if any(entry.read.voids_save for entry in saved):
        if len(saves) == 1:
            # XVII refuses the whole .save and saves every signal, as with no
            # .save at all (recorded: raw/save_subckt_names on XVII).
            return _Coverage(saved, measured, listed=False, patterns=[])
        # What XVII does with a deck's other .save cards is not recorded.
        unsettled = DeckSignal(
            None,
            "XVII refuses a .save naming a path it does not store and saves every "
            "signal instead; what it does with the deck's other .save cards is not "
            "recorded",
            established=False,
        )
        saved = [*saved, _Read(saves[0].card, ".save", unsettled)]
    return _Coverage(saved, measured, listed=bool(saves), patterns=patterns)


class _Unsaved(NamedTuple):
    """What a ``.meas`` reads that the run will not store: ``missing`` when
    the ``.save`` list names its signals one by one, ``unchecked`` when it also
    names some by a pattern (``V(*)``), since which signals a pattern saves,
    of either kind, is not recorded. ``reasons`` says why a missing signal is
    missing where it is not simply left out of the list."""

    card: SpiceCard
    missing: list[str]
    unchecked: list[str]
    saved: list[str]
    patterns: list[str]
    reasons: dict[str, str]


def _unsaved(context: _LintContext) -> list[_Unsaved]:
    """For each ``.meas``, what it reads that the run's reader will not store:
    a signal it reads none for (another build's spelling), and, under a
    ``.save`` list, one the list stores none for."""
    coverage = _coverage(context)
    if coverage is None:
        return []
    stored = {
        entry.read.key for entry in coverage.saves if entry.read.key is not None
    }
    unsettled = any(not entry.read.established for entry in coverage.saves)
    saved = sorted({_shown(entry.text) for entry in coverage.saves if entry.read.key})
    by_card: dict[int, _Unsaved] = {}
    for entry in coverage.measured:
        signal = entry.read
        if not signal.established:
            continue
        shown = _shown(entry.text)
        found = by_card.setdefault(
            id(entry.card), _Unsaved(entry.card, [], [], saved, coverage.patterns, {})
        )
        if signal.key is None:
            found.missing.append(shown)
            if signal.why:
                found.reasons[shown] = signal.why
        elif coverage.listed and signal.key not in stored:
            if coverage.patterns or unsettled:
                found.unchecked.append(shown)
            else:
                found.missing.append(shown)
    return [
        found._replace(missing=sorted(set(found.missing)), unchecked=sorted(set(found.unchecked)))
        for found in by_card.values()
        if found.missing or found.unchecked
    ]


def _save_meas_coverage(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    findings = []
    for unsaved in _unsaved(context):
        if not unsaved.missing:
            continue
        evidence: dict[str, Any] = {
            "missing_signals": unsaved.missing,
            "saved_signals": unsaved.saved,
            "directive": unsaved.card.body,
        }
        if unsaved.reasons:
            evidence["reasons"] = dict(sorted(unsaved.reasons.items()))
        findings.append(
            _finding(
                context,
                rule,
                line=unsaved.card.line_start,
                subject=unsaved.card.name or ".meas",
                evidence=evidence,
            )
        )
    return findings


def _save_pattern_unrecorded(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    return [
        _finding(
            context,
            rule,
            line=unsaved.card.line_start,
            subject=unsaved.card.name or ".meas",
            evidence={
                "unchecked_signals": unsaved.unchecked,
                "patterns": unsaved.patterns,
                "directive": unsaved.card.body,
            },
        )
        for unsaved in _unsaved(context)
        if unsaved.unchecked
    ]


def _save_name_not_stored(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """Each ``.save`` name the run's reader stores nothing for: a name inside
    subcircuit instances spelled otherwise than it stores one."""
    coverage = _coverage(context)
    if coverage is None:
        return []
    found = []
    for entry in coverage.saves:
        signal = entry.read
        if signal.key is not None or not signal.established:
            continue
        evidence: dict[str, Any] = {"directive": entry.card.body, "reason": signal.why}
        if signal.spelled is not None:
            evidence["spelled"] = signal.spelled
        found.append(
            _finding(
                context, rule, line=entry.card.line_start, subject=entry.text, evidence=evidence
            )
        )
    return found


def _save_meas_spelling_unestablished(
    context: _LintContext, rule: LintRule
) -> list[LintFinding]:
    """Each ``.save`` or ``.meas`` name whose reading by the run's reader is
    not established, so no rule refuses on it."""
    coverage = _coverage(context)
    if coverage is None:
        return []
    return [
        _finding(
            context,
            rule,
            line=entry.card.line_start,
            subject=entry.text,
            evidence={"directive": entry.card.body, "reason": entry.read.why},
        )
        for entry in [*coverage.saves, *coverage.measured]
        if not entry.read.established
    ]


def _meas_subckt_node_unsaved_ltspice(
    context: _LintContext, rule: LintRule
) -> list[LintFinding]:
    """A ``.meas`` of a node inside a subcircuit in a deck with no ``.save``
    list: LTspice keeps such nodes only with "Save subcircuit node voltages"
    on, which is off by default on both builds (recorded:
    deck/meas_subckt_node_*), and which the deck does not decide."""
    coverage = _coverage(context)
    if coverage is None or coverage.listed:
        return []
    found = []
    for entry in coverage.measured:
        key = entry.read.key
        if key is None or len(key[1]) < 2 or fold_name(key[0]) != "v":
            continue
        found.append(
            _finding(
                context,
                rule,
                line=entry.card.line_start,
                subject=entry.text,
                evidence={
                    "directive": entry.card.body,
                    "reason": (
                        "LTspice keeps a node inside a subcircuit only when its 'Save "
                        "subcircuit node voltages' setting is on, which is off by default "
                        "on LTspice 26 and XVII, and the measurement fails without it."
                    ),
                },
            )
        )
    return found


def _meas_ngspice_batch(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    return [
        _finding(
            context,
            rule,
            line=card.line_start,
            subject=card.name or ".meas",
            evidence={
                "directive": card.body,
            },
        )
        for card in context.cards
        if card.kind == "meas" and card.scope == ()
    ]


#: The functions whose angle LTspice's .meas evaluator reads or returns in the
#: unit its RadianMeasure setting names, which is degrees on the defaults of
#: LTspice 26 and XVII. A B source uses radians. The hyperbolic functions take
#: no angle and give the same value in either unit.
MEAS_ANGLE_FUNCTIONS = frozenset({"sin", "cos", "tan", "asin", "acos", "atan", "atan2"})

MEAS_ANGLE_REASON = (
    "On the default settings of LTspice 26 and XVII, sin, cos, tan, asin, acos, "
    "atan and atan2 take and give degrees inside a .meas and radians inside a "
    "B source: atan2(1,1) is 45 in a .meas and 0.785398 in a B source, and "
    "cos(pi) is 0.998497 against -1. The .meas unit is the per-user setting "
    "'Use radian measure in waveform expressions' (RadianMeasure), so the deck "
    "does not decide it. Compute the expression in a B source and measure its "
    "node (B1 x 0 V=V(out)*cos(2*pi*f*time), then .meas tran r INTEG V(x)), or "
    "combine the measured values after the run. A deck written for degrees runs "
    'with run_experiments\' suppress: ["meas-trig-degrees"], and its .meas is '
    "right only where that setting is left at its default (off), on the machine "
    "that runs it."
)


def meas_angle_sites(cards: list[SpiceCard]) -> list[tuple[SpiceCard, list[str]]]:
    """Each top-level ``.meas`` card that calls an angle function, with the
    functions it calls, each once, in the order written.

    One scan for the linter's ``meas-trig-degrees`` rule and verify_circuit's
    syntax check, so both report the same cards.
    """
    sites = []
    for card in cards:
        if card.kind != "meas" or card.scope != ():
            continue
        try:
            calls = MeasCard.from_card(card).function_calls
        except SpiceLexError:
            continue
        names = (call.name.casefold() for call in calls)
        functions = list(dict.fromkeys(name for name in names if name in MEAS_ANGLE_FUNCTIONS))
        if functions:
            sites.append((card, functions))
    return sites


def _meas_trig_degrees(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    return [
        _finding(
            context,
            rule,
            line=card.line_start,
            subject=card.name or ".meas",
            evidence={
                "functions": functions,
                "directive": card.body,
            },
        )
        for card, functions in meas_angle_sites(context.cards)
    ]


def _step_ngspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    findings = []
    for card in context.cards:
        if card.kind != "directive" or directive_head(card) != ".step":
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                subject=".step",
                evidence={
                    "directive": card.body,
                },
            )
        )
    return findings


def _lib_section_ngspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """A ``.lib file section`` that brings in nothing in the run's mode
    (``deck_staging.library_read``): what a named section brings in does not
    depend on what the file holds, so no file is read for it."""
    reader = context.library_reader
    mode = reader.mode or ""
    # The deck's own cards, and a card in any file the deck reaches, as the
    # include walk read it.
    dropped = [
        (context.path, reference.card, reference.section)
        for reference in scan_include_references(context.cards, context.path, family="ngspice")
        if reference.section is not None
        and library_read(reference, (), reader).rule_id == rule.rule_id
    ]
    dropped += [
        (unread.path, unread.card, unread.section)
        for unread in context.reached_models.unread_libraries
        if unread.read.rule_id == rule.rule_id and unread.path != context.path
    ]
    if not dropped:
        return []
    cause = (
        "treats a sectioned .lib as plain includes and drops the section, so ngspice "
        "cannot find the file"
        if reads_lib_as_includes(mode)
        else "(s3) does not read .lib at all, so the section's names are undefined"
    )
    findings = []
    for path, card, section in dropped:
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                file=path,
                subject=section or "",
                evidence={
                    "directive": card.body,
                    "ngbehavior": mode,
                    "reason": f"this compatibility mode {cause}.",
                },
            )
        )
    return findings


def _analysis_count_ltspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """LTspice runs one analysis a deck, with ``.op`` allowed beside it; two
    stop the run ("More than one analysis specified." on LTspice 26, a fatal
    error on XVII, recorded on both)."""
    analyses = [
        (file.path, card)
        for file in context.files
        for card in file.cards
        if card.kind == "directive" and directive_head(card)[1:] in EXCLUSIVE_ANALYSIS_KINDS
    ]
    if len(analyses) < 2:
        return []
    path, second = analyses[1]
    return [
        _finding(
            context,
            rule,
            line=second.line_start,
            file=path,
            subject=directive_head(second),
            evidence={
                "directives": [card.body for _, card in analyses],
            },
        )
    ]


def _meas_function_ltspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """A ``.meas`` calling a function only LTspice's waveform viewer has: LTspice
    26 stops at the directive and takes no measurement, XVII fails that one
    (recorded on both)."""
    findings = []
    for card in context.cards:
        refused = meas_functions_refused(card, "LTspice") if card.kind == "meas" else []
        if not refused:
            continue
        function, error = refused[0]
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                subject=function,
                evidence={
                    "directive": card.body,
                    "reason": f"{error.message} {error.suggestion}",
                },
            )
        )
    return findings


def _meas_name_ltspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """A ``.meas`` named for a constant of the expression evaluator (``e``, ``k``,
    ``pi``, ``q``): LTspice 26 refuses the deck, XVII skips that measurement
    (recorded on both)."""
    return [
        _finding(
            context,
            rule,
            line=card.line_start,
            subject=card.name or ".meas",
            evidence={"directive": card.body, "reason": f"{error.message} {error.suggestion}"},
        )
        for card in context.cards
        if card.kind == "meas" and (error := meas_name_refused(card, "LTspice")) is not None
    ]


def _step_without_values_ltspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """A ``.step`` with nothing to step, which both builds refuse before the
    run (``spice_validator.step_refused``)."""
    return [
        _finding(
            context,
            rule,
            line=card.line_start,
            subject=".step",
            evidence={"directive": card.body, "reason": f"{error.message} {error.suggestion}"},
        )
        for card in context.cards
        if card.kind == "directive" and (error := step_refused(card.body, "LTspice")) is not None
    ]


def _lib_section_ltspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """``.lib file section`` selects a section in ngspice. LTspice has no
    sections: it reads the rest of the line as one path, quoted or not, and
    stops when no file by that name exists (recorded on both builds:
    ``deck/lib_section``), and runs when one does
    (``deck/lib_path_space_unquoted``). A path of more than one word that
    names no file is refused, with what LTspice reads
    (``deck_staging.library_read``). So is a ``.lib`` of a file that declares
    sections, whose own ``.lib tt`` LTspice reads as a missing file ``tt``
    (recorded on both builds: ``deck/lib_whole_sectioned_*``)."""
    findings = []
    for reference in context.reached_models.unread_libraries:
        if reference.read.rule_id != rule.rule_id or reference.path != context.path:
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=reference.card.line_start,
                subject=reference.raw_path,
                evidence={"directive": reference.card.body, "reason": reference.read.unread},
            )
        )
    return findings


def _lib_read_nothing_ngspice(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """A ``.lib`` card naming no section from which ngspice, in the run's
    mode, reads nothing (``deck_staging.library_read``): native and hsa
    ngspice stop on it, and a mode that reads ``.lib`` as an include drops
    every card of a file that declares sections, after which some builds run
    on without them and others stop (``deck_staging.AFTER_A_MISSING_INCLUDE``).
    In the deck or in any file it reaches."""
    return [
        _finding(
            context,
            rule,
            line=reference.card.line_start,
            file=reference.path,
            subject=reference.raw_path,
            evidence={
                "directive": reference.card.body,
                "ngbehavior": context.library_reader.mode,
                "reason": reference.read.unread,
            },
        )
        for reference in context.reached_models.unread_libraries
        if reference.read.rule_id == rule.rule_id
    ]


def _include_not_read(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """An include or library card whose file the server did not find, and
    which no other rule refuses: the model check did not cover what that
    file declares, so model-missing reports nothing for the deck."""
    return [
        _finding(
            context,
            rule,
            line=reference.card.line_start,
            file=reference.path,
            subject=reference.raw_path,
            evidence={
                "directive": reference.card.body,
                "reason": reference.read.unread,
                # Where the server looked, and what it did not search; left
                # out when empty, as the reply rule leaves out every such field.
                **_where_looked(reference.located),
                "not_checked": (
                    "the models this file declares: model-missing reported nothing for the deck"
                ),
            },
        )
        for reference in context.reached_models.unread_libraries
        if reference.read.rule_id is None and reference.read.unread is not None
    ]


def _where_looked(located: Located | None) -> dict[str, list[str]]:
    """The folders a lookup that found no file looked in, and the places it
    did not search (``Located.looked``, ``Located.not_searched``)."""
    if located is None:
        return {}
    fields = {
        "looked": [str(folder) for folder in located.looked],
        "not_searched": list(located.not_searched),
    }
    return {name: value for name, value in fields.items() if value}


def _model_missing(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    reached = context.reached_models
    if not reached.complete:
        # Which models an include it cannot read declares is not known; the
        # unreadable-card rule reports that card and that this rule was quiet.
        return []
    declared = _declared_models(context.cards) | reached.declared
    names = {name for _kind, name in declared}
    findings = []
    for card in context.cards:
        if card.kind != "instance" or not card.name:
            continue
        try:
            instance = InstanceLine.from_card(card)
        except ValueError:
            continue
        prefix = instance.ref[:1].upper()
        if prefix not in _MODEL_PREFIXES or not instance.model:
            continue
        model = instance.model.casefold()
        evidence: dict[str, object] = {}
        if context.family == "ltspice" and prefix == "M" and ("model", model) not in declared:
            # LTspice reads an M card's model as a .model only: both builds
            # refuse M1 whose model is a .subckt, LTspice 26 asking for the
            # prefix X, XVII finding no model (recorded: raw/msub_stored).
            if model in names:
                evidence["reason"] = (
                    f"{instance.model} is a .subckt, and LTspice runs an M card only "
                    "with a .model: both LTspice 26 and XVII refuse the card "
                    "(recorded: raw/msub_stored). Name the instance with the prefix X "
                    "to run the subcircuit."
                )
        elif model in names:
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                subject=instance.ref,
                evidence={
                    "model": instance.model,
                    "directive": card.body,
                    "declared_models": sorted(names),
                    **evidence,
                },
            )
        )
    return findings


def _declared_models(cards: list[SpiceCard]) -> set[tuple[str, str]]:
    """Each ``.model`` and ``.subckt`` the cards declare, as (kind, folded name)."""
    return {
        (card.kind, card.name.casefold())
        for card in cards
        if card.kind in {"model", "subckt"} and card.name
    }


class _UnreadLibrary(NamedTuple):
    """An include or library card from which the deck's reader reads
    nothing (``deck_staging.library_read``), in the file at ``path``."""

    path: Path
    card: SpiceCard
    raw_path: str
    read: LibraryRead
    section: str | None = None
    # The lookup that found no file, for a card whose file is missing.
    located: Located | None = None


class _ReachedModels(NamedTuple):
    """The models a deck reaches through its include references; whether
    every include card on the way could be read, so that they are all of
    them; those in a live file that could not; and each card from which the
    reader reads nothing, with why. ``staged_only`` says every file the deck
    reaches is the deck or a staged snapshot, read in full, so the cards of
    ``_LintContext.files`` are all the cards of the circuit."""

    declared: set[tuple[str, str]]
    complete: bool
    staged_only: bool
    unread: list[tuple[Path, SpiceCard, SpiceLexError]]
    unread_libraries: list[_UnreadLibrary]


def _models_from_staged_dependencies(context: _LintContext) -> _ReachedModels:
    """Collect declarations the deck reaches through its include references.

    The staged snapshots in ``context.includes`` are authoritative for the
    staged closure: each is lexed once, in memory, and its staged path is
    seeded into ``visited`` so a staged copy is never read back from disk.
    The disk walk remains for the one reference class the staged closure
    cannot carry — a live (unstaged) include, in the root deck or nested
    inside a staged file — and for direct calls that pass no snapshots. It is
    bounded by the depth staging itself stages to
    (``DEFAULT_INCLUDE_DEPTH``): a chain shallow enough for staging to accept
    must not lint as missing. Which file a reference names is deck staging's
    ``locate_reference`` so the linter cannot read a different file than the
    one staging staged. A reference to a file it does not find leaves the
    walk incomplete: which models that file declares is not known
    (``include-not-read``).

    ``unread`` lists each include or library card in a live file that cannot
    be split into parts: which file it names is not known, so neither are the
    models it declares. Staging refuses such a card in every file it stages,
    and the unreadable-card rule reports one in the deck or a staged file.
    """
    declared: set[tuple[str, str]] = set()
    complete = True
    staged_only = True
    unread: list[tuple[Path, SpiceCard, SpiceLexError]] = []
    unread_libraries: list[_UnreadLibrary] = []
    reader = context.library_reader
    snapshot: dict[Path, list[SpiceCard]] = {
        file.path.resolve(strict=False): file.cards for file in context.files[1:]
    }
    reached: set[Path] = set()
    visited: set[tuple[Path, str | None, bool]] = set()

    def walk(
        cards: list[SpiceCard],
        source: Path,
        depth: int,
        referrer: tuple[Path, IncludeReference] | None,
        *,
        live: bool,
        other_mode: bool = False,
    ) -> None:
        # ``other_mode``: ngspice may read the file in another mode than the
        # run's (``deck_staging.read_in_another_mode``), so what a library card
        # in it brings in is not known, and no rule about the mode applies.
        nonlocal complete, staged_only
        if live:
            staged_only = False
        if blocked := unreadable_references(cards, reader.family):
            # Which sections it opens is not known, so the file's models are
            # all counted, as before; what it pulls in is not.
            declared.update(_declared_models(cards))
            if depth < DEFAULT_INCLUDE_DEPTH:
                complete = False
                if live:
                    unread.extend((source, card, error) for card, error in blocked)
            return
        # ``depth`` here is the recursion budget; the scanner's parameter is
        # the library-context bit (0 = the deck itself, nonzero = a file
        # reached by following a reference). Keep the two separate.
        context_depth = min(depth, 1)
        # What the card that pulls the file in brings in: one section's cards,
        # the whole file, or nothing (``deck_staging.library_read``).
        sections = card_sections(cards, source, context_depth, reader=reader)
        read = library_read(
            referrer[1] if referrer else None,
            sections,
            reader,
            file=source if live else context.authored_file(source),
        )
        if read.unread is not None and referrer is not None:
            path, reference = referrer
            if other_mode and directive_head(reference.card).startswith(".lib"):
                complete = False
            else:
                unread_libraries.append(
                    _UnreadLibrary(
                        path, reference.card, reference.raw_path, read, reference.section
                    )
                )
        cards = [card for card, owner in zip(cards, sections, strict=True) if read.reads(owner)]
        declared.update(_declared_models(cards))
        # A file at the limit is read for its own models, as staging stages it,
        # and what it pulls in is not followed.
        if depth >= DEFAULT_INCLUDE_DEPTH:
            return
        for reference in scan_include_references(
            cards, source, family=reader.family, depth=context_depth, reader=reader
        ):
            within = other_mode or read_in_another_mode(reference, reader) is not None
            located = locate_reference(
                source,
                reference.raw_path,
                reader,
                head=reference.head,
                deck=None if source == context.path else context.path,
            )
            try:
                resolved = (located.path or located.first).resolve(strict=False)
            except OSError:
                continue
            if resolved in snapshot:
                # A staged copy is read from its snapshot, never from disk,
                # and so is every file it reaches.
                if (resolved, reference.section, within) in visited:
                    continue
                visited.add((resolved, reference.section, within))
                reached.add(resolved)
                walk(
                    snapshot[resolved],
                    resolved,
                    depth + 1,
                    (source, reference),
                    live=False,
                    other_mode=within,
                )
                continue
            # Not staged, so the card is left as written and read live: the
            # file it names is looked for from the file the user wrote, never
            # from the staging folder.
            located = locate_reference(
                context.authored_file(source),
                reference.raw_path,
                reader,
                head=reference.head,
                deck=None if source == context.path else context.authored_file(context.path),
            )
            staged_deck = bool(context.authored)
            if live and staged_deck and reader.family == "ngspice" and located.refused is None:
                # Nothing rewrote the card, and the deck ngspice opens is the
                # staged copy, so a file beside the user's deck is not read.
                located = locate_reference(source, reference.raw_path, reader, head=reference.head)
            try:
                resolved = located.card_file or located.first.resolve(strict=False)
            except OSError:
                continue
            if (resolved, reference.section, within) in visited:
                continue
            visited.add((resolved, reference.section, within))
            # A name the server refused to settle reads nothing, even where a
            # file of that name is beside the card (``Located.refused``).
            if located.refused is not None or not resolved.is_file():
                staged_only = False
                missing = library_read(reference, None, reader, located)
                if missing.rule_id is None:
                    # No rule refuses the card, and the models the file
                    # declares are not known.
                    complete = False
                unread_libraries.append(
                    _UnreadLibrary(
                        source,
                        reference.card,
                        reference.raw_path,
                        missing,
                        reference.section,
                        located,
                    )
                )
                continue
            try:
                nested = lex(read_circuit_text(resolved, "include")[0]).cards
            except (OSError, UnicodeError, ValueError):
                staged_only = False
                continue
            walk(
                nested,
                resolved,
                depth + 1,
                (source, reference),
                live=True,
                other_mode=within,
            )

    walk(context.cards, context.path, 0, None, live=False)
    for staged_path, cards in snapshot.items():
        if staged_path in reached:
            continue
        # A staged file no reference here reaches is read whole, as before;
        # the only thing its scan can find beyond its own models is a live
        # reference nested inside it.
        visited.add((staged_path, None, False))
        walk(cards, staged_path, 1, None, live=False)
    # A file walked once in the run's mode and once as one ngspice may read in
    # another gives the same card twice.
    once = {
        (item.path, item.card.line_start, item.read.rule_id): item
        for item in reversed(unread_libraries)
    }
    return _ReachedModels(
        declared, complete, complete and staged_only, unread, list(reversed(once.values()))
    )


def _arity_check(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    """The issues of the one ``validate_netlist_arity`` check named ``rule_id``."""
    return _issue_findings(
        context, rule, (issue for issue in context.arity_issues if issue["check"] == rule.rule_id)
    )


def _mapping(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, Mapping) else {}


def _issue_findings(
    context: _LintContext, rule: LintRule, issues: Iterable[Mapping[str, object]]
) -> list[LintFinding]:
    """A finding of ``rule`` for each validator issue: its line, the directive
    it is on, its message and suggestion, and any ``evidence`` it carries."""
    return [
        _finding(
            context,
            rule,
            line=raw_line if isinstance(raw_line := issue.get("line", 1), int) else 1,
            subject=str(issue.get("directive", "instance")),
            evidence={
                "message": issue.get("message"),
                "suggestion": issue.get("suggestion"),
                **_mapping(issue.get("evidence")),
            },
        )
        for issue in issues
    ]


def _include_relative(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    findings = []
    # A card whose file the server did not find gets include-not-read alone,
    # which says where it looked and what to do.
    not_read = {
        id(unread.card)
        for unread in context.reached_models.unread_libraries
        if unread.read.rule_id is None and unread.read.unread is not None
    }
    for reference in scan_include_references(
        context.cards, context.path, family=context.library_reader.family
    ):
        if is_absolute_reference(reference.raw_path) or id(reference.card) in not_read:
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=reference.card.line_start,
                subject=reference.raw_path,
                evidence={"directive": reference.card.body},
            )
        )
    return findings


def _suffix_mega_milli(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    findings = []
    for card in context.cards:
        if card.kind in {"comment", "blank"}:
            continue
        matches = [match.group(0) for match in _MILLI_SUFFIX_RE.finditer(card.body)]
        if not matches:
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                subject=matches[0],
                evidence={"tokens": matches},
            )
        )
    return findings


def _temp_as_param(
    context: _LintContext,
    rule: LintRule,
) -> list[LintFinding]:
    findings = []
    for card in context.cards:
        if card.kind != "param":
            continue
        try:
            names = [name for name, _token in assigned_params(card)]
        except SpiceLexError:
            # The unreadable-card rule reports it; the names it sets are not known.
            continue
        if not any(name.casefold() == "temp" for name in names):
            continue
        findings.append(
            _finding(
                context,
                rule,
                line=card.line_start,
                subject="TEMP",
                evidence={
                    "directive": card.body,
                },
            )
        )
    return findings


class UnreadableSite(NamedTuple):
    """A card no rule could split into its parts, the lint rule that reports
    it, and what the finding says."""

    card: SpiceCard
    rule_id: str
    detail: str


def unreadable_card_sites(cards: Iterable[SpiceCard], family: str) -> list[UnreadableSite]:
    """Each card no rule could split into its parts (``spice_lex.unreadable_cards``),
    with the rule that reports it for ``family`` and what the finding says.

    For LTspice, a ``.meas`` that ``meas_unclosed_paren_refused`` refuses is
    ``meas-unclosed-paren-ltspice``; ``verify_circuit`` and ``edit_schematic``
    refuse it through the same validator. Any other is ``unreadable-card``:
    what a simulator does with it is not recorded. One answer for the linter
    and ``verify_circuit``, which reports the same cards.
    """
    simulator = DISPLAY.get(family, family)
    sites = []
    for card, error in unreadable_cards(cards):
        refused = meas_unclosed_paren_refused(card, simulator)
        if family == "ltspice" and refused is not None:
            sites.append(
                UnreadableSite(
                    card,
                    "meas-unclosed-paren-ltspice",
                    f"{refused.message} {refused.suggestion}",
                )
            )
            continue
        fix = f" {error.suggestion[:1].upper()}{error.suggestion[1:]}." if error.suggestion else ""
        # Only a card that may connect nodes has its words counted as
        # connected and defined; a .save or .param that cannot be read is not.
        counted = (
            ", and the nodes and names on it count as connected and defined"
            if may_connect_nodes(card)
            else ""
        )
        detail = (
            f"{error.message}: the checks could not split this card into its parts, "
            f"so no rule read them{counted}.{fix}"
        )
        sites.append(UnreadableSite(card, "unreadable-card", detail))
    return sites


def _unreadable_card(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """A card no rule could read, in the deck or a staged include, under the
    rule ``unreadable_card_sites`` files it under: the other rules leave it
    out, so this says so. An include card in a live file that cannot be read
    is reported too, since model-missing says nothing for it."""
    located = [
        (file.path, site)
        for file in context.files
        for site in unreadable_card_sites(file.cards, context.family)
    ]
    if rule.rule_id == "unreadable-card":
        quiet = " Which file it names is not known, so model-missing reported nothing."
        for path, card, _error in context.reached_models.unread:
            (site,) = unreadable_card_sites([card], context.family)
            located.append((path, site._replace(detail=site.detail + quiet)))
    return [
        _finding(
            context,
            rule,
            line=site.card.line_start,
            file=path,
            subject=" ".join(site.card.body.split()),
            evidence={"detail": site.detail},
        )
        for path, site in located
        if site.rule_id == rule.rule_id
    ]


class DefinitionSite(NamedTuple):
    """A subcircuit name defined more than once in one scope of a deck, of
    which its reader keeps no definition in force (:func:`definition_sites`)."""

    card: SpiceCard
    #: ``subckt-defined-twice`` when the reader refuses the deck,
    #: ``subckt-defined-twice-unrecorded`` when what it does is not recorded.
    rule_id: str
    reason: str
    #: The line of every definition of the name, in card order.
    lines: tuple[int, ...]


def definition_sites(
    cards: Sequence[SpiceCard], definitions: DefinitionRule
) -> list[DefinitionSite]:
    """Each name ``cards`` define more than once in one scope that the reader
    of ``definitions`` keeps no definition of (``spice_lex.subckt_definitions``),
    at its first definition: the cards the linter's two rules and
    ``verify_circuit``'s syntax check report, so both say the same thing. A
    name the reader settles (ngspice's first, XVII's last of two) is no site:
    every reader of a body reads the definition in force."""
    sites: list[DefinitionSite] = []
    for answer in subckt_definitions(cards, definitions).unsettled.values():
        assert answer.reason is not None
        sites.append(
            DefinitionSite(
                cards[answer.members[0]],
                "subckt-defined-twice"
                if answer.choice == "refused"
                else "subckt-defined-twice-unrecorded",
                answer.reason,
                tuple(cards[index].line_start for index in answer.members),
            )
        )
    return sites


def _subckt_defined_twice(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """A subcircuit defined more than once in one scope of the deck, which
    the reader refuses (``subckt-defined-twice``) or keeps a definition of
    that is not recorded (``subckt-defined-twice-unrecorded``)."""
    assert context.definitions is not None
    return [
        _finding(
            context,
            rule,
            line=site.card.line_start,
            subject=site.card.name or ".subckt",
            evidence={"lines": list(site.lines), "reason": site.reason},
        )
        for site in definition_sites(context.cards, context.definitions)
        if site.rule_id == rule.rule_id
    ]


def _duplicate_param(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """An instance, ``.model`` or ``.subckt`` card giving one parameter more
    than once: which copy the simulator reads is not known here, so a value a
    caller set on one copy may not be the one that runs."""
    return _issue_findings(context, rule, validate_netlist_duplicate_params(context.cards))


def _repeated_reference(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """One reference on more than one instance card of one scope: a value or
    draw keyed by that reference names more than one device."""
    return _issue_findings(context, rule, validate_netlist_repeated_references(context.cards))


_GENERATOR_RE = re.compile(r"(?i)^\*\s*generated by\s+(ltspice\b.*?)\s*$")


def deck_generator(text: str) -> str | None:
    """The writer a deck's ``* Generated by LTspice ...`` header names, if any.

    Only the first lines are read: the exporter writes the header at the top.
    The header ends in a full stop the build's own name does not have, so it
    is left off and the name reads as the log's banner does. LTspice XVII
    writes no such line.
    """
    for line in text.split("\n", 8)[:8]:
        match = _GENERATOR_RE.match(line.strip())
        if match:
            return match.group(1).rstrip(".")
    return None


# An LTspice export opens with the path of the schematic it came from. LTspice
# 24 and later follow it with the ``* Generated by`` line; XVII writes the path
# alone, so an export that names its schematic and no generator is XVII's or
# an earlier build's.
_EXPORT_SOURCE_RE = re.compile(r"(?i)^\*\s*(?:[a-z]:|\\\\)[^\r\n]*\.asc$")
UNNAMED_EXPORT_WRITER = "LTspice XVII or earlier (an export that names no generator)"


def export_writer(text: str) -> str | None:
    """The LTspice that exported a deck, as far as the deck itself shows.

    The build its ``* Generated by`` line names; otherwise, for a deck that
    opens with the path of its schematic as an export does,
    :data:`UNNAMED_EXPORT_WRITER`; otherwise None.
    """
    named = deck_generator(text)
    if named is not None:
        return named
    first = text.lstrip("\ufeff").split("\n", 1)[0].strip()
    return UNNAMED_EXPORT_WRITER if _EXPORT_SOURCE_RE.match(first) else None


def value_suffix_evidence(site: ValueSuffixSite, *, generated_by: str | None) -> dict[str, Any]:
    """What a non-ASCII suffix site means, shared by the linter and verify_circuit.

    ``reason`` explains; the other keys are facts: the token, the character's
    code point, and either the ASCII spelling of a micro sign or the number the
    simulator reads in place of a character that is no scale at all.
    """
    evidence: dict[str, Any] = {
        "token": site.token,
        "suffix": f"U+{ord(site.suffix):04X}",
    }
    if site.micro:
        spelling = f"{site.number}u{site.tail}"
        evidence["ascii_spelling"] = spelling
        evidence["reason"] = (
            f"'{site.suffix}' is a micro suffix only to a reader that decodes this "
            f"file in the encoding it was written in. {MICRO_SIGN_READERS} Misread, "
            f"{site.token} runs as {site.number}; write {spelling}."
        )
    else:
        evidence["reads_as"] = site.number
        if site.misdecoded_micro:
            intended = f"{site.number}u{site.tail[1:]}"
            evidence["likely_intended"] = intended
            evidence["reason"] = (
                f"'{site.suffix}{site.tail[:1]}' is a UTF-8 "
                "micro sign decoded as cp1252. Neither character is a scale "
                f"suffix, so the simulator reads {site.number}, a factor of 1e6 "
                f"from {intended}. Write {intended} if micro was meant."
            )
        elif site.mojibake:
            evidence["reason"] = (
                f"'{site.suffix}' is how cp1252 shows the first byte of a "
                "multi-byte UTF-8 character, so this text was decoded in an "
                "encoding it was not written in. It is not a scale suffix, so the "
                f"simulator reads {site.number}; if a micro sign was damaged this "
                "way, that is a factor of 1e6. Write the suffix in ASCII: "
                "f p n u m k meg g t."
            )
        else:
            evidence["reason"] = (
                f"'{site.suffix}' is not a scale suffix, so the simulator reads "
                f"{site.number} with no scale. If a scale was meant the value is "
                "wrong by that factor; if none was, drop the character. Scale "
                "suffixes are ASCII: f p n u m k meg g t."
            )
    if generated_by is not None:
        evidence["generated_by"] = generated_by
    return evidence


def _value_suffix_findings(
    context: _LintContext, rule: LintRule, *, mojibake: bool
) -> list[LintFinding]:
    """Non-ASCII suffix sites in the deck and its staged includes.

    ``mojibake`` picks the sites whose suffix shows a mis-decoded file, or
    every other one. A micro sign itself is neither: staging has spelled it
    'u' by the time the deck is linted.
    """
    findings: list[LintFinding] = []
    for path, text, cards, _codec in context.files:
        sites = [
            site
            for site in value_suffix_sites(cards, context.reader.family)
            if not site.micro and site.mojibake == mojibake
        ]
        if not sites:
            continue
        generated_by = deck_generator(text)
        findings.extend(
            _finding(
                context,
                rule,
                line=site.line,
                subject=site.token,
                file=path,
                evidence={
                    **value_suffix_evidence(site, generated_by=generated_by),
                    "directive": site.card.body,
                },
            )
            for site in sites
        )
    return findings


# Byte 0x85 as the server reads an 8-bit file: cp1252's ellipsis. LTspice
# reads it as Latin-1's next-line control.
_BYTE_85 = bytes([0x85]).decode("cp1252")


def _byte_85_ltspice(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """A byte 0x85 in an 8-bit file, with a card after it on the same line.

    LTspice 24 and later end the line at that byte, so what follows it is read
    as a card of its own; XVII reads one line, as the server does. The byte is
    an ellipsis typed in a Western editor, and half of many double-byte
    characters. Silent when the session's LTspice is known to be XVII.
    """
    if context.cp1252_reader is not None:
        return []
    findings: list[LintFinding] = []
    for path, text, _cards, codec in context.files:
        if codec != "cp1252" or _BYTE_85 not in text:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            after = [part.strip() for part in line.split(_BYTE_85)[1:]]
            cards = [part for part in after if part and not part.startswith("*")]
            if not cards:
                continue
            findings.append(
                _finding(
                    context,
                    rule,
                    line=number,
                    subject=cards[0],
                    file=path,
                    evidence={
                        "line": line.strip(),
                        "read_as_cards": cards,
                    },
                )
            )
    return findings


def _holds_c1_control(text: str) -> bool:
    """``text`` holds a control character from U+0080 to U+009F."""
    return any("\x80" <= char <= "\x9f" for char in text)


def _node_control_byte_ltspice(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """A node name in an 8-bit file holding a byte from 0x80 to 0x9F.

    LTspice reads each such byte as a control character, where the server
    shows cp1252's character for most of them. LTspice 26 refuses the card
    ("Expected node name here."); XVII runs it and saves the name with the
    control character, which is not the name the server reads.
    """
    findings: list[LintFinding] = []
    for path, text, cards, codec in context.files:
        # One scan of the file before any card is read: most 8-bit files hold
        # only characters from 0xA0 up (a degree sign, a copyright).
        if codec != "cp1252" or not _holds_c1_control(latin1_reading(text)):
            continue
        for card in cards:
            if card.kind != "instance" or not _holds_c1_control(latin1_reading(card.body)):
                continue
            line = read_instance(card)
            for node in line.nodes if line is not None else ():
                saved = latin1_reading(node)
                if not _holds_c1_control(saved):
                    continue
                findings.append(
                    _finding(
                        context,
                        rule,
                        line=card.line_start,
                        subject=node,
                        file=path,
                        evidence={
                            "card": card.body,
                            "saved_as": saved.encode("unicode_escape").decode("ascii"),
                            "reason": (
                                f"node {node!r} holds a byte from 0x80 to 0x9F, which "
                                "LTspice reads as a control character in an 8-bit "
                                "file. LTspice 26 refuses the card; XVII runs it and "
                                "saves the node under that control character, so ask "
                                "for its signal by the saved name. Rename the node "
                                "with ASCII to avoid both."
                            ),
                        },
                    )
                )
    return findings


def _node_non_ascii_ngspice(context: _LintContext, rule: LintRule) -> list[LintFinding]:
    """A node name holding a character beyond ASCII, in a deck for ngspice.

    ngspice-42 replaces each byte of such a character with ``_``, so the run
    saves ``aé`` as ``a__``, and two names that differ only there (``aé``
    and ``aè``) are one node, shorted with no word in its output (measured).
    What it makes of a name is not modelled: the name is reported.
    """
    findings: list[LintFinding] = []
    for path, text, cards, _codec in context.files:
        if text.isascii():
            continue
        seen: set[str] = set()
        for card in cards:
            if card.kind != "instance":
                continue
            line = read_instance(card)
            for node in line.nodes if line is not None else ():
                if node.isascii() or node in seen:
                    continue
                seen.add(node)
                findings.append(
                    _finding(
                        context,
                        rule,
                        line=card.line_start,
                        subject=node,
                        file=path,
                        evidence={
                            "card": card.body,
                            "reason": (
                                f"node {node!r} holds a character beyond ASCII, each byte of "
                                "which ngspice replaces with '_': the run names the node "
                                "otherwise than the deck does, and two names that differ "
                                "only there are one node, shorted without a warning. "
                                "Rename the node with ASCII."
                            ),
                        },
                    )
                )
    return findings


_ARITY_DISPOSITION: dict[str, Disposition] = {
    severity: disposition for disposition, severity in DISPOSITION_SEVERITY.items()
}

RULES: tuple[LintRule, ...] = (
    LintRule("save-meas-coverage", "blocking", _save_meas_coverage),
    # A warning: the run goes on, but a .save name inside subcircuits spelled
    # otherwise than the reader stores one saves nothing (recorded for
    # LTspice, measured on ngspice-42).
    LintRule("save-name-not-stored", "warning", _save_name_not_stored),
    # A warning: what the reader makes of the name is not established, so no
    # rule refuses on it.
    LintRule("save-meas-spelling-unestablished", "warning", _save_meas_spelling_unestablished),
    # A warning: whether the node is kept is a per-user setting the deck does
    # not decide, off by default (recorded: deck/meas_subckt_node_*).
    LintRule(
        "meas-subckt-node-unsaved-ltspice",
        "warning",
        _meas_subckt_node_unsaved_ltspice,
        family="ltspice",
        remedy="Name the node in a .save to have it kept.",
    ),
    # A warning: the run goes on, under names ngspice changed (measured).
    LintRule("node-non-ascii-ngspice", "warning", _node_non_ascii_ngspice, family="ngspice"),
    LintRule(
        "save-pattern-unrecorded",
        "warning",
        _save_pattern_unrecorded,
        remedy=(
            "A .save names signals by a pattern, or a name whose reading is not "
            "established (save-meas-spelling-unestablished), and which signals "
            "it saves is not known, so the measurements that read them were "
            "not checked. Name the signals in the .save, spelled as the run's "
            "simulator stores them, to have them checked."
        ),
    ),
    # A warning, not blocking: ngspice runs the deck and skips only the
    # top-level .meas, and reading the run relays ngspice's own notice of the
    # skip. Refusing the deck would cost the caller the rest of the run.
    LintRule(
        "meas-ngspice-batch",
        "warning",
        _meas_ngspice_batch,
        family="ngspice",
        remedy=(
            "ngspice batch mode with a raw output skips top-level .meas: "
            "the deck runs but such a measurement is not evaluated, and "
            "reading the run relays ngspice's notice of the skip. Measure "
            "the waveform with analyze_results (signal_stats or value), or "
            "inside a .control block."
        ),
    ),
    # Blocking: on both builds' defaults a .meas that calls a trig function
    # runs cleanly and reads its angle in degrees, where the same expression
    # in a B source is in radians, and a user setting outside the deck can
    # change that unit. The number that comes back is wrong without any sign
    # in the log, which a warning under the default lint mode does not stop.
    LintRule(
        "meas-trig-degrees",
        "blocking",
        _meas_trig_degrees,
        family="ltspice",
        remedy=MEAS_ANGLE_REASON,
    ),
    # The cause, which depends on the mode, is each finding's; what to do is
    # the rule's.
    LintRule(
        "lib-section-ngspice",
        "blocking",
        _lib_section_ngspice,
        family="ngspice",
        remedy=(
            'Set [simulator] ngbehavior = "hsa" in the server config (or '
            "LTSPICE_MCP_NGBEHAVIOR=hsa) and restart the server; ngspice "
            "then loads the section."
        ),
    ),
    # Blocking: native and hsa ngspice stop on a .lib that names no section,
    # and a mode that reads .lib as an include drops every card of a file
    # that declares sections. ngspice-42 then runs on without them, a wrong
    # number with only a missing-include line in the log; ngspice-45 stops on
    # the missing include. Refused before the run for either build.
    LintRule(
        "lib-without-section-ngspice", "blocking", _lib_read_nothing_ngspice, family="ngspice"
    ),
    LintRule(
        "lib-sections-dropped-ngspice", "blocking", _lib_read_nothing_ngspice, family="ngspice"
    ),
    # Blocking: LTspice refuses each of these decks before it runs, or, on XVII
    # for a .meas function or name, fails the measurement the caller asked for.
    LintRule(
        "analysis-count-ltspice",
        "blocking",
        _analysis_count_ltspice,
        family="ltspice",
        remedy=(
            "LTspice runs one analysis per deck (.op may sit beside it) and "
            "refuses a deck with more. Keep one, and run the others as "
            "separate circuits or a variation."
        ),
    ),
    LintRule("meas-function-ltspice", "blocking", _meas_function_ltspice, family="ltspice"),
    LintRule("meas-name-ltspice", "blocking", _meas_name_ltspice, family="ltspice"),
    LintRule("meas-unclosed-paren-ltspice", "blocking", _unreadable_card, family="ltspice"),
    LintRule("lib-section-ltspice", "blocking", _lib_section_ltspice, family="ltspice"),
    LintRule(
        "step-without-values-ltspice", "blocking", _step_without_values_ltspice, family="ltspice"
    ),
    # A warning, not blocking: LTspice 24 and later run another circuit than
    # the one the server reads, XVII the same one, and which build will run
    # the deck is not always known here.
    LintRule(
        "byte-85-ltspice",
        "warning",
        _byte_85_ltspice,
        family="ltspice",
        remedy=(
            "byte 0x85, shown as an ellipsis in a finding, ends the line for "
            "LTspice 24 and later, which read an 8-bit file as Latin-1, "
            "where it is the next-line control. What follows it is read "
            "as a card of its own; LTspice XVII reads one line. Remove "
            "the byte, or save the file as UTF-8."
        ),
    ),
    # A warning: LTspice 26 refuses the card and says so in its log, while
    # XVII runs it under a name the server does not spell the same way.
    LintRule("node-control-byte-ltspice", "warning", _node_control_byte_ltspice, family="ltspice"),
    LintRule("model-missing", "blocking", _model_missing),
    # A warning: the run goes on, and the simulator may find the file in a
    # folder of its own; model-missing says nothing for such a deck.
    LintRule("include-not-read", "warning", _include_not_read),
    # One rule per validate_netlist_arity check, each at the disposition its
    # declared severity names, so suppressing one never silences another.
    *(
        LintRule(check, _ARITY_DISPOSITION[severity], _arity_check)
        for check, severity in ARITY_CHECKS.items()
    ),
    # A warning, not blocking: the builds measured stop on the card, so the run
    # fails with ngspice's own error (tests/test_ngspice_step.py), and what
    # another build does is not checked.
    LintRule(
        "step-ngspice",
        "warning",
        _step_ngspice,
        family="ngspice",
        remedy=(
            "ngspice has no .step: ngspice-42, ngspice-45 and ngspice-47 stop on the card "
            "(\"unimplemented dot command '.step'\"), so the run fails and "
            "holds no results; other builds are not checked. Take the card out "
            "and run the sweep as run_experiments variations (one deck per "
            "value) instead."
        ),
    ),
    LintRule(
        "include-relative",
        "warning",
        _include_relative,
        remedy=(
            "Give the include an absolute path: relative references depend "
            "on deck placement."
        ),
    ),
    LintRule(
        "suffix-mega-milli",
        "warning",
        _suffix_mega_milli,
        remedy="SPICE interprets M as milli; write mega as Meg.",
    ),
    # Blocking, not a warning: a .param TEMP does not set temperature, so the
    # deck simulates cleanly and returns one temperature's answers labelled as
    # several. That silent-wrong-answer class is what this linter exists to
    # stop, and a warning under the default lint mode does not stop it.
    LintRule(
        "temp-as-param",
        "blocking",
        _temp_as_param,
        remedy=(
            "temperature is a simulator axis, not a parameter: a .param "
            "named TEMP is never read as the simulation temperature, so "
            "every point of a temperature sweep solves at the same "
            "temperature and the rows come back identical. Set one "
            "temperature with '.temp <value>' or '.options temp=<value>'. "
            "To sweep it on LTspice, use '.step temp <list>'. ngspice has no "
            ".step and reads no list on .temp: write '.temp {tc}' with "
            "'.param tc=27' and vary tc in run_experiments' variations."
        ),
    ),
    # A warning: the deck runs, but a parameter given twice is read one way or
    # the other, and which is not recorded here.
    LintRule("duplicate-param", "warning", _duplicate_param),
    # A warning: LTspice 26 and XVII each refuse two top-level cards with one
    # spelling of a reference (recorded: log/err_duplicate_name), so that run
    # fails with the simulator's own error; what either does with other
    # repeats is not recorded.
    LintRule("repeated-reference", "warning", _repeated_reference),
    # Blocking: LTspice 26 refuses a deck that defines one subcircuit twice
    # (recorded: deck/subckt_defined_twice), so the run would fail.
    LintRule("subckt-defined-twice", "blocking", _subckt_defined_twice),
    # A warning: the deck may run, but which definition the reader runs is
    # not recorded, so no check here read either body.
    LintRule("subckt-defined-twice-unrecorded", "warning", _subckt_defined_twice),
    # A warning: a card no rule could split into its parts is checked by
    # none, which a caller must know. What a simulator does with it is not
    # recorded, except for the .meas above, so the deck runs.
    LintRule("unreadable-card", "warning", _unreadable_card),
    # Blocking: a suffix that shows a file decoded in an encoding it was not
    # written in. 'Âµ' — a UTF-8 micro sign decoded as cp1252 — is never a
    # scale, so the deck runs at the bare number, a factor of 1e6 off. A micro
    # sign itself never reaches the linter: staging has spelled it 'u' by then,
    # and verify_circuit reports it for a deck that will run elsewhere, as a
    # warning only where a reader it knows of decodes the file otherwise.
    LintRule(
        "value-suffix-mojibake",
        "blocking",
        functools.partial(_value_suffix_findings, mojibake=True),
    ),
    # A warning: any other symbol after a number ('10Ω', '25°C') is read as the
    # bare number, which is usually what it means.
    LintRule(
        "value-suffix-nonascii",
        "warning",
        functools.partial(_value_suffix_findings, mojibake=False),
    ),
)

RULES_BY_ID: dict[str, LintRule] = {rule.rule_id: rule for rule in RULES}


def finding_rule_id(rule_id: str) -> str:
    """How ``verify_circuit`` spells lint rule ``rule_id`` in a finding: with
    ``_`` where the rule's id has ``-``. :func:`lint_rule_of` reads it back."""
    return rule_id.replace("-", "_")


#: The lint rules whose fact another check of ``verify_circuit`` (``syntax``
#: or ``quality``) reports under another id: the rule, and that id. Every
#: other such fact is reported under the rule's own ``verify_circuit``
#: spelling (:func:`finding_rule_id`), as ``element_arity`` is.
REPORTED_ELSEWHERE_AS: dict[str, str] = {
    "duplicate-param": "duplicate_parameter",
    "repeated-reference": "shared_reference",
}


def lint_rule_of(code: str) -> str | None:
    """The lint rule a code names, in the rule's own spelling or in the one
    ``verify_circuit`` writes (:func:`finding_rule_id`); None for a code that
    names no lint rule. It is the one rule whose remedy the finding gets
    (``pointers.remedies``), where ``rule_ids.rules_named`` gives every rule
    an id drops."""
    if code in RULES_BY_ID:
        return code
    spelled = code.replace("_", "-")
    if spelled in RULES_BY_ID and finding_rule_id(spelled) == code:
        return spelled
    return None


@dataclass(frozen=True)
class SaveList:
    """What a deck's ``.save`` cards ask its run's reader to store, read as
    the lint reads them before the run (``_coverage``): each signal named one
    by one, with what the reader stores for it (``device_names.deck_signal``),
    and the probes that name signals by a pattern. ``unreadable`` says a
    ``.save`` card could not be read, so none of its signals is known.
    ``includes`` says the deck reads other files, whose subcircuit instances
    this reading did not see, so a path it found naming no instance is not
    established."""

    entries: tuple[tuple[str, DeckSignal], ...]
    patterns: tuple[str, ...]
    unreadable: bool = False
    includes: bool = False


def save_list(
    deck_text: str, path: Path, reader: Producer, *, ngbehavior: str | None = None
) -> SaveList | None:
    """The deck's ``.save`` list as its run's reader (``reader``) reads it, for
    a check after the run of what the results hold; None for a deck with no
    ``.save`` card, or one whose ``.save`` saves everything, which leaves
    nothing to check. The same reading as the rules above, so a check before
    the run and one after it cannot disagree about what a ``.save`` names."""
    cards = lex_deck(deck_text).cards
    saves = save_cards(cards)
    if not saves or any(save.saves_all for save in saves):
        return None
    if unreadable_cards(save.card for save in saves):
        return SaveList((), (), unreadable=True)
    family = reader.family or DEFAULT_FAMILY
    context = _LintContext(
        text=deck_text,
        path=path,
        cards=cards,
        family=family,
        ngbehavior=ngbehavior,
        definitions=definition_rule(reader),
        reader=reader,
    )
    coverage = _coverage(context)
    if coverage is None:
        return None
    return SaveList(
        tuple((entry.text, entry.read) for entry in coverage.saves),
        tuple(coverage.patterns),
        includes=any(include_head(directive_head(card), reader.family) for card in cards),
    )


def lint_deck(
    deck_text: str,
    path: Path,
    dialect: str | None,
    simulator: type | str | None,
    *,
    suppress: list[str] | set[str] | tuple[str, ...] = (),
    includes: Sequence[tuple[Path, str, str]] = (),
    ngbehavior: str | None = None,
    codec: str = "utf-8",
    cp1252_reader: str | None = None,
    reader: Producer | None = None,
    library: LtspiceLibrary | None = None,
    search_path: SearchPath | None = None,
    authored: Mapping[Path, Path] | None = None,
) -> list[LintFinding]:
    """Run all unsuppressed rules and return fixable findings only.

    ``suppress`` holds rule ids in any spelling a reply reports them by
    (``rule_ids.rules_named``).

    ``includes`` carries the staged include closure as (staged path, staged
    text, codec) snapshots so rules resolve declarations through the snapshot
    instead of re-reading the deck's rewritten references from disk. ``codec``
    is the one the deck was decoded in, as each snapshot's is
    (``StagedFile.codec``); ``cp1252_reader`` is the evidence that the
    session's LTspice reads decks as cp1252 (``services.cp1252_ltspice``).
    ``reader`` is who will read the deck (``services.deck_producer``); None
    reads it as the family's reader of no known build. ``library`` and
    ``search_path`` are, for LTspice, where the build that runs finds a bare
    name (``deck_staging.locate_reference``). ``authored`` maps each staged
    file to the file the user wrote (``StagedDeck.authored_files``), so a
    name left as written is looked for where the user's file is.
    """
    # Imported here, since the table of rule ids reads this module's rules.
    from ltspice_mcp.lib.rule_ids import rules_suppressed

    suppressed = rules_suppressed(suppress)
    family = family_for(dialect, simulator) or DEFAULT_FAMILY
    context = _LintContext(
        text=deck_text,
        path=path,
        cards=lex_deck(deck_text).cards,
        # A deck nothing names is linted as the default family's.
        family=family,
        includes=tuple(includes),
        ngbehavior=ngbehavior,
        codec=codec,
        cp1252_reader=cp1252_reader,
        definitions=definition_rule(reader or Producer(family, None, None)),
        reader=reader or Producer(family, None, None),
        library=library,
        search_path=search_path,
        authored=dict(authored or {}),
    )
    findings: list[LintFinding] = []
    for rule in RULES:
        if rule.rule_id in suppressed:
            continue
        if rule.family is not None and rule.family != context.family:
            continue
        findings.extend(rule.check(context, rule))
    return findings
