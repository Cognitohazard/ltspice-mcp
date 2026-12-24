"""The mechanical findings of a circuit, and what a run reports of them.

Three questions are answered here, and nowhere else:

* what the sheet rules (``lib/sheet_findings.py``) find of a sheet
  (:func:`sheet_findings_of`), which ``edit_schematic``, ``verify_circuit``
  and a run all ask;
* what the deck checks find of a deck (:func:`deck_findings`): the netlist
  validators that ``verify_circuit``'s ``quality`` check reports, of which a
  run reports a node wired to one terminal and a net with no DC path to
  ground;
* what a run reports of the circuit it runs (:func:`run_checks`): the run
  sheet rules on the sheet's bytes, the deck checks on the staged deck, each
  deck finding placed on the sheet through the export, and what could not be
  checked.

A finding is built in the shared shape (``tools/_base.FINDING_SCHEMA``) by
the builders below, so one fact reads the same from every tool. Nothing here
touches the event loop: callers run it with ``asyncio.to_thread``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath
from typing import Any

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.deck_staging import scan_include_references
from ltspice_mcp.lib.export_nets import ExportedPin, exported_pins
from ltspice_mcp.lib.hierarchy import SemanticProfile
from ltspice_mcp.lib.nets import qualified_pin
from ltspice_mcp.lib.rule_ids import rules_suppressed
from ltspice_mcp.lib.schematic_scene import Scene, build_scene, scene_of_text, sheet_view
from ltspice_mcp.lib.sheet_findings import RULES, Finding, SheetView, not_compared, open_pins
from ltspice_mcp.lib.sheet_findings import (
    findings as _sheet_rules,  # noqa: TID251 - this module is the one reader of the sheet rules
)
from ltspice_mcp.lib.spice_lex import SpiceCard, lex_deck
from ltspice_mcp.lib.spice_lex_views import read_instance
from ltspice_mcp.lib.spice_validator import (
    IncludeSnapshot,
    NotRead,
    NotReadCause,
    floating_nets,  # noqa: TID251 - this module is the one reader of the deck checks
    validate_netlist_bias_topology,  # noqa: TID251 - this module is the one reader of the deck checks
    validate_netlist_dangling_nodes,  # noqa: TID251 - this module is the one reader of the deck checks
    validate_netlist_directive_refs,
    validate_netlist_duplicate_params,
    validate_netlist_repeated_references,
)
from ltspice_mcp.lib.symbol_library import AmbiguousName, SymbolResolver

# ---------------------------------------------------------------------------
# Which rules a run reports
# ---------------------------------------------------------------------------

#: The sheet rules a run reports: those that say what simulates (families
#: ``electrical`` and ``structural``), not how the sheet reads (``drawing``).
#: Two are left out. ``unresolved_symbol``: in a run the export succeeded, so
#: LTspice found the symbol and the server's library did not; that is a gap in
#: what the check read, stated in ``not_checked``, not a fact of the circuit.
#: ``duplicate_parameter``: the deck lint's ``duplicate-param`` reports the
#: same repeated parameter on the export's card in the same reply.
RUN_SHEET_RULES: frozenset[str] = frozenset(
    rule_id
    for rule_id, rule in RULES.items()
    if rule.family in ("electrical", "structural")
    and rule_id not in ("unresolved_symbol", "duplicate_parameter")
)

#: The deck checks a run reports, in the order it reports them.
DECK_RULES: tuple[str, ...] = ("dangling_node", "floating_net")

#: The rules whose findings stop a run's cases before they are submitted.
#: None does: a run goes on and reports what the checks found, since an open
#: pin is often intended and every simulator runs such a circuit.
BLOCKING_RULES: frozenset[str] = frozenset()

#: The rules that name a pin on nothing of a sheet; a ``dangling_node`` whose
#: pins they all name is the same fact and is left out.
OPEN_PIN_RULES: frozenset[str] = frozenset({"floating_pin", "a_device_open_pins"})

#: The version of the record a job stores (``CircuitChecks.record``).
RECORD_VERSION = 1

# ---------------------------------------------------------------------------
# The shared finding shape
# ---------------------------------------------------------------------------


def finding(
    *,
    rule_id: str,
    severity: str,
    at: dict[str, Any],
    subject: str,
    evidence: Any,
    ok: bool = False,
) -> dict[str, Any]:
    """One finding in the shared shape. ``at`` + ``subject`` are always present.

    ``severity`` names an input condition — ``error`` for a fault that breaks
    the deck, ``warning`` for a real discrepancy, ``observation`` for a fact the
    model weighs — never a trust verdict.
    """
    return {
        "rule_id": rule_id,
        "severity": severity,
        "ok": ok,
        "evidence": evidence,
        "at": at,
        "subject": subject,
    }


def plain(value: Any) -> Any:
    """``value`` as JSON holds it: a tuple as a list, at any depth."""
    if isinstance(value, tuple | list):
        return [plain(item) for item in value]
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    return value


def sheet_finding(
    found: Finding,
    path: Path,
    *,
    subject: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A sheet finding in the shared shape, called what the registry calls its rule.

    It is at its first point and, unless told otherwise, about its parts (else
    that point, else the rule), with its detail, parts and points as evidence,
    and the rule's own named values (a pin, a label's text) beside them.
    """
    at: dict[str, Any] = {"file": str(path)}
    if found.points:
        at["x"], at["y"] = found.points[0]
    if subject is None:
        if found.refs:
            subject = " & ".join(found.refs)
        elif found.points:
            subject = f"({found.points[0][0]},{found.points[0][1]})"
        else:
            subject = found.rule
    if evidence is None:
        evidence = {
            "detail": found.detail,
            "refs": list(found.refs),
            "coords": [list(point) for point in found.points],
            **plain(found.facts),
        }
    return finding(
        rule_id=found.rule,
        severity=RULES[found.rule].severity,
        at=at,
        subject=subject,
        evidence=evidence,
    )


def rule_finding(
    issue: Mapping[str, object], path: Path, *, rule_id: str, severity: str
) -> dict[str, Any]:
    """A netlist-validator issue in the shared finding shape.

    Every netlist rule reports ``{line, directive, message, suggestion}``, and
    may add an ``evidence`` mapping, so the conversion is one function rather
    than one per rule.
    """
    detail = str(issue.get("message", ""))
    suggestion = issue.get("suggestion")
    if suggestion:
        detail = f"{detail} {suggestion}"
    card = str(issue.get("directive", ""))
    at: dict[str, Any] = {"file": str(path)}
    line_no = issue.get("line")
    if isinstance(line_no, int):
        at["line"] = line_no
    return finding(
        rule_id=rule_id,
        severity=severity,
        at=at,
        subject=card or str(path.name),
        evidence={
            "detail": detail,
            "card": card,
            **(dict(extra) if isinstance(extra := issue.get("evidence"), Mapping) else {}),
        },
    )


def label_island_finding(found: Finding, path: Path) -> dict[str, Any]:
    """A net joined only by labels, as a fact for the model to weigh: whether a
    given rail is acceptable that way is its call."""
    return sheet_finding(
        found,
        path,
        subject=found.facts["net"],
        evidence={
            "net": found.facts["net"],
            "stub_count": len(found.points),
            "coords": [[x, y] for x, y in found.points],
            "detail": found.detail,
        },
    )


#: The sheet rules each of ``verify_circuit``'s checks reports, as the
#: registry assigns them.
RULES_OF_CHECK: dict[str, tuple[str, ...]] = {
    check: tuple(rule.rule_id for rule in RULES.values() if rule.check == check)
    for check in ("symbols", "layout", "quality", "export")
}


def check_findings(
    found: list[Finding], path: Path, check: str
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The findings of the sheet rules ``check`` reports, and their counts by rule."""
    rows: list[dict[str, Any]] = []
    total: dict[str, int] = {}
    for one in found:
        if one.rule not in RULES_OF_CHECK[check]:
            continue
        total[one.rule] = total.get(one.rule, 0) + 1
        if one.rule == "label_island":
            rows.append(label_island_finding(one, path))
        elif one.rule == "unresolved_symbol":
            # About the symbol, whose parts the evidence names.
            rows.append(sheet_finding(one, path, subject=one.facts["symbol"]))
        else:
            rows.append(sheet_finding(one, path))
    return rows, total


# ---------------------------------------------------------------------------
# A sheet's findings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SheetCheck:
    """A sheet as the rules read it, and what they found of it.

    ``not_compared`` says what the drawing rules that ran compared nothing
    with, because no recording shows where LTspice draws it
    (``sheet_findings.not_compared``).
    """

    scene: Scene
    view: SheetView
    findings: list[Finding]
    not_compared: list[str] = field(default_factory=list)


def sheet_findings_of(
    data: bytes | str,
    path: Path,
    resolver: SymbolResolver,
    rules: Collection[str] | None = None,
) -> SheetCheck:
    """What the sheet rules ``rules`` (every rule when None) find of a sheet.

    ``data`` is the sheet's bytes as read from ``path``, or its text when it
    is not written yet (the text an edit is about to write); its symbols are
    found with ``resolver``, the session's for ``path``. Raises ``OSError`` or
    ``ValueError`` for a sheet that cannot be read.
    """
    scene = (
        scene_of_text(data, path, resolver)
        if isinstance(data, str)
        else build_scene(path, resolver, data)
    )
    view = sheet_view(scene)
    # No rule asked for (a render alone) reads nothing of the sheet.
    if rules == set():
        return SheetCheck(scene, view, [])
    return SheetCheck(scene, view, _sheet_rules(view, rules), not_compared(view, rules))


# ---------------------------------------------------------------------------
# A deck's findings
# ---------------------------------------------------------------------------

Validator = Callable[[list[SpiceCard], SemanticProfile, Sequence[IncludeSnapshot]], list[dict]]

#: The netlist rules: each rule's id, its severity, and the validator that
#: answers it.
#
# ``dangling_node`` is legal SPICE — bias fragments and deliberately
# unterminated test decks leave nodes open on purpose — so it is a fact the
# model weighs, matching the ``floating_pin`` observation its .asc sibling
# reports for the same geometry.
#
# The other two are real discrepancies between what the deck says and what it
# can compute: a directive naming something no element declares resolves to
# nothing, and a net with no DC path to ground has no defined operating point.
#
# ``duplicate_parameter`` is a fact too: an instance giving a parameter twice
# is read by the simulator one way or another, and which is not known here.
#
# ``shared_reference`` is a warning: a value, probe or draw keyed by the
# reference names more than one device. The sheet finding of the same name
# reports two parts of a schematic with one reference.
NETLIST_RULES: dict[str, tuple[str, Validator]] = {
    "dangling_node": (
        "observation",
        lambda cards, reader, _includes: validate_netlist_dangling_nodes(cards, reader),
    ),
    "undefined_reference": (
        "warning",
        lambda cards, reader, _includes: validate_netlist_directive_refs(cards, reader),
    ),
    "floating_net": ("warning", validate_netlist_bias_topology),
    "duplicate_parameter": (
        "observation",
        lambda cards, _reader, _includes: validate_netlist_duplicate_params(cards),
    ),
    "shared_reference": (
        "warning",
        lambda cards, _reader, _includes: validate_netlist_repeated_references(cards),
    ),
}


@dataclass(frozen=True)
class DeckIssue:
    """One issue a netlist rule found: the rule, its severity, and the
    validator's ``{line, directive, message, suggestion, evidence}``."""

    rule_id: str
    severity: str
    issue: Mapping[str, object]


@dataclass(frozen=True)
class DeckCheck:
    """What the netlist rules found of a deck, and the subcircuits whose body
    ``floating_net`` did not read (it takes each as tying every port to
    ground, so it finds nothing through it)."""

    issues: list[DeckIssue]
    #: Each subcircuit not read, with the line of the first card calling it
    #: and the cause.
    not_read: dict[str, NotRead]


def deck_findings(
    cards: list[SpiceCard],
    reader: SemanticProfile,
    rules: Iterable[str] = DECK_RULES,
    includes: Sequence[IncludeSnapshot] = (),
) -> DeckCheck:
    """What the netlist rules ``rules`` find of the deck ``cards``, read by
    ``reader``, with the subcircuit definitions of ``includes`` (the staged
    snapshots a run reads; ``verify_circuit`` reads one file and passes
    none)."""
    issues: list[DeckIssue] = []
    not_read: dict[str, NotRead] = {}
    for rule_id in rules:
        severity, validate = NETLIST_RULES[rule_id]
        if rule_id == "floating_net":
            # The floating nets and the subcircuits they did not read come
            # from one reading of the deck and its includes.
            found = floating_nets(cards, reader, includes)
            found_issues, not_read = found.issues, found.not_read
        else:
            found_issues = validate(cards, reader, includes)
        issues.extend(DeckIssue(rule_id, severity, issue) for issue in found_issues)
    return DeckCheck(issues, not_read)


def netlist_findings(
    path: Path,
    cards: list[SpiceCard],
    reader: SemanticProfile,
    rules: Iterable[str] = tuple(NETLIST_RULES),
) -> list[dict[str, Any]]:
    """``verify_circuit``'s findings of the netlist at ``path``: what the
    netlist rules find of its ``cards``, and the subcircuits whose body was
    not read (:func:`not_read_findings`)."""
    check = deck_findings(cards, reader, rules)
    rows = [
        rule_finding(issue.issue, path, rule_id=issue.rule_id, severity=issue.severity)
        for issue in check.issues
    ]
    return [*rows, *not_read_findings(check.not_read, path)]


def _not_read_said(names: Sequence[str], cause: NotReadCause) -> str:
    """Why the deck checks did not read the body of each subcircuit of
    ``names``, which share ``cause``, and what follows: the one writer of the
    sentence, for ``verify_circuit`` and for a run. It speaks of the files this
    check read: a run can read others, such as an include read live."""
    listed = ", ".join(names)
    one = len(names) == 1
    if cause == "no_definition":
        why = f"The definition{'' if one else 's'} of {listed} {'is' if one else 'are'} in no file this check read"
    elif cause == "several_definitions":
        why = (
            f"{listed} {'is' if one else 'are each'} defined more than once and this check "
            "read none of the definitions"
        )
    else:
        why = f"A card in the definition of {'' if one else 'each of '}{listed} could not be read"
    said = (
        f"{why}, so no floating net is reported through {'it: it' if one else 'them: each'} "
        "may tie any of its ports to ground."
    )
    if cause == "several_definitions":
        said += f" Rename or delete all but one{'' if one else ' of each'}."
    return said


def not_read_findings(
    not_read: Mapping[str, NotRead], path: Path, callers: Mapping[int, str] | None = None
) -> list[dict[str, Any]]:
    """``verify_circuit``'s statement of each subcircuit whose body the deck
    checks did not read, with why, at the first card that calls it: it reads the one
    file it is given, where a run reads the deck's staged includes too. For
    a sheet's export, ``callers`` gives the reference of the card on each
    line of the export: the finding is then on the sheet ``path`` and names
    that reference, with the export's line."""
    rows = []
    for name, (line, cause) in not_read.items():
        evidence: dict[str, Any] = {
            "detail": _not_read_said([name], cause),
            "subcircuit": name,
        }
        at: dict[str, Any] = {"file": str(path), "line": line}
        if callers is not None:
            at = {"file": str(path)}
            evidence["export_line"] = line
            if (ref := callers.get(line)) is not None:
                evidence["refs"] = [ref]
        rows.append(
            finding(
                rule_id="subcircuit_not_read",
                severity="observation",
                at=at,
                subject=name,
                evidence=evidence,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# A deck's findings on a sheet
# ---------------------------------------------------------------------------


def _nodes_of(issue: Mapping[str, object]) -> list[str]:
    """The nodes a deck issue names (``node`` or ``nodes`` of its evidence)."""
    evidence = issue.get("evidence")
    if not isinstance(evidence, Mapping):
        return []
    if isinstance(node := evidence.get("node"), str):
        return [node]
    nodes = evidence.get("nodes")
    return [str(node) for node in nodes] if isinstance(nodes, list) else []


@dataclass(frozen=True)
class SheetPlaces:
    """Where the export puts each pin of a sheet: what a deck finding of the
    sheet's export is placed by. ``pins`` are in the export's card order;
    ``places`` give each pin's point on the sheet; ``open_pins`` are the pins
    a ``floating_pin`` or ``a_device_open_pins`` finding names, each spelled
    by ``qualified_pin``."""

    sheet: Path
    pins: list[ExportedPin] = field(default_factory=list)
    places: dict[tuple[str, str], tuple[int, int]] = field(default_factory=dict)
    open_pins: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls, sheet: Path, export_text: str, view: SheetView | None, found: Iterable[Finding]
    ) -> SheetPlaces:
        """The places of the sheet ``view`` (None when the sheet could not be
        read) in ``export_text``; ``found`` are the sheet rules' findings."""
        if view is None:
            return cls(sheet)
        parts = [
            (part.ref, part.element, [name for name, _x, _y in part.pins])
            for part in view.parts
            if part.ref and not part.missing and part.pins
        ]
        places = {
            (part.ref, name): (x, y)
            for part in view.parts
            if not part.missing
            for name, x, y in part.pins
        }
        return cls(sheet, exported_pins(export_text, parts), places, frozenset(open_pins(found)))

    def pins_on(self, nodes: Collection[str]) -> list[ExportedPin]:
        """The pins the export puts on any of ``nodes``, in card order. LTspice
        reads node names without regard to case."""
        folded = {node.casefold() for node in nodes}
        return [pin for pin in self.pins if pin.node.casefold() in folded]

    def same_as_an_open_pin(self, issue: DeckIssue) -> bool:
        """Whether ``issue`` is a ``dangling_node`` whose pins are all pins a
        sheet finding already names as on nothing: the same fact."""
        if issue.rule_id != "dangling_node":
            return False
        on = self.pins_on(_nodes_of(issue.issue))
        return bool(on) and all(qualified_pin(pin.reference, pin.pin) in self.open_pins for pin in on)

    def finding(self, issue: DeckIssue) -> dict[str, Any]:
        """A deck finding of the export placed on the sheet: at the pin of
        the card the validator reports that is on the finding's node, else the
        first pin on it; with only the file when no pin of the sheet is on it
        (a node inside a block's subcircuit, a part whose symbol was not
        found, a sheet that could not be read), the export's line and the
        reference of the card the validator reports then giving the place."""
        nodes = _nodes_of(issue.issue)
        on = self.pins_on(nodes)
        line = issue.issue.get("line")
        card = str(issue.issue.get("directive", ""))
        evidence: dict[str, Any] = {
            "detail": rule_finding(
                issue.issue, self.sheet, rule_id=issue.rule_id, severity=issue.severity
            )["evidence"]["detail"],
            "card": card,
        }
        extra = issue.issue.get("evidence")
        if isinstance(extra, Mapping):
            evidence.update(extra)
        at: dict[str, Any] = {"file": str(self.sheet)}
        if on:
            evidence["pins"] = [qualified_pin(pin.reference, pin.pin) for pin in on]
            first = next((pin for pin in on if pin.line == line), on[0])
            place = self.places.get((first.reference, first.pin))
            if place is not None:
                at["x"], at["y"] = place
        if isinstance(line, int):
            evidence["export_line"] = line
        refs = list(dict.fromkeys(pin.reference for pin in on))
        if not refs and card.split():
            refs = [card.split()[0]]
            evidence["refs"] = refs
        return finding(
            rule_id=issue.rule_id,
            severity=issue.severity,
            at=at,
            subject=" & ".join(refs) if refs else card,
            evidence=evidence,
        )


def sheet_deck_findings(places: SheetPlaces, check: DeckCheck) -> list[dict[str, Any]]:
    """The deck findings of a sheet's export, placed on the sheet, less each
    ``dangling_node`` that only repeats an open pin the sheet rules name."""
    return [
        places.finding(issue) for issue in check.issues if not places.same_as_an_open_pin(issue)
    ]


def export_findings(
    sheet: Path,
    export_text: str,
    view: SheetView | None,
    found: Iterable[Finding],
    reader: SemanticProfile,
) -> list[dict[str, Any]]:
    """``verify_circuit``'s deck checks of a sheet's export: placed on the
    sheet ``view`` (whose sheet rules found ``found``) as a run places them,
    with the subcircuits whose body was not read stated, since it reads the
    export alone."""
    cards = lex_deck(export_text).cards
    check = deck_findings(cards, reader)
    rows = sheet_deck_findings(SheetPlaces.of(sheet, export_text, view, found), check)
    callers = {
        card.line_start: line.ref
        for card in cards
        if card.kind == "instance" and (line := read_instance(card)) is not None
    }
    return [*rows, *not_read_findings(check.not_read, sheet, callers)]


# ---------------------------------------------------------------------------
# What a run reports
# ---------------------------------------------------------------------------

def _not_checked(check: str, reason: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"check": check, "reason": reason, "detail": detail, **extra}


def _symbol_rows(view: SheetView, exported: bool) -> list[dict[str, Any]]:
    """The row saying which parts' symbols the session cannot use, each symbol
    in its one sentence (``UnresolvedSymbol.detail``). Its remedy is the
    ``unresolved_symbol`` rule's, which the receipt's hint says
    (``receipts._with_findings_said``)."""
    if not view.unresolved:
        return []
    found_by_ltspice = " LTspice found it, since the export ran." if exported else ""
    symbols: list[dict[str, Any]] = []
    for symbol in view.unresolved:
        row: dict[str, Any] = {"symbol": symbol.symbol, "parts": list(symbol.references)}
        if symbol.problem:
            row["problem"] = symbol.problem
        symbols.append(row)
    return [
        _not_checked(
            "sheet_rules",
            "symbol_not_found",
            " ".join(symbol.detail for symbol in view.unresolved) + found_by_ltspice,
            symbols=symbols,
        )
    ]


def _block_rows(view: SheetView, resolver: SymbolResolver) -> list[dict[str, Any]]:
    """The row naming the hierarchical blocks whose own sheets were not checked."""
    blocks: list[str] = []
    for part in view.parts:
        if part.missing or not part.symbol:
            continue
        try:
            own = resolver.block_sheet(part.symbol)
        except AmbiguousName:
            own = None
        if own is not None:
            blocks.append(part.name)
    if not blocks:
        return []
    return [
        _not_checked(
            "sheet_rules",
            "block_sheets_not_checked",
            f"The sheet rules read this sheet only, not the own sheet of {', '.join(blocks)}; "
            "the deck checks read the export, which holds what the blocks hold.",
            parts=blocks,
            remedy="verify_circuit on each block's own sheet checks it.",
        )
    ]


#: What a run says of the card at a line of a staged deck, as the file the
#: user wrote says it.
AsWritten = Callable[[int | None, Any], Any]


@dataclass(frozen=True)
class DeckReading:
    """How a run's deck checks read a deck of one circuit: by ``reader``,
    placed on the sheet by ``places`` (None for a netlist at ``source``),
    less the rules the request suppresses. ``as_written`` gives what is said
    of the card at a line of the staged deck as the source says it
    (``Preflight.as_written``)."""

    source: Path
    reader: SemanticProfile
    places: SheetPlaces | None
    suppress: frozenset[str]
    as_written: AsWritten

    def rows(
        self, text: str, includes: Sequence[IncludeSnapshot]
    ) -> tuple[list[dict[str, Any]], dict[str, NotRead]]:
        """The deck checks' findings of ``text``, placed and suppressed, and
        the subcircuits whose body they did not read."""
        check = deck_findings(lex_deck(text).cards, self.reader, DECK_RULES, includes)
        # Before a finding is built of it, since its subject is made of the card.
        check = replace(
            check,
            issues=[
                replace(
                    one, issue=self.as_written(line if isinstance(line, int) else None, one.issue)
                )
                for one in check.issues
                for line in (one.issue.get("line"),)
            ],
        )
        rows = (
            sheet_deck_findings(self.places, check)
            if self.places is not None
            else [
                rule_finding(
                    issue.issue, self.source, rule_id=issue.rule_id, severity=issue.severity
                )
                for issue in check.issues
            ]
        )
        return [row for row in rows if row["rule_id"] not in self.suppress], check.not_read


@dataclass
class CircuitChecks:
    """What a run's checks found of one circuit, after suppression: the
    findings and the rows saying what was not checked, each without its
    circuit, which the job's source record names. ``deck`` is how a case's
    own deck is read (:meth:`add_case`), ``base`` what the circuit's deck
    gave (the very rows of ``findings``), and ``not_read`` the subcircuits
    whose body the deck checks did not read, by the cause (:meth:`leave_unread`);
    None and empty when there was no deck."""

    findings: list[dict[str, Any]] = field(default_factory=list)
    not_checked: list[dict[str, Any]] = field(default_factory=list)
    deck: DeckReading | None = None
    base: list[dict[str, Any]] = field(default_factory=list)
    not_read: dict[NotReadCause, list[str]] = field(default_factory=dict)
    #: The cases checked on their own that lack each finding of ``base``, by
    #: its index there.
    lacking: dict[int, list[str]] = field(default_factory=dict)

    def leave_unread(self, not_read: Mapping[str, NotRead]) -> None:
        """Add the subcircuits one deck of the circuit left unread. A name two
        cases leave unread for two causes is under both."""
        for name, (_line, cause) in not_read.items():
            names = self.not_read.setdefault(cause, [])
            if name not in names:
                names.append(name)

    def record(self) -> dict[str, Any]:
        """What the job's source record stores: one ``subcircuit_not_read``
        row for each cause."""
        not_checked = copy.deepcopy(self.not_checked)
        not_checked.extend(
            _not_checked(
                "deck_checks",
                "subcircuit_not_read",
                _not_read_said(names, cause),
                subcircuits=list(names),
            )
            for cause, names in self.not_read.items()
        )
        return {
            "version": RECORD_VERSION,
            "findings": copy.deepcopy(self.findings),
            "not_checked": not_checked,
        }

    def add_case(self, case_id: str, text: str, includes: Sequence[IncludeSnapshot] = ()) -> None:
        """Check one case's staged deck, with the includes it reads, and add
        each finding it has that the circuit's deck has not, naming the cases
        it holds for; a finding of the circuit's deck it lacks is noted for
        :meth:`settle`. Two findings are one fact when they name the same
        rule, line and nodes (:func:`_fact`): a case's card can name another
        model or value at the same place."""
        if self.deck is None:
            return
        rows, not_read = self.deck.rows(text, includes)
        self.leave_unread(not_read)
        facts = {_fact(one) for one in rows}
        base = {_fact(held) for held in self.base}
        for index, held in enumerate(self.base):
            if _fact(held) not in facts:
                self.lacking.setdefault(index, []).append(case_id)
        for one in rows:
            if _fact(one) in base:
                continue
            for held in self.findings:
                if "cases" in held["evidence"] and _fact(held) == _fact(one):
                    held["evidence"]["cases"].append(case_id)
                    break
            else:
                one["evidence"]["cases"] = [case_id]
                self.findings.append(one)

    def settle(self, case_ids: Sequence[str]) -> None:
        """Name, on each finding of the circuit's deck that a case checked on
        its own lacks, the cases of ``case_ids`` it holds for, and drop one
        that holds for none."""
        dropped: list[int] = []
        for index, cases in self.lacking.items():
            held = [case for case in case_ids if case not in cases]
            if held:
                self.base[index]["evidence"]["cases"] = held
            else:
                dropped.append(index)
        gone = {id(self.base[index]) for index in dropped}
        self.findings = [one for one in self.findings if id(one) not in gone]
        self.lacking = {}


def _fact(one: Mapping[str, Any]) -> tuple[Any, ...]:
    """What makes a deck finding one fact across the cases of a run: its
    rule, its line (of the deck, or of a sheet's export) and its nodes."""
    evidence = one.get("evidence", {})
    line = one.get("at", {}).get("line", evidence.get("export_line"))
    return (one["rule_id"], line, tuple(_nodes_of({"evidence": evidence})))


def connectivity_of(
    text: str, copies: Mapping[str, str] | None = None
) -> tuple[tuple[str, str], ...]:
    """What of a deck a variation can change that can change what the deck
    checks find: each instance's model token (for an ``X`` instance it names
    the subcircuit, and so which ports reach ground) and each file and
    section an ``.include`` or ``.lib`` card names. A case whose deck
    differs from its circuit's here is checked on its own
    (:meth:`CircuitChecks.add_case`); a value or a parameter changes no node
    and no card that joins them. ``copies`` maps the file name of each
    include a case copied to the name of the file it copies, so a card
    pointed at the copy reads as the card it was: what the copy holds is
    compared on its own."""
    cards = lex_deck(text).cards
    read = [
        (line.ref.casefold(), (line.model or "").casefold())
        for card in cards
        if card.kind == "instance" and (line := read_instance(card)) is not None
    ]
    for reference in scan_include_references(cards, Path(), family=None, exists=_no_file):
        path = PurePath(reference.raw_path)
        named = (copies or {}).get(path.name)
        written = str(path.with_name(named)) if named is not None else reference.raw_path
        read.append((reference.head, f"{written} {reference.section or ''}"))
    return tuple(read)


def _no_file(_path: Path) -> bool:
    """Whether a file is there, asked of no file: an include is told by its
    text, not by what the disk holds."""
    return False


def run_checks(
    *,
    source: Path,
    sheet: bytes | None,
    deck: str | None,
    includes: Sequence[IncludeSnapshot],
    reader: SemanticProfile | None,
    resolver: SymbolResolver | None,
    as_written: AsWritten | None,
    suppress: Collection[str] = (),
    deck_missing: tuple[str, str] | None = None,
) -> CircuitChecks:
    """What a run reports of the circuit at ``source``.

    ``sheet`` is the bytes of a sheet the export read (None for a netlist),
    with ``resolver`` the session's for it; ``deck`` the staged deck's text
    (for a sheet, its export) with its staged ``includes``, read by
    ``reader``. When there is no deck, ``deck_missing`` is the reason code
    and detail of the row saying so. ``as_written`` gives what is said of a
    card of the staged deck as the file the user wrote says it, None with no
    deck. A ``reader`` that stands in for a
    simulator whose reading is not recorded (QSPICE, Xyce) is said to.
    """
    suppressed = rules_suppressed(suppress)
    checks = CircuitChecks()
    found: list[Finding] = []
    view: SheetView | None = None
    if sheet is not None:
        assert resolver is not None
        try:
            read = sheet_findings_of(sheet, source, resolver, RUN_SHEET_RULES | OPEN_PIN_RULES)
        except (OSError, ValueError, NetlistError) as exc:
            checks.not_checked.append(
                _not_checked(
                    "sheet_rules",
                    "sheet_unreadable",
                    f"The sheet could not be read, so no sheet rule ran: {exc}",
                    remedy="verify_circuit on the sheet names what it could not read.",
                )
            )
        else:
            view, found = read.view, read.findings
            checks.findings.extend(
                sheet_finding(one, source)
                for one in found
                if one.rule in RUN_SHEET_RULES and one.rule not in suppressed
            )
            checks.not_checked.extend(_symbol_rows(view, exported=deck is not None))
            checks.not_checked.extend(_block_rows(view, resolver))
    if deck is None:
        if deck_missing is not None:
            reason, detail = deck_missing
            checks.not_checked.append(_not_checked("deck_checks", reason, detail))
        return checks
    assert reader is not None and as_written is not None
    places = SheetPlaces.of(source, deck, view, found) if sheet is not None else None
    checks.deck = DeckReading(source, reader, places, suppressed, as_written)
    checks.base, not_read = checks.deck.rows(deck, includes)
    checks.leave_unread(not_read)
    checks.findings.extend(checks.base)
    if reader.stands_in:
        checks.not_checked.append(
            _not_checked(
                "deck_checks",
                "read_as_ltspice",
                "The deck checks read the deck as LTspice reads it: how this simulator "
                "reads it is not recorded.",
            )
        )
    return checks


def rows_of(circuit: str, stored: Mapping[str, Any] | None) -> tuple[list[dict], list[dict]]:
    """One circuit's findings and ``not_checked`` rows as a reply gives them,
    each naming ``circuit``, from what its source record stores. A record
    with nothing stored was written before runs checked their circuits."""
    if stored is None:
        return [], [
            {
                "circuit": circuit,
                "check": "circuit_checks",
                "reason": "not_recorded",
                "detail": "This job was recorded by a release that did not check its circuits.",
            }
        ]
    return (
        [{"circuit": circuit, **one} for one in stored.get("findings", [])],
        [{"circuit": circuit, **one} for one in stored.get("not_checked", [])],
    )
