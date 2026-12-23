"""Whether a run starts a deck: what a run checks of it before a simulator starts.

:func:`preflight_deck` is the one answer. It stages the deck as a run stages
it (``deck_staging.stage_deck``: its include and ``.lib`` closure, the data
files it reads, the sandbox) and lints the staged deck for the run's
simulator and mode (``lint_rules.lint_deck``). It returns the staging refusal,
or the lint findings, each placed at the file the user wrote
(:meth:`Preflight.place`). ``run_experiments`` stages and lints every circuit
through it, and ``verify_circuit``'s ``preflight`` check asks it as a run with
no ``execution`` and default options does, so the two answer one question
with one function: no other code stages or lints a deck before a run
(``stage_deck`` and ``lint_deck`` are banned elsewhere in ``pyproject.toml``).

What the function derives from the simulator, so that no caller passes a
second reading of it: the build that decodes decks as cp1252
(``services.cp1252_ltspice``), the LTspice library and search path a bare name
is found in (``simulator.ltspice_library_of``, ``ltspice_search_path_of``), the
simulator's own library folders (``simulator.simulator_library_roots``) and the
LTspice builds the session runs (``services.session_ltspice_builds``). The
facts of a run request (its variations, its cases, ``suppress``, ``lint``,
``allow_live_includes``) are the caller's arguments.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ltspice_mcp.errors import UnreadableCardError
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    StagedDeck,
    stage_deck,  # noqa: TID251 - the one stager of a deck before a run
    verify_staged_manifest,
)
from ltspice_mcp.lib.encoding import decode_circuit_bytes, read_spice_text
from ltspice_mcp.lib.lint_rules import (
    RULES_BY_ID,
    lint_deck,  # noqa: TID251 - the one linter of a deck before a run
)
from ltspice_mcp.lib.redirect import canonical, same_location
from ltspice_mcp.lib.spice_lex import lex, lex_deck
from ltspice_mcp.lib.spice_lex_views import card_as_written

if TYPE_CHECKING:
    from ltspice_mcp.lib.simulator_build import Producer
    from ltspice_mcp.state import SessionState


#: What refuses a deck before any lint rule runs: a reference staging cannot
#: stage, and a card no reader can split into its parts.
Refusal = DeckStagingError | UnreadableCardError


@dataclass(frozen=True)
class Preflight:
    """What a run checks of one deck before a simulator starts.

    ``deck`` is the deck handed in, ``origin`` the file the user wrote: the
    deck itself, or the sheet a deck was exported from. ``refusal`` is the
    staging refusal, and then ``findings`` is empty, since a run lints only a
    staged deck. ``findings`` are the lint findings at the user's file
    (:meth:`place`); ``observations`` are staging's and the manifest's.
    """

    deck: Path
    origin: Path
    simulator: type
    dialect: str | None
    ngbehavior: str | None
    staged: StagedDeck | None
    refusal: Refusal | None = None
    findings: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    #: Of an exported deck, the reference each card's line starts with: the
    #: part a fact of the export's line is placed by on the sheet.
    export_refs: Mapping[int, str] = field(default_factory=dict)

    @property
    def blocking(self) -> list[dict[str, Any]]:
        """The findings on which a run with ``lint: "block"`` does not start
        the circuit: those of a blocking rule."""
        return [
            finding
            for finding in self.findings
            if RULES_BY_ID[finding["rule_id"]].disposition == "blocking"
        ]

    @property
    def exported(self) -> bool:
        """Whether the deck was exported from the file the user wrote."""
        return not same_location(self.deck, self.origin)

    def place(self, file: Path | str, line: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Where a fact of the staged closure is, in the file the user wrote:
        the ``at`` of a finding, and what its ``evidence`` adds.

        A staged copy is named by the file it copies. A line of a deck
        exported from a sheet is placed at the sheet, the line then given as
        the export's (``export_line``), as the deck checks place a fact of a
        sheet's export that no pin carries, with the reference its card
        starts with (``refs``). Any other file is the user's, at its line."""
        written = self._written(Path(file))
        if written is None or not same_location(written, self.deck) or not self.exported:
            at: dict[str, Any] = {"file": str(written or file)}
            if line is not None:
                at["line"] = line
            return at, {}
        if line is None:
            return {"file": str(self.origin)}, {}
        extra: dict[str, Any] = {"export_line": line}
        if (ref := self.export_refs.get(line)) is not None:
            extra["refs"] = [ref]
        return {"file": str(self.origin)}, extra

    def _written(self, file: Path) -> Path | None:
        """The file the user wrote that ``file`` is: itself, or the source of
        a staged copy; the deck handed in is named as it was handed in."""
        if self.staged is not None:
            source = _authored(self.staged).get(canonical(file))
            if source is not None:
                file = source
        if same_location(file, self.deck):
            return self.deck
        return file


def _authored(staged: StagedDeck) -> dict[Path, Path]:
    """Each staged file, by its resolved path, mapped to the file it copies:
    the deck to the deck handed in, an include to its source."""
    return {
        canonical(staged.staged_deck): staged.source_path,
        **{canonical(included.staged_path): included.source for included in staged.includes},
    }


def preflight_deck(
    state: SessionState,
    deck: Path,
    *,
    origin: Path,
    staging_root: Path,
    simulator: type,
    reader: Producer,
    ngbehavior: str | None,
    allow_live_includes: bool = False,
    suppress: Collection[str] = (),
    lint: bool = True,
    windows_paths: bool = False,
    compact_digests: Collection[str] = (),
) -> Preflight:
    """Stage ``deck`` into ``staging_root`` and lint the staged copy as a run
    on ``simulator`` reads it, in ngspice mode ``ngbehavior``, by ``reader``.

    ``origin`` is the file the user wrote (``stage_deck``): ``deck`` itself,
    or the sheet it was exported from, beside which its relative references
    are read. ``lint`` False stages only (a run's ``lint: "off"``). A staging
    refusal is returned, not raised, with no finding; any other error
    propagates. Blocking: it reads and writes files, and may read the
    simulator's program file."""
    from ltspice_mcp.lib.services import cp1252_ltspice, session_ltspice_builds
    from ltspice_mcp.lib.simulator import (
        ltspice_library_of,
        ltspice_search_path_of,
        simulator_dialect,
        simulator_library_roots,
    )
    from ltspice_mcp.lib.simulator_build import executable_identity

    # Whether two paths are one file is asked of ``redirect.same_location``,
    # which answers False for a relative path, so both are made absolute
    # here, where they enter; ``absolute`` keeps the user's spelling.
    deck, origin = deck.absolute(), origin.absolute()
    dialect = simulator_dialect(simulator)
    # A micro sign spelled 'u' changes what a value means only to an LTspice
    # that decodes decks as cp1252, so only then is it reported.
    cp1252_reader = cp1252_ltspice(state, executable_identity(simulator))
    # Where the LTspice the run is on finds a bare name: its build's library
    # and its LibrarySearchPath (deck_staging.locate_reference).
    library = ltspice_library_of(simulator)
    search_path = ltspice_search_path_of(simulator, state.config.ltspice_ini)
    found = Preflight(deck, origin, simulator, dialect, ngbehavior or None, None)
    if found.exported:
        found = _replace(found, export_refs=_card_refs(read_spice_text(deck)))
    try:
        staged = stage_deck(
            deck,
            staging_root,
            state.allowed_paths(),
            # A schematic is simulated through an exported netlist, so without
            # this the manifest describes only that export, and an edited .asc
            # would be invisible to every check made over the run's record.
            origin=origin,
            dialect=dialect,
            allow_live_includes=allow_live_includes,
            windows_paths=windows_paths,
            compact_digests=compact_digests,
            # LTspice's own .asc netlister appends a .lib into the install's
            # model library on every schematic with a MOSFET on it, so without
            # this no transistor sheet stages under a sandbox that leaves the
            # install out.
            simulator_roots=simulator_library_roots(simulator),
            cp1252_reader=cp1252_reader,
            stated_builds=session_ltspice_builds(state),
            library=library,
            search_path=search_path,
        )
    except (DeckStagingError, UnreadableCardError) as exc:
        return _replace(found, refusal=exc)
    found = _replace(
        found,
        staged=staged,
        observations=[*staged.observations, *verify_staged_manifest(staged.manifest)],
    )
    if not lint:
        return found
    try:
        findings = lint_deck(
            staged.text,
            staged.staged_deck,
            dialect,
            simulator,
            suppress=list(suppress),
            # The staged closure's own snapshots: on a Windows-native staging
            # route the deck's rewritten references cannot be re-read from the
            # Linux side, and a model defined in an include must not lint as
            # missing.
            includes=include_snapshots(staged),
            ngbehavior=ngbehavior,
            codec=staged.codec,
            cp1252_reader=cp1252_reader,
            reader=reader,
            library=library,
            search_path=search_path,
            authored=staged.authored_files,
        )
    except UnreadableCardError as exc:
        return _replace(found, refusal=exc)
    return _replace(found, findings=_placed(found, staged, [dict(f) for f in findings]))


def include_snapshots(staged: StagedDeck) -> list[tuple[Path, str, str]]:
    """The staged closure's own snapshots, as the lint and the circuit checks
    read them: each staged include's path, text and codec."""
    return [(included.staged_path, included.text, included.codec) for included in staged.includes]


def _card_refs(text: str) -> dict[int, str]:
    """The first word of each card of ``text``, by the line it starts on: the
    reference a sheet's deck checks name a card of its export by
    (``circuit_checks.SheetPlaces.finding``)."""
    return {
        card.line_start: words[0]
        for card in lex_deck(text).cards
        if (words := card_as_written(card).split())
    }


def _replace(found: Preflight, **changes: Any) -> Preflight:
    from dataclasses import replace

    return replace(found, **changes)


def _placed(
    found: Preflight, staged: StagedDeck, findings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Each lint finding at the file the user wrote (:meth:`Preflight.place`),
    with each card it quotes as that file has it: a staged copy names its
    references by their staged paths and spells a micro sign ``u``."""
    quotes = _CardQuotes(staged)
    placed: list[dict[str, Any]] = []
    for finding in findings:
        at = finding.get("at") or {}
        file = at.get("file")
        if not isinstance(file, str):
            placed.append(finding)
            continue
        where, extra = found.place(file, at.get("line"))
        evidence = finding.get("evidence")
        if isinstance(evidence, dict):
            evidence = {**quotes.requoted(Path(file), evidence), **extra}
        elif extra:
            evidence = extra
        placed.append({**finding, "at": where, "evidence": evidence})
    return placed


class _CardQuotes:
    """The cards of each staged file as its source spells them, read once
    per file, for a finding that quotes a card of the staged copy."""

    def __init__(self, staged: StagedDeck) -> None:
        self._staged = staged
        # Each staged file's text, and whether it is the deck.
        self._files: dict[Path, tuple[str, bool]] = {
            canonical(staged.staged_deck): (staged.text, True),
            **{
                canonical(included.staged_path): (included.text, False)
                for included in staged.includes
            },
        }
        self._sources = _authored(staged)
        self._read: dict[Path, Mapping[str, str]] = {}

    def requoted(self, file: Path, evidence: dict[str, Any]) -> dict[str, Any]:
        quotes = self._quotes(canonical(file))
        if not quotes:
            return evidence
        return {name: _requote(value, quotes) for name, value in evidence.items()}

    def _quotes(self, file: Path) -> Mapping[str, str]:
        if file not in self._read:
            self._read[file] = self._read_quotes(file)
        return self._read[file]

    def _read_quotes(self, file: Path) -> Mapping[str, str]:
        """Each card body of the staged file mapped to the source's card at
        the same line, where the two differ. Staging rewrites a card in
        place, so both hold their cards at the same lines; a file whose cards
        do not line up is not requoted."""
        held = self._files.get(file)
        source = self._sources.get(file)
        if held is None or source is None:
            return {}
        data = self._staged.source_contents.get(canonical(source))
        if data is None:
            return {}
        staged_text, is_deck = held
        source_text, _encoding = decode_circuit_bytes(
            data, "deck" if is_deck else "include", source
        )
        read = lex_deck if is_deck else lex
        staged_cards = read(staged_text).cards
        source_cards = read(source_text).cards
        if [card.line_start for card in staged_cards] != [
            card.line_start for card in source_cards
        ]:
            return {}
        return {
            copy.body: written.body
            for copy, written in zip(staged_cards, source_cards, strict=True)
            if copy.body != written.body
        }


def _requote(value: Any, quotes: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return quotes.get(value, value)
    if isinstance(value, list):
        return [_requote(item, quotes) for item in value]
    return value
