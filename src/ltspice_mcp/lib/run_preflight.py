"""Whether a run starts a deck: what a run checks of it before a simulator starts.

:func:`preflight_deck` is the one answer. It stages the deck as a run stages
it (``deck_staging.stage_deck``: its include and ``.lib`` closure, the data
files it reads, the sandbox) and lints the staged deck for the run's
simulator and mode (``lint_rules.lint_deck``). It returns the staging refusal,
or the lint findings, each placed at the file the user wrote
(:meth:`Preflight.place`) and saying what that file says
(:meth:`Preflight.as_written`). ``run_experiments`` stages and lints every circuit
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

import functools
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ltspice_mcp.errors import UnreadableCardError
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    StagedDeck,
    stage_deck,  # noqa: TID251 - the one stager of a deck before a run
    unquote,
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

    def as_written(self, file: Path | str, line: int | None, value: Any) -> Any:
        """``value``, what a finding of the staged closure says of the card at
        ``line`` of ``file``, as the file the user wrote says it: with no path
        of a staged copy in any text of it, and each card quoted as that file
        spells it. Every finding of a staged deck goes through here, a lint
        finding (:func:`_placed`) and a run's own check of the staged deck
        (``circuit_checks.run_checks``)."""
        return value if self._quotes is None else self._quotes.of(Path(file), line, value)

    @functools.cached_property
    def _quotes(self) -> _Quotes | None:
        return _Quotes(self.staged) if self.staged is not None else None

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
            ngbehavior=ngbehavior,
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
    return _replace(found, findings=_placed(found, [dict(f) for f in findings]))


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


def _placed(found: Preflight, findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each lint finding at the file the user wrote (:meth:`Preflight.place`),
    saying what that file says (:meth:`Preflight.as_written`)."""
    placed: list[dict[str, Any]] = []
    for finding in findings:
        at = finding["at"]
        file, line = at["file"], at.get("line")
        where, extra = found.place(file, line)
        evidence = found.as_written(file, line, finding["evidence"])
        placed.append(
            {
                **finding,
                "at": where,
                "subject": found.as_written(file, line, finding["subject"]),
                "evidence": {**evidence, **extra} if extra else evidence,
            }
        )
    return placed


#: What may stand beside a path in a text: no part of a longer path or name.
#: After a folder, a path in it may go on.
_BEFORE_A_PATH = r"(?<![\w./\\-])"
_AFTER_A_PATH = r"(?![\w/\\-]|\.\w)"
_AFTER_A_FOLDER = r"(?![\w-]|\.\w)"


def _replaced(text: str, spellings: Mapping[str, str], after: str = _AFTER_A_PATH) -> str:
    """``text`` with each path of ``spellings`` in it replaced, the longest
    first, in one pass, so no replacement is itself replaced."""
    held = sorted((path for path in spellings if path in text), key=len, reverse=True)
    if not held:
        return text
    pattern = _BEFORE_A_PATH + "(?:" + "|".join(map(re.escape, held)) + ")" + after
    return re.sub(pattern, lambda match: spellings[match[0]], text)


def _with_escapes(spellings: Mapping[str, str]) -> dict[str, str]:
    """``spellings``, and each path as a text quoted with ``repr`` holds it,
    which doubles the backslashes of a Windows path."""
    return {
        **{repr(path)[1:-1]: repr(written)[1:-1] for path, written in spellings.items()},
        **spellings,
    }


def _spellings(path: Path) -> tuple[str, str]:
    """The ways the server spells the path of a staged copy: as staging was
    given its folder, and resolved."""
    return str(path), str(canonical(path))


@dataclass
class _Card:
    """One card of a staged file: the texts that quote it whole, and the
    paths of staged copies on it, each mapped to its source's spelling."""

    whole: dict[str, str] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)


class _Quotes:
    """What a staged copy says, as the file it copies says it.

    Staging changes two things on a card: a path, which it points at the
    staged copy (``StagedDeck.rewrites``), and a micro-sign suffix, which it
    spells ``u``. A text that quotes a whole card, or the path on it, becomes
    the source's; a staged copy named inside any other text becomes the path
    as the card spells it, or, on another card, the file it copies."""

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
        self._rewrites = {canonical(path): found for path, found in staged.rewrites.items()}
        self._read: dict[Path, dict[int, _Card]] = {}

    def of(self, file: Path, line: int | None, value: Any) -> Any:
        """``value``, said of the card at ``line`` of the staged ``file``, with
        every text in it as the source has it."""
        if isinstance(value, Mapping):
            return {name: self.of(file, line, item) for name, item in value.items()}
        if isinstance(value, list):
            return [self.of(file, line, item) for item in value]
        return self._text(canonical(file), line, value) if isinstance(value, str) else value

    def _text(self, file: Path, line: int | None, text: str) -> str:
        cards = self._cards(file)
        # A finding of a physical line is of the card that line is part of.
        own = max((start for start in cards if line is not None and start <= line), default=None)
        card = cards[own] if own is not None else _Card()
        for whole in (card.whole, self._whole):
            if text in whole:
                return whole[text]
        text = _replaced(_replaced(text, card.paths), self._copies)
        return _replaced(text, self._folders, _AFTER_A_FOLDER)

    @functools.cached_property
    def _whole(self) -> dict[str, str]:
        """The whole-card quotes of every card, for a finding that quotes a
        card at another place than its own."""
        return {
            copy: written
            for file in self._files
            for card in self._cards(file).values()
            for copy, written in card.whole.items()
        }

    @functools.cached_property
    def _copies(self) -> dict[str, str]:
        """Every staged copy, in each way the server spells its path, mapped
        to the file it copies."""
        return _with_escapes(
            {copy: str(source) for path, source in self._copied for copy in _spellings(path)}
        )

    @functools.cached_property
    def _folders(self) -> dict[str, str]:
        """The folder of every staged copy mapped to the folder of the file it
        copies, for a text that names a file no copy was made of, or where
        the lint looked for one."""
        return {
            copy: str(source.parent)
            for path, source in self._copied
            for copy in _spellings(path.parent)
        }

    @property
    def _copied(self) -> list[tuple[Path, Path]]:
        return [
            (entry.staged_path, entry.path)
            for entry in self._staged.manifest
            if entry.staged_path is not None
        ]

    def _cards(self, file: Path) -> dict[int, _Card]:
        if file not in self._read:
            self._read[file] = self._read_cards(file)
        return self._read[file]

    def _read_cards(self, file: Path) -> dict[int, _Card]:
        """Each card of the staged file by the line it starts on; none of a
        file staging copied as it is. Staging rewrites a card in place, so
        the copy and its source hold their cards at the same lines; of a file
        whose cards do not line up, only the paths are known."""
        held, source = self._files.get(file), self._sources.get(file)
        data = self._staged.source_contents.get(canonical(source)) if source else None
        if held is None or source is None or data is None:
            return {}
        staged_text, is_deck = held
        source_text, _encoding = decode_circuit_bytes(
            data, "deck" if is_deck else "include", source
        )
        if source_text == staged_text:
            return {}
        read = lex_deck if is_deck else lex
        copies, sources = read(staged_text).cards, read(source_text).cards
        cards = {card.line_start: _Card() for card in copies}
        if [card.line_start for card in copies] == [card.line_start for card in sources]:
            for copy, written in zip(copies, sources, strict=True):
                if copy.body != written.body:
                    # A finding quotes a card by its body, by the body with
                    # single spaces, or by its first line.
                    cards[copy.line_start].whole.update(
                        {
                            copy.body: written.body,
                            " ".join(copy.body.split()): " ".join(written.body.split()),
                            copy.raw_lines[0].rstrip(): written.raw_lines[0].rstrip(),
                        }
                    )
        for rewrite in self._rewrites.get(file, ()):
            card = cards.setdefault(rewrite.line, _Card())
            staged_path, written_path = unquote(rewrite.staged), unquote(rewrite.written)
            card.whole[staged_path] = written_path
            if rewrite.copied:
                card.paths |= _with_escapes({staged_path: written_path})
                card.paths[rewrite.staged] = rewrite.written
        return cards
