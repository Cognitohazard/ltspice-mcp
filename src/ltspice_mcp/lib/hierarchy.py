"""Read-only, bounded elaboration of an explicitly supported initial SPICE deck.

Runtime identity is a tuple of reference segments; source occurrences retain
file, physical line and section. Captured inputs are per-file revisions, not an
atomic filesystem snapshot. The pure resolver never consults the filesystem.
Local definitions, conditional structure and opaque control programs are refused.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from ltspice_mcp.errors import MultiplierRewriteStop, NetlistError
from ltspice_mcp.lib import NETLIST_SUFFIX_TEXT, NETLIST_SUFFIXES
from ltspice_mcp.lib.continuation import Unfilled, inspect_call
from ltspice_mcp.lib.deck_nodes import GROUND, node_kind
from ltspice_mcp.lib.deck_nodes import unestablished_reason as _unestablished_node
from ltspice_mcp.lib.deck_staging import (
    DEFAULT_INCLUDE_DEPTH,
    UNDECIDED_READER,
    FileFacts,
    IncludeReference,
    LibraryReader,
    card_sections,
    library_read,
    locate_reference,
    read_in_another_mode,
    scan_include_references,
    unquote,
    unreadable_references,
)
from ltspice_mcp.lib.device_names import (
    Naming,
    device_address,
    fold_name,
    naming_for,
    path_text,
    spelled_name,
)
from ltspice_mcp.lib.encoding import decode_circuit_bytes, decode_spice_bytes_with_encoding
from ltspice_mcp.lib.hierarchy_expr import (
    NGSPICE_M_EXEMPT,
    NGSPICE_M_TAKERS,
    Environment,
    NumericFact,
    card_copies,
    references_sibling,
    scaled_geometry,
)
from ltspice_mcp.lib.ngspice_compat import multiplies_m
from ltspice_mcp.lib.pathutil import resolve_safe_path, with_roots
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_lex import (
    Definition,
    DefinitionRule,
    SpiceCard,
    SpiceLexError,
    TokenKind,
    definition_rule,
    directive_head,
    find_matching_ends,
    include_head,
    is_options_card,
    is_orphan_continuation,
    lex_deck,
    settle_definitions,
)
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    ModelCard,
    SubcktCard,
    card_tokens,
    global_names,
    unreadable_card,
)
from ltspice_mcp.lib.stored_values import OtherReading, readings_of_cards

MAX_BYTES = 16 * 1024 * 1024
MAX_CARDS = 100_000
MAX_INSTANCES = 20_000
MAX_INSTANCE_DEPTH = 32
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SAFE_NODE = re.compile(r"[A-Za-z0-9_]+\Z")

if TYPE_CHECKING:
    from ltspice_mcp.lib.simulator import LtspiceLibrary, SearchPath


#: The families whose reading of a hierarchy this module models. The sites
#: that decide whether a run gets a profile read ``SUPPORTED_FAMILIES``; the
#: capability table (``capabilities``) declares ``hierarchy`` a gap for every
#: other family, and a test holds the two to each other.
Family = Literal["ltspice", "ngspice"]
SUPPORTED_FAMILIES: frozenset[str] = frozenset(get_args(Family))

#: The call that reads a deck's hierarchy, for the messages that refer to it.
HIERARCHY_CALL = inspect_call("hierarchy", path=Unfilled("deck"), simulator=Unfilled("simulator"))

ESTABLISHED_NGBEHAVIOR: frozenset[str] = frozenset({"", "hsa", "kiltpsa"})
"""The ngspice modes whose reading rules this module follows were checked
against ngspice for (``tests/test_hierarchy.py``,
``test_discovery_to_real_device_operating_point``), spelled as ngspice reads
them: it matches mode letters case-sensitively, so ``HSA`` is native mode to
it. In any other mode ``gnd`` is refused, as in ``kiltpsa``; a duplicate
``.param`` is refused in every mode but ``hsa``; the sectioned ``.lib`` rule
reads the mode's letters as in any mode. ``inspect`` answers in such a mode
only where ngspice confirms the values (``hierarchy_check``), and code that
edits a deck by these rules refuses (``require_established``)."""


def established_modes() -> str:
    """The established modes, for a message."""
    return ", ".join(repr(mode) for mode in sorted(ESTABLISHED_NGBEHAVIOR))


@dataclass(frozen=True)
class SemanticProfile:
    """Who reads the deck a hierarchy is resolved for: the simulator family,
    ngspice's compatibility mode, the spelling of names inside subcircuit
    instances (``naming``, which ``device_names.naming_for`` derives from the
    reader's ``Producer``), and which definition of a subcircuit defined
    twice it keeps (``definitions``, which ``spice_lex.definition_rule``
    derives from the same ``Producer``). Built for a run or a query by
    :meth:`of`; built with a family alone, it reads as that family's reader
    of no known build does."""

    simulator: Family
    ngbehavior: str | None = None
    evaluation_context: str = "initial_deck"
    naming: Naming | None = None
    definitions: DefinitionRule | None = None
    #: The profile stands in for a family with no profile of its own (QSPICE,
    #: Xyce, or none detected; ``of``'s ``definitions_of``), whose reading of
    #: a library is not decided (``library_reader``).
    stands_in: bool = False
    #: For LTspice, where the build that reads the deck finds a bare name
    #: (``deck_staging.locate_reference``); None for a profile given none,
    #: such as one that reads staged copies.
    library: LtspiceLibrary | None = None
    search_path: SearchPath | None = None

    def __post_init__(self) -> None:
        if self.simulator not in SUPPORTED_FAMILIES:
            raise NetlistError("hierarchy supports ltspice or ngspice")
        if self.simulator == "ltspice" and self.ngbehavior is not None:
            raise NetlistError("ngbehavior is only valid for ngspice")
        if self.simulator == "ngspice" and self.ngbehavior is None:
            raise NetlistError("ngspice hierarchy requires its effective ngbehavior")
        if self.evaluation_context != "initial_deck":
            raise NetlistError("hierarchy supports only initial_deck evaluation context")
        if self.naming is None:
            object.__setattr__(self, "naming", naming_for(Producer(self.simulator, None, None)))
        elif self.naming.family != self.simulator:
            raise NetlistError("a profile's naming is its own simulator's")
        if self.definitions is None:
            object.__setattr__(
                self, "definitions", definition_rule(Producer(self.simulator, None, None))
            )

    @property
    def ltspice_build(self) -> str | None:
        """The recorded LTspice build that reads the deck, as ``naming``
        spells it (``LTspice 26``, ``LTspice XVII``), or None when the reader
        is not LTspice or is a build with no recording of its own (``naming``
        then carries a note). Where the builds compute an expression
        differently, it decides (``hierarchy_expr._power``)."""
        naming = self.naming
        if self.simulator != "ltspice" or naming is None or naming.note is not None:
            return None
        return naming.read_as

    @classmethod
    def of(
        cls,
        producer: Producer,
        ngbehavior: str | None,
        *,
        definitions_of: Producer | None = None,
        library: LtspiceLibrary | None = None,
        search_path: SearchPath | None = None,
    ) -> SemanticProfile:
        """The profile of a deck ``producer`` reads, in ngspice's
        ``ngbehavior`` mode (None for any other simulator): the one
        constructor a run or a query builds its profile with.

        ``definitions_of`` is the simulator that will read the deck when a
        family with no profile of its own (QSPICE, Xyce) is read through
        ``producer``'s: which definition of a subcircuit defined twice is in
        force is that simulator's answer, never ``producer``'s.

        ``library`` and ``search_path`` are, for an LTspice reader, the
        library and ``LibrarySearchPath`` of the build that reads the deck
        (``simulator.ltspice_library_of``, ``ltspice_search_path_of``)."""
        if producer.family not in SUPPORTED_FAMILIES:
            raise NetlistError("hierarchy supports ltspice or ngspice")
        family: Family = "ngspice" if producer.family == "ngspice" else "ltspice"
        return cls(
            family,
            ngbehavior if family == "ngspice" else None,
            naming=naming_for(producer),
            definitions=definition_rule(definitions_of or producer),
            stands_in=definitions_of is not None and definitions_of.family != producer.family,
            library=library if family == "ltspice" else None,
            search_path=search_path if family == "ltspice" else None,
        )

    @property
    def subckt_rule(self) -> DefinitionRule:
        """``definitions``, set by the time a profile exists."""
        assert self.definitions is not None
        return self.definitions

    @property
    def library_reader(self) -> LibraryReader:
        """Who reads the deck's ``.lib`` cards (``deck_staging.library_read``):
        for a profile that stands in for another family, the reader whose
        reading is not decided (``UNDECIDED_READER``), as before."""
        if self.stands_in:
            return UNDECIDED_READER
        return LibraryReader(
            self.simulator, self.ngbehavior, library=self.library, search_path=self.search_path
        )

    @property
    def names(self) -> Naming:
        """``naming``, set by the time a profile exists."""
        assert self.naming is not None
        return self.naming

    @property
    def xvii_names(self) -> bool:
        """The LTspice is XVII (or IV), which spells a node or device inside a
        subcircuit without each instance's X, as its raw names it."""
        return self.names.xvii

    def record(self) -> dict[str, Any]:
        """The profile as a cursor binding and a native record's digest hold
        it: what decides the answer, and nothing that changes when it does not
        (the note on an unrecorded build goes once a run names the build)."""
        return {
            "simulator": self.simulator,
            "ngbehavior": self.ngbehavior,
            "evaluation_context": self.evaluation_context,
            "xvii_names": self.xvii_names,
        }

    def reply(self) -> dict[str, Any]:
        """The profile as a reply carries it: :meth:`record`, and which
        recorded build the names are spelled as, and why when it is another's."""
        return {
            **self.record(),
            "names_read_as": self.names.read_as,
            "names_note": self.names.note,
        }

    @property
    def established(self) -> bool:
        """Whether the reader's rules for this profile were checked against
        the simulator (``ESTABLISHED_NGBEHAVIOR``); always for LTspice."""
        return self.simulator != "ngspice" or (self.ngbehavior or "") in ESTABLISHED_NGBEHAVIOR


def require_established(profile: SemanticProfile, purpose: str) -> None:
    """Refuse ``purpose`` in a mode the reader's rules were not checked for.

    Code that edits a deck by the reader's answers calls this: those answers
    are not confirmed against ngspice there, as ``inspect`` confirms them.
    """
    reason = unestablished_reason(profile, purpose)
    if reason is not None:
        raise NetlistError(reason)


def unestablished_reason(profile: SemanticProfile, purpose: str) -> str | None:
    """Why ``purpose`` is refused in ``profile``'s mode, or None when its
    rules are established."""
    if profile.established:
        return None
    return (
        f"unsupported hierarchy ngbehavior {profile.ngbehavior!r} for {purpose}: the "
        f"hierarchy reader's rules are established for {established_modes()} only; set "
        "[simulator] ngbehavior to hsa or kiltpsa (unset, the server uses kiltpsa) and "
        f"restart the server. {HIERARCHY_CALL} still reads the deck in this "
        "mode where ngspice confirms its values."
    )


@dataclass(frozen=True)
class CapturedFile:
    path: Path
    content: bytes
    existence: tuple[tuple[Path, bool], ...]
    targets: tuple[tuple[str, Path | None], ...]
    #: Why each reference whose file was not found reads nothing
    #: (``deck_staging.Located.unread``), by the name as written.
    missing: tuple[tuple[str, str], ...] = ()
    #: The names each folder a lookup listed held (``FileFacts.entries``).
    listings: tuple[tuple[Path, tuple[str, ...]], ...] = ()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass(frozen=True)
class Source:
    path: str
    line: int
    section: str | None
    definition: str | None = None


@dataclass(frozen=True)
class Node:
    scope: tuple[str, ...]
    name: str
    voltage_trace: str | None
    reason: str | None = None


@dataclass(frozen=True)
class ModelDefinition:
    name: str
    source: Source
    raw: str
    level: float | None


@dataclass(frozen=True)
class ResolvedInstance:
    instance: tuple[str, ...]
    reference: str
    element: str
    source: Source
    raw: str
    nodes: tuple[Node, ...]
    connectivity_reason: str | None
    model_name: str | None
    model_source: Source | None
    model_reason: str | None
    value: NumericFact
    parameters: tuple[tuple[str, NumericFact], ...]
    environment: tuple[tuple[str, NumericFact], ...]
    geometry: tuple[tuple[str, NumericFact], ...]
    ports: tuple[tuple[str, Node], ...]
    device: str | None
    save: str | None
    address_reason: str | None
    model_family: tuple[ModelDefinition, ...] = ()
    #: How many parallel copies the simulator builds from this card
    #: (``hierarchy_expr.card_copies``); None for a card that takes no ``m``.
    multiplier: NumericFact | None = None

    def row(self) -> dict[str, Any]:
        return {
            "instance": list(self.instance),
            "reference": self.reference,
            "element": self.element,
            "source": asdict(self.source),
            "raw": self.raw,
            "nodes": [{**asdict(n), "scope": list(n.scope)} for n in self.nodes],
            "connectivity_reason": self.connectivity_reason,
            "model": {
                "name": self.model_name,
                "source": asdict(self.model_source) if self.model_source else None,
                "reason": self.model_reason,
                "family": [
                    {"name": model.name, "source": asdict(model.source), "level": model.level}
                    for model in self.model_family
                ],
            },
            "value": asdict(self.value),
            "parameters": {k: asdict(v) for k, v in self.parameters},
            "environment": {k: asdict(v) for k, v in self.environment},
            "geometry": {k: asdict(v) for k, v in self.geometry},
            "ports": {k: {**asdict(v), "scope": list(v.scope)} for k, v in self.ports},
            "address": {"device": self.device, "save": self.save, "reason": self.address_reason},
        }


@dataclass(frozen=True)
class Hierarchy:
    profile: SemanticProfile
    instances: tuple[ResolvedInstance, ...]
    inputs: tuple[CapturedFile, ...]
    definitions: tuple[_Definition, ...] = ()
    occurrences: tuple[ActiveOccurrence, ...] = ()
    library_bindings: tuple[LibraryBinding, ...] = ()
    scale: NumericFact = field(default_factory=lambda: NumericFact("1", 1.0, status="resolved"))
    include_bindings: tuple[IncludeBinding, ...] = ()
    #: The subcircuits ngspice rewrites for ``m`` (``_rewritten_for_m``).
    m_rewritten: frozenset[str] = frozenset()
    #: The deck the hierarchy was read from.
    root: Path | None = None
    #: Each value of an active card that a recorded LTspice build reads as
    #: another number than this hierarchy gives (``stored_values``).
    readings: tuple[OtherReading, ...] = ()

    def binding(self) -> dict[str, Any]:
        return {
            "profile": self.profile.record(),
            "inputs": [
                {
                    "path": str(f.path),
                    "sha256": f.digest,
                    "existence": [(str(p), exists) for p, exists in f.existence],
                    "targets": [(raw, str(p) if p else None) for raw, p in f.targets],
                }
                for f in self.inputs
            ],
        }


@dataclass(frozen=True)
class ActiveOccurrence:
    card: SpiceCard
    source: Source


_Occurrence = ActiveOccurrence


@dataclass(frozen=True)
class LibraryBinding:
    source: Source
    target: Path
    section: str


@dataclass(frozen=True)
class IncludeBinding:
    source: Source
    target: Path
    section: str | None


@dataclass(frozen=True)
class _Definition:
    view: SubcktCard
    source: Source
    body: tuple[_Occurrence, ...]
    closer: Source


def _refuse_unreadable_references(
    cards: list[SpiceCard], path: Path, family: str | None
) -> None:
    """Refuse an include or library card of ``family`` that cannot be split into parts,
    before the include and section readers raise on it: which file or
    section it opens is not known."""
    for card, error in unreadable_references(cards, family):
        raise unreadable_card(card, error, path)


def _assignments(
    card: SpiceCard, *, only: bool = False, where: str | None = None
) -> dict[str, str]:
    result: dict[str, str] = {}
    tokens = card_tokens(card, where)[1:]
    if card.kind == "model":
        # Its parameter list's own parts, as the model view reads them.
        tokens = ModelCard.from_card(card).param_tokens()
    for token in tokens:
        if token.kind == TokenKind.KEY_VALUE:
            assert token.key is not None and token.value is not None
            key = token.key.casefold()
            if key in result:
                raise NetlistError(f"duplicate assignment {token.key} at line {card.line_start}")
            result[key] = token.value
        elif only:
            if not result or token.kind not in {TokenKind.BARE, TokenKind.PARENED}:
                raise NetlistError(f"unsupported parameter assignment at line {card.line_start}")
            # Foundry .param expressions can be unbraced and spaced. Keep the
            # whole expression as a fact; unsupported functions remain unresolved.
            last_key = next(reversed(result))
            result[last_key] += " " + token.text
    return result


def parse_hierarchy_cards(
    content: bytes, *, root: bool, path: Path | None = None
) -> list[SpiceCard]:
    # Root decks begin with a title; included fragments begin with a card.
    # Explicit validation below handles active boundaries, including definitions
    # whose body includes another file. Inactive sections cannot poison a read.
    text, _ = decode_circuit_bytes(content, "deck" if root else "include", path)
    return lex_deck(text, title=root).cards


def walk_active(
    root: Path,
    get_file: Callable[[Path, int], CapturedFile],
    profile: SemanticProfile,
    library_bindings: list[LibraryBinding] | None = None,
    include_bindings: list[IncludeBinding] | None = None,
) -> tuple[_Occurrence, ...]:
    result: list[_Occurrence] = []
    count = 0
    lexical_scope: list[str] = []

    reader = profile.library_reader

    def visit(
        path: Path,
        reference: IncludeReference | None,
        stack: tuple[tuple[Path, str | None], ...],
    ) -> None:
        nonlocal count
        section = reference.section if reference is not None else None
        key = (path, section.casefold() if section else None)
        if key in stack:
            raise NetlistError(f"active include cycle at {path}")
        if len(stack) > DEFAULT_INCLUDE_DEPTH:
            raise NetlistError(f"include depth exceeds {DEFAULT_INCLUDE_DEPTH}")
        captured = get_file(path, len(stack))
        cards = parse_hierarchy_cards(captured.content, root=not stack, path=path)
        count += len(cards)
        if count > MAX_CARDS:
            raise NetlistError(f"hierarchy exceeds {MAX_CARDS} cards")
        existence = FileFacts.replay(dict(captured.existence), dict(captured.listings))
        _refuse_unreadable_references(cards, path, reader.family)
        sections = card_sections(
            cards, path, len(stack), exists=existence, reader=reader
        )
        read = library_read(reference, sections, reader, file=path)
        if read.unread is not None:
            raise NetlistError(f"{read.unread} ({path})")
        refs = {
            id(ref.card): ref
            for ref in scan_include_references(
                cards,
                path,
                family=reader.family,
                depth=len(stack),
                exists=existence,
                reader=reader,
            )
        }
        targets = dict(captured.targets)
        missing = dict(captured.missing)
        opened: str | None = None
        declared: set[str] = set()
        for card, owner in zip(cards, sections, strict=True):
            # Only a section's own cards are split here, so a directive the
            # walk does not need (``.tran 0 1m )``) cannot stop it.
            head = directive_head(card)
            if include_head(head, reader.family) == ".lib" and id(card) not in refs:
                tokens = card_tokens(card, path)
                if len(tokens) != 2 or opened is not None:
                    raise NetlistError(f"malformed library section at {path}:{card.line_start}")
                opened = unquote(tokens[1].text).casefold()
                if opened in declared:
                    raise NetlistError(f"duplicate library section {opened} in {path}")
                declared.add(opened)
                continue
            if head == ".endl":
                tokens = card_tokens(card, path)
                if (
                    opened is None
                    or len(tokens) > 2
                    or (len(tokens) == 2 and unquote(tokens[1].text).casefold() != opened)
                ):
                    raise NetlistError(f"malformed .endl at {path}:{card.line_start}")
                opened = None
                continue
            if not read.reads(owner):
                continue
            if is_orphan_continuation(card):
                raise NetlistError(f"orphan continuation at {path}:{card.line_start}")
            if card.kind == "end":
                break
            ref = refs.get(id(card))
            if ref is not None:
                if (unchecked := read_in_another_mode(ref, reader)) is not None:
                    raise NetlistError(
                        f"unsupported .incpslt at {path}:{card.line_start}: {unchecked}. Name "
                        "the file with .include, or read the deck in a mode that sets both."
                    )
                target = targets.get(ref.raw_path)
                if target is None:
                    why = missing.get(ref.raw_path) or library_read(ref, None, reader).unread
                    raise NetlistError(f"missing include {ref.raw_path!r} from {path}: {why}")
                source = Source(
                    str(path), card.line_start, owner, lexical_scope[-1] if lexical_scope else None
                )
                result.append(_Occurrence(card, source))
                if include_bindings is not None:
                    include_bindings.append(IncludeBinding(source, target, ref.section))
                if ref.section is not None and library_bindings is not None:
                    library_bindings.append(LibraryBinding(source, target, ref.section))
                visit(target, ref, (*stack, key))
            else:
                if card.kind == "ends" and lexical_scope:
                    lexical_scope.pop()
                result.append(
                    _Occurrence(
                        card,
                        Source(
                            str(path),
                            card.line_start,
                            owner,
                            lexical_scope[-1] if lexical_scope else None,
                        ),
                    )
                )
                if card.kind == "subckt":
                    lexical_scope.append(card.name or "")
        if opened is not None:
            raise NetlistError(f"unclosed library section {opened} in {path}")
        if section is not None and section.casefold() not in declared:
            raise NetlistError(f"missing library section {section!r} in {path}")

    visit(root, None, ())
    return tuple(result)


def load_hierarchy(
    path: str,
    allowed_roots: list[Path] | None,
    profile: SemanticProfile,
    *,
    simulator_roots: Sequence[Path] = (),
    relative_to: Path | None = None,
) -> Hierarchy:
    """Capture bounded bytes and path/classification facts, then resolve purely.

    ``allowed_roots`` are the directories every file read must lie in, None
    for anywhere; ``simulator_roots`` widen them for the files the deck
    reaches. A relative ``path`` is taken as ``resolve_safe_path`` takes it.
    """
    root = resolve_safe_path(path, allowed_roots, relative_to=relative_to)
    if root.suffix.casefold() not in NETLIST_SUFFIXES:
        raise NetlistError(
            f"hierarchy requires a {NETLIST_SUFFIX_TEXT} netlist; explicitly export .asc first"
        )
    files: dict[Path, CapturedFile] = {}
    total = 0

    def capture(source: Path, depth: int) -> CapturedFile:
        nonlocal total
        if source in files:
            return files[source]
        checked = resolve_safe_path(str(source), with_roots(allowed_roots, simulator_roots))
        with checked.open("rb") as stream:
            content = stream.read(MAX_BYTES - total + 1)
        total += len(content)
        if total > MAX_BYTES:
            raise NetlistError(f"hierarchy exceeds aggregate input limit of {MAX_BYTES} bytes")
        cards = parse_hierarchy_cards(content, root=depth == 0, path=source)
        if len(cards) > MAX_CARDS:
            raise NetlistError(f"hierarchy exceeds {MAX_CARDS} cards")
        exists = FileFacts()
        reader = profile.library_reader
        _refuse_unreadable_references(cards, source, reader.family)
        refs = scan_include_references(
            cards, source, family=reader.family, depth=depth, exists=exists, reader=reader
        )
        card_sections(cards, source, depth, exists=exists, reader=reader)
        targets: list[tuple[str, Path | None]] = []
        missing: list[tuple[str, str]] = []
        for ref in refs:
            located = locate_reference(
                source,
                ref.raw_path,
                reader,
                head=ref.head,
                deck=None if depth == 0 else root,
                exists=exists,
            )
            targets.append((ref.raw_path, located.card_file))
            if located.path is None:
                missing.append(
                    (ref.raw_path, library_read(ref, None, reader, located).unread or "")
                )
        captured = CapturedFile(
            source,
            content,
            tuple(exists.existence.items()),
            tuple(targets),
            tuple(missing),
            tuple(exists.listings.items()),
        )
        files[source] = captured
        return captured

    walk_active(root, capture, profile)
    return resolve_hierarchy(root, files, profile)


def _parameters(body: Sequence[_Occurrence], profile: SemanticProfile) -> dict[str, str]:
    params: dict[str, str] = {}
    for item in body:
        if item.card.kind == "param":
            values = _assignments(item.card, only=True, where=item.source.path)
            if params.keys() & values.keys() and not (
                profile.simulator == "ngspice" and profile.ngbehavior == "hsa"
            ):
                raise NetlistError(f"duplicate parameter declaration at {item.source}")
            params.update(values)
    return params


def _models(body: Sequence[_Occurrence], enclosing: str | None) -> dict[str, ModelDefinition]:
    models: dict[str, ModelDefinition] = {}
    for item in body:
        if item.card.kind != "model":
            continue
        _assignments(item.card, where=item.source.path)  # refuses a parameter given twice
        model = ModelCard.from_card(item.card)
        key = model.name.casefold()
        if key in models:
            raise NetlistError(f"duplicate active model {model.name}")
        models[key] = ModelDefinition(
            model.name, replace(item.source, definition=enclosing), item.card.body, model.level
        )
    return models


def _rewritten_for_m(
    occurrences: Sequence[_Occurrence],
    definitions: Mapping[str, _Definition],
    top: Sequence[_Occurrence],
    profile: SemanticProfile,
) -> frozenset[str]:
    """The subcircuits ngspice rewrites for ``m``, read as ngspice reads them.

    Only subcircuits an instance reaches from the top level count, and the
    deck is read once in order, so an ``X`` line given ``m`` by an earlier
    rewrite passes it on and one the reading passed before does not
    (``hierarchy_expr.card_copies``). LTspice rewrites nothing.
    """
    if profile.simulator != "ngspice":
        return frozenset()

    def callee(item: _Occurrence) -> str | None:
        if item.card.kind != "instance" or item.card.body.lstrip()[:1].upper() != "X":
            return None
        return (InstanceLine.from_card(item.card).model or "").casefold()

    reached: set[str] = set()
    pending = [name for item in top if (name := callee(item)) is not None]
    while pending:
        name = pending.pop()
        if name in reached or name not in definitions:
            continue
        reached.add(name)
        pending.extend(n for item in definitions[name].body if (n := callee(item)) is not None)
    owner = {id(item): name for name in reached for item in definitions[name].body}
    at_top = {id(item) for item in top}
    declares = {
        name: "m" in {key.casefold() for key in definitions[name].view.param_defaults}
        or "m" in _parameters(definitions[name].body, profile)
        for name in reached
    }
    rewritten: dict[str, int] = {}
    for index, item in enumerate(occurrences):
        name = callee(item)
        if name is None or name not in reached or name in rewritten or declares[name]:
            continue
        body = owner.get(id(item))
        if body is None and id(item) not in at_top:
            continue
        written = "m" in _assignments(item.card, where=item.source.path)
        appended = body is not None and rewritten.get(body, index) < index
        if written or appended:
            rewritten[name] = index
    return frozenset(rewritten)


def _card_multiplier(
    kind: str,
    own: NumericFact | None,
    passed: NumericFact | None,
    profile: SemanticProfile,
    multiply: bool,
    path: tuple[str, ...],
    scope: tuple[str, ...],
) -> NumericFact | None:
    """How many parallel copies the simulator builds from one card
    (``hierarchy_expr.card_copies``), or None for a card that takes no ``m``:
    an ``X`` line to LTspice, which ignores its ``m``, and a card ngspice
    appends none to. A card whose letter is not measured under a rewrite is
    unresolved, with that reason."""
    if profile.simulator != "ngspice":
        if kind == "X":
            return None
        passed = None
    elif kind in NGSPICE_M_EXEMPT:
        return None
    elif passed is not None and kind not in NGSPICE_M_TAKERS:
        return NumericFact(
            None, reason=f"whether ngspice appends m to {kind} cards is not measured"
        )
    return card_copies(
        own, passed, multiply=multiply, where=path_text(path), passed_from=path_text(scope)
    )


def _shape(card: SpiceCard, where: str | None = None) -> tuple[InstanceLine, bool]:
    _assignments(card, where=where)  # first, so a card it cannot split is refused by its line
    view = InstanceLine.from_card(card)
    tokens = card_tokens(card)[1:]
    if view.source is not None:
        # A V or I source: the source rule reads every word after its nodes as
        # its value or one of its own parameters, a PWL's ``TIME_SCALE_FACTOR=``
        # before its points among them (deck/source_parameters).
        return view, all(t.kind == TokenKind.BARE for t in tokens[:2])
    first = next((i for i, t in enumerate(tokens) if t.kind == TokenKind.KEY_VALUE), len(tokens))
    if any(t.kind != TokenKind.KEY_VALUE for t in tokens[first:]):
        raise NetlistError(
            f"unsupported tokens after instance parameters at line {card.line_start}"
        )
    pos = tokens[:first]
    kind = view.ref[0].upper()
    if kind == "X":
        # The view has already read the nodes and the subckt name before any
        # ``params:``; only plain names are supported here.
        if view.model is None or any(t.kind != TokenKind.BARE for t in pos):
            raise NetlistError(f"unsupported subcircuit call at line {card.line_start}")
        return view, True
    if kind == "M":
        return view, len(pos) == 5 and all(t.kind == TokenKind.BARE for t in pos)
    if kind in "RCL":
        keyed = any(t.key and t.key.casefold() == kind.casefold() for t in tokens[first:])
        return view, (
            len(pos) == (2 if keyed else 3) and all(t.kind == TokenKind.BARE for t in pos[:2])
        )
    if kind in "VI":
        return view, len(pos) >= 3 and all(t.kind == TokenKind.BARE for t in pos[:2])
    return view, False


def _address(
    path: tuple[str, ...], kind: str, profile: SemanticProfile
) -> tuple[str | None, str | None, str | None]:
    if kind not in "RM" or not all(len(p) > 1 and _SAFE_NAME.fullmatch(p) for p in path):
        return None, None, "backend address unavailable for this element or spelling"
    device = device_address(path, profile.names)
    if profile.simulator == "ngspice":
        parameter = "gm" if kind == "M" else "i"
        return device, f".save @{device}[{parameter}]", None
    if kind == "M":
        # No directive: the server asks LTspice 24 and later for the device
        # table on every .op run, and XVII prints it unasked and ends the run
        # on .options logopinfo (recorded: log/subckt_names*).
        return device, None, None
    return device, f".save I({spelled_name(path[:-1], path[-1], profile.names)})", None


def _definitions_read(
    occurrences: Sequence[_Occurrence], profile: SemanticProfile, root: Path
) -> tuple[_Occurrence, ...]:
    """The occurrences ``profile``'s reader reads: of a top-level subcircuit
    name defined more than once, in the deck or in the files it includes,
    only the definition the reader keeps in force
    (``spice_lex.settle_definitions``, told the walk's reading order);
    refused, with the reason and the fix, when it keeps none. A definition
    inside a subcircuit is refused by discovery whatever its name."""
    cards = [o.card for o in occurrences]
    openers = [
        i
        for i, item in enumerate(occurrences)
        if item.card.kind == "subckt" and item.card.name and item.source.definition is None
    ]
    found = [
        Definition(
            (),
            cards[i].name or "",
            occurrences[i].source.path,
            occurrences[i].source.path == str(root),
        )
        for i in openers
    ]
    aside: set[int] = set()
    for answer in settle_definitions(found, profile.subckt_rule):
        if answer.kept is None:
            raise NetlistError(f"duplicate active subcircuit {answer.name}: {answer.reason}")
        for member in answer.members:
            if member != answer.kept:
                i = openers[member]
                end = find_matching_ends(cards, i)
                aside.update(range(i, len(cards) if end is None else end + 1))
    return tuple(item for i, item in enumerate(occurrences) if i not in aside)


def resolve_hierarchy(
    root: Path, files: Mapping[Path, CapturedFile], profile: SemanticProfile
) -> Hierarchy:
    """Resolve immutable captured inputs without live path, content or stat reads."""
    active: dict[Path, CapturedFile] = {}
    active_bytes = 0

    def active_file(path: Path, _depth: int) -> CapturedFile:
        nonlocal active_bytes
        captured = files[path]
        if path not in active:
            active_bytes += len(captured.content)
            if active_bytes > MAX_BYTES:
                raise NetlistError(f"hierarchy exceeds aggregate input limit of {MAX_BYTES} bytes")
            active[path] = captured
        return captured

    library_bindings: list[LibraryBinding] = []
    include_bindings: list[IncludeBinding] = []
    occurrences = _definitions_read(
        walk_active(root, active_file, profile, library_bindings, include_bindings),
        profile,
        root,
    )
    definitions: dict[str, _Definition] = {}
    models: dict[str | None, dict[str, ModelDefinition]] = {None: {}}
    top: list[_Occurrence] = []
    cards = [o.card for o in occurrences]
    i = 0
    while i < len(occurrences):
        item = occurrences[i]
        card = item.card
        if card.kind == "subckt":
            _assignments(card, where=item.source.path)
            view = SubcktCard.from_card(card)
            parameters_started = False
            for token in card_tokens(card)[2:]:
                if token.kind == TokenKind.KEY_VALUE or token.text.casefold() == "params:":
                    parameters_started = True
                elif parameters_started or token.kind != TokenKind.BARE:
                    raise NetlistError(f"unsupported subcircuit header at {item.source}")
            end = find_matching_ends(cards, i)
            if end is None:
                raise NetlistError(f"unclosed subcircuit {view.name}")
            closer = cards[end]
            if len(card_tokens(closer, occurrences[end].source.path)) > 2:
                raise NetlistError(f"malformed .ends for {view.name}")
            if closer.name and closer.name.casefold() != view.name.casefold():
                raise NetlistError(f"mismatched .ends for {view.name}")
            if view.name.casefold() in definitions:
                raise NetlistError(f"duplicate active subcircuit {view.name}")
            if len({fold_name(p) for p in view.ports}) != len(view.ports):
                raise NetlistError(f"duplicate ports in {view.name}")
            body = occurrences[i + 1 : end]
            if any(o.card.kind in {"subckt", "ends"} for o in body):
                raise NetlistError(
                    "local/nested definitions are unsupported by hierarchy discovery"
                )
            definitions[view.name.casefold()] = _Definition(
                view, item.source, body, occurrences[end].source
            )
            models[view.name.casefold()] = _models(body, view.name)
            i = end + 1
            continue
        if card.kind == "ends":
            raise NetlistError(f"unmatched .ends at {item.source}")
        if card.kind == "model":
            entry = _models((item,), None)
            if models[None].keys() & entry.keys():
                raise NetlistError(f"duplicate active model {card.name}")
            models[None].update(entry)
        top.append(item)
        i += 1

    # The names .global cards list, by folded name, as first written. Which
    # net a name stands for is decided in deck_nodes (``node`` below).
    globals_: dict[str, str] = {}
    scale_expression = "1"
    dynamic_reason = None
    for item in occurrences:
        head = directive_head(item.card)
        if item.card.kind == "control":
            raise NetlistError(
                "opaque control programs may alter hierarchy; discovery is unsupported"
            )
        if head in {".if", ".elseif", ".else", ".endif"}:
            raise NetlistError("conditional hierarchy is unsupported")
        if head in {".alter", ".altermod", ".del", ".delete"}:
            raise NetlistError("runtime circuit alterations are unsupported")
        if head == ".step":
            dynamic_reason = "context-dependent .step: no single effective numeric value"
        if head == ".global":
            try:
                listed = global_names(item.card)
            except SpiceLexError as exc:
                raise unreadable_card(item.card, exc, item.source.path) from exc
            for text in listed:
                globals_.setdefault(fold_name(text), text)
        if is_options_card(item.card):
            values = _assignments(item.card, where=item.source.path)
            if "scale" in values:
                if profile.simulator == "ltspice":
                    raise NetlistError("explicit scale is unsupported by LTspice")
                if item not in top:
                    raise NetlistError("local .option scale is unsupported")
                scale_expression = values["scale"]
    global_env = Environment(
        _parameters(top, profile),
        simulator=profile.simulator,
        ngbehavior=profile.ngbehavior,
        ltspice_build=profile.ltspice_build,
        dynamic_reason=dynamic_reason,
    )
    scale = global_env.fact(scale_expression)
    rewritten = _rewritten_for_m(occurrences, definitions, top, profile)
    multiply_m = multiplies_m(profile.ngbehavior)
    rows: list[ResolvedInstance] = []
    node_cache: dict[tuple[tuple[str, ...], str], Node] = {}

    def node(name: str, scope: tuple[str, ...], ports: Mapping[str, Node]) -> Node:
        folded = fold_name(name)
        kind = node_kind(
            name,
            ports=ports,
            global_names=globals_,
            simulator=profile.simulator,
            ngbehavior=profile.ngbehavior,
        )
        if kind == "unestablished":
            raise NetlistError(_unestablished_node(name, profile.ngbehavior))
        if kind == "port":
            return ports[folded]
        if kind == "ground":
            scope, name = (), GROUND
        elif kind == "global":
            scope, name = (), globals_[folded]
        key = (tuple(fold_name(segment) for segment in scope), fold_name(name))
        if key in node_cache:
            return node_cache[key]
        trace = None
        reason = None
        if all(_SAFE_NAME.fullmatch(p) for p in scope) and _SAFE_NODE.fullmatch(name):
            trace = f"V({spelled_name(scope, name, profile.names)})"
        else:
            reason = "backend node spelling unavailable"
        resolved = Node(scope, name, trace, reason)
        node_cache[key] = resolved
        return resolved

    def expand(
        body: Sequence[_Occurrence],
        scope: tuple[str, ...],
        env: Environment,
        ports: Mapping[str, Node],
        stack: tuple[str, ...],
        enclosing: str | None,
        passed: NumericFact | None,
    ) -> None:
        """Expand ``body``; ``passed`` is the ``m`` ngspice appends to its cards
        (``card_copies``), None where it appends none."""
        if len(scope) > MAX_INSTANCE_DEPTH:
            raise NetlistError(f"runtime hierarchy depth exceeds {MAX_INSTANCE_DEPTH}")
        refs: set[str] = set()
        for item in body:
            if item.card.kind != "instance":
                continue
            view, supported = _shape(item.card, item.source.path)
            folded = fold_name(view.ref)
            if folded in refs:
                raise NetlistError(f"duplicate active reference {view.ref} in {scope}")
            refs.add(folded)
            path = (*scope, view.ref)
            kind = view.ref[0].upper()
            nodes = tuple(node(n, scope, ports) for n in view.nodes) if supported else ()
            params = _assignments(item.card, where=item.source.path)
            if view.source is not None:
                # A keyed word of a source's value (a PWL's TIME_SCALE_FACTOR=)
                # is no parameter of it.
                own = {key.casefold() for key in view.params}
                params = {key: value for key, value in params.items() if key in own}
            param_facts = tuple(
                (
                    k,
                    NumericFact(v, reason="sibling override dependency is unsupported")
                    if kind == "X"
                    and profile.simulator == "ngspice"
                    and references_sibling(v, params.keys() - {k})
                    else env.fact(v),
                )
                for k, v in params.items()
            )
            multiplier = _card_multiplier(
                kind, dict(param_facts).get("m"), passed, profile, multiply_m, path, scope
            )
            child = None
            child_passed = None
            child_env = env
            mapped: tuple[tuple[str, Node], ...] = ()
            model_source = None
            model_reason = None
            model_family: tuple[ModelDefinition, ...] = ()
            if kind == "X":
                child = definitions.get((view.model or "").casefold())
                if child is None:
                    raise NetlistError(f"unresolved child definition {view.model} at {path}")
                if child.view.name.casefold() in stack:
                    raise NetlistError(f"recursive subcircuit instantiation at {path}")
                if len(nodes) != len(child.view.ports):
                    raise NetlistError(f"port arity mismatch at {path}")
                model_source = child.source
                defaults = {k.casefold(): v for k, v in child.view.param_defaults.items()}
                local = _parameters(child.body, profile)
                expressions = (
                    {**defaults, **local}
                    if profile.simulator == "ngspice"
                    else {**local, **defaults}
                )
                overrides = dict(param_facts)
                rewrites = child.view.name.casefold() in rewritten
                if passed is not None and multiplier is not None:
                    # ngspice appended this body's m to the X line too, and
                    # passes it to the callee as a parameter.
                    overrides["m"] = multiplier
                    if not rewrites and not defaults and not local:
                        raise MultiplierRewriteStop(
                            f"ngspice stops on this deck: {path_text(path)} calls "
                            f"{child.view.name}, which takes no parameters, with the m ngspice "
                            f"appends to every card of {enclosing} ('Mismatch: 0 formal but 1 "
                            f"actual params'). To pass that m on to {child.view.name}'s cards, "
                            f"write m=1 on {view.ref}; to keep their own m, declare m on "
                            f"{child.view.name} (params: m=1)"
                        )
                if rewrites:
                    expressions["m"] = "1"
                child_env = Environment(
                    expressions,
                    simulator=profile.simulator,
                    ngbehavior=profile.ngbehavior,
                    ltspice_build=profile.ltspice_build,
                    parent=env,
                    overrides=overrides,
                    dynamic_reason=dynamic_reason,
                )
                child_passed = child_env.fact("m") if rewrites else None
                mapped = tuple(zip(child.view.ports, nodes, strict=True))
            elif kind == "M" and supported:
                name = (view.model or "").casefold()
                for owner in (*reversed(stack), None):
                    candidates = models.get(owner, {})
                    model_family = tuple(
                        m
                        for key, m in candidates.items()
                        if key == name or key.startswith(name + ".")
                    )
                    if model_family:
                        break
                if any(m.name.casefold() != name for m in model_family):
                    model_reason = "binned model selection is unresolved"
                elif model_family:
                    model_source = model_family[0].source
                else:
                    model_reason = "model definition is unavailable in active inputs"
            elif view.model is not None or not supported:
                model_reason = "model binding unsupported for this element form"
            geometry = (
                tuple(
                    (key, scaled_geometry(env.fact(params.get(key)), scale)) for key in ("w", "l")
                )
                if kind == "M" and supported
                else ()
            )
            unit = {"R": "ohm", "C": "F", "L": "H", "V": "V", "I": "A"}.get(kind)
            value = (
                env.fact(view.value, unit, element_value=True)
                if supported
                else NumericFact(
                    view.value, reason="value semantics unsupported for this element form"
                )
            )
            device, save, reason = _address(path, kind, profile)
            if not supported:
                device, save, reason = None, None, "unsupported element form"
            source = Source(item.source.path, item.source.line, item.source.section, enclosing)
            rows.append(
                ResolvedInstance(
                    path,
                    view.ref,
                    kind,
                    source,
                    item.card.body,
                    nodes,
                    None if supported else "connectivity unsupported for this element form",
                    view.model if supported else None,
                    model_source,
                    model_reason,
                    value,
                    param_facts,
                    child_env.facts(),
                    geometry,
                    mapped,
                    device,
                    save,
                    reason,
                    model_family,
                    multiplier,
                )
            )
            if len(rows) > MAX_INSTANCES:
                raise NetlistError(f"runtime hierarchy exceeds {MAX_INSTANCES} instances")
            if child is not None:
                expand(
                    child.body,
                    path,
                    child_env,
                    {fold_name(k): v for k, v in mapped},
                    (*stack, child.view.name.casefold()),
                    child.view.name,
                    child_passed,
                )

    expand(top, (), global_env, {}, (), None, None)
    if profile.simulator == "ltspice":
        # Existing operating-point selectors match ancestral suffixes. A suffix
        # that also names another runtime device cannot promise exact selection.
        paths = {tuple(fold_name(p) for p in row.instance) for row in rows}
        ambiguous = {path[i:] for path in paths for i in range(1, len(path)) if path[i:] in paths}
        rows = [
            replace(
                row,
                device=None,
                save=None,
                address_reason="operating_point selector also matches another instance",
            )
            if tuple(fold_name(p) for p in row.instance) in ambiguous
            else row
            for row in rows
        ]
    rows.sort(key=lambda row: tuple(fold_name(p) for p in row.instance))
    return Hierarchy(
        profile,
        tuple(rows),
        tuple(active[p] for p in sorted(active, key=str)),
        tuple(definitions.values()),
        occurrences,
        tuple(library_bindings),
        scale,
        tuple(include_bindings),
        rewritten,
        root,
        _readings(occurrences, active),
    )


def _readings(
    occurrences: Sequence[_Occurrence], files: Mapping[Path, CapturedFile]
) -> tuple[OtherReading, ...]:
    """The values of the active cards a recorded build reads otherwise, each
    file's cards read in the codec the server decoded that file as."""
    codecs = {
        str(path): decode_spice_bytes_with_encoding(captured.content)[1]
        for path, captured in files.items()
    }
    by_file: dict[str, list[SpiceCard]] = {}
    for item in occurrences:
        by_file.setdefault(item.source.path, []).append(item.card)
    return tuple(
        reading
        for path, cards in by_file.items()
        for reading in readings_of_cards(cards, codecs[path], file=path)
    )
