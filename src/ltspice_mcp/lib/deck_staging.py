"""Snapshot SPICE decks and their local dependency graph for experiments."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Final, Literal

from ltspice_mcp.errors import PathSecurityError
from ltspice_mcp.lib import atomic_write_bytes, wsl
from ltspice_mcp.lib.encoding import (
    decode_circuit_bytes,
    decode_spice_bytes_with_encoding,
    encode_spice_text,
    rewrite_codec,
)
from ltspice_mcp.lib.experiment_types import ManifestEntry
from ltspice_mcp.lib.ngspice_compat import (
    compat_flags,
    drops_lib_sections,
    reads_lib_as_includes,
    rejects_lib,
)
from ltspice_mcp.lib.pathutil import resolve_safe_path
from ltspice_mcp.lib.redirect import same_location
from ltspice_mcp.lib.spice_lex import (
    INCLUDE_HEADS,
    KEPT_INCLUDE_HEADS,
    SpiceCard,
    SpiceLexError,
    Token,
    TokenKind,
    directive_head,
    emit,
    include_head,
    lex_for_edit,
    tokenize_body,
    unreadable_cards,
)
from ltspice_mcp.lib.spice_lex_ops import (
    MICRO_SIGN_READERS,
    ValueSuffixSite,
    fold_micro_suffix_cards,
)
from ltspice_mcp.lib.spice_lex_views import WAVEFILE
from ltspice_mcp.lib.stored_values import (
    CP1252_BUILD,
    SHEET_UNREAD,
    OtherReading,
    SessionBuilds,
    readings_of_cards,
    readings_of_sheet,
    summaries,
)

if TYPE_CHECKING:
    from ltspice_mcp.lib.simulator import LtspiceLibrary, SearchPath

# Sized for real foundry PDKs, which fan out further than a hand-written deck:
# sky130 reaches a device model five levels down (deck -> sky130.lib.spice ->
# corners/<corner>.spice -> <device>__<corner>.corner.spice -> <device>.pm3.spice),
# and gf180 nests comparably. Cycles are caught separately by the in-progress
# set, so this bound is a resource guard, not the loop guard.
DEFAULT_INCLUDE_DEPTH = 8

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# The two ways out of a root-escape refusal, named in the refusal itself: a
# caller who cannot see the sandbox boundary cannot guess either one, and the
# option is not called what the message used to imply.
_ROOT_ESCAPE_REMEDY = (
    "Either add its directory to [security] allowed_paths "
    "(LTSPICE_MCP_ALLOWED_PATHS) so it is snapshotted with the deck, or pass "
    "allow_live_includes=true to read it in place — a live include is read at "
    "run time, and neither its content nor the names on its cards are checked or "
    "covered by the deck's provenance hash."
)


class DeckStagingError(ValueError):
    """A deck snapshot could not satisfy staged-only provenance."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        reference: str | None = None,
        file: Path | None = None,
        line: int | None = None,
    ):
        self.code = code
        self.reference = reference
        # The file and line of the card that names the reference, where the
        # refusal is about one card.
        self.file = file
        self.line = line
        super().__init__(message)


@dataclass(frozen=True)
class ExperimentPaths:
    """Platform-routed staging and output locations."""

    staging_root: Path
    output_folder: Path
    # True when these paths live on the Windows filesystem for a Windows
    # simulator driven across the WSL boundary — that simulator needs any
    # absolute path written into a deck spelled the Windows way.
    windows_native: bool = False


@dataclass(frozen=True)
class StagedFile:
    """One staged file in a deck's include closure."""

    source: Path
    staged_path: Path
    text: str
    sha256: str = ""
    # The codec a copy written from ``text`` is encoded in
    # (``encoding.rewrite_codec``), so it keeps every byte it did not change.
    codec: str = "utf-8"


@dataclass(frozen=True)
class PathRewrite:
    """A path staging replaced on a card of a staged copy: the line the card
    starts on, in the source and in the copy alike, and the path as each
    spells it, quotes included. ``copied`` says the copy names a staged copy;
    otherwise it names the place the simulator reads a live file from."""

    line: int
    written: str
    staged: str
    copied: bool


@dataclass
class StagedDeck:
    """One staged primary deck plus its dependency manifest."""

    source_path: Path
    staged_deck: Path
    text: str
    sha256: str
    manifest: list[ManifestEntry]
    # Digest of the file the author edits: the ``origin`` when the primary deck
    # was generated from one (a schematic exported to a netlist), else the
    # primary deck itself. This is the digest that describes the path a caller
    # named, which is a different file whenever an export sits in between.
    origin_sha256: str = ""
    observations: list[dict[str, Any]] = field(default_factory=list)
    # Every staged file EXCEPT the primary deck, in discovery order. The
    # manifest records where each dependency came from; this records what the
    # staged copy says, which is what a variation has to read to find a
    # component that the root deck only reaches through an include.
    includes: list[StagedFile] = field(default_factory=list)
    # Original bytes from the same reads that established the manifest hashes.
    # Profile validation must not re-read possibly edited authoring files or
    # mistake rewritten include paths for changes to the original model.
    source_contents: dict[Path, bytes] = field(default_factory=dict)
    # The primary deck's codec, as ``StagedFile.codec``.
    codec: str = "utf-8"
    # Where the primary deck's own names are read from: the deck, or for an
    # export the place of the schematic it was exported from.
    stands_at: Path | None = None
    # The paths staging replaced in each staged copy that has any.
    rewrites: dict[Path, list[PathRewrite]] = field(default_factory=dict)

    @property
    def authored_files(self) -> dict[Path, Path]:
        """Each staged file, the deck first, mapped to the file the user wrote,
        whose folder a name left as written on it is read from."""
        return {
            self.staged_deck: self.stands_at or self.source_path,
            **{included.staged_path: included.source for included in self.includes},
        }


@dataclass(frozen=True)
class IncludeReference:
    """One quote-aware include or library reference in a parsed deck.

    ``token`` spans the path as written: for LTspice, which reads the rest of
    a ``.lib`` line as one path, every word after ``.lib``. ``head`` is the
    head the simulator reads the card as (``spice_lex.include_head``). ``first_word`` is, for such
    an LTspice path of more than one word, its first word when that alone
    names a file: what a reader that splits off a section would have read,
    and ``first_word_file`` the file it names. ``source`` is the file that
    holds the card, and ``nested`` says that it is not the deck itself.
    """

    card: SpiceCard
    token: Token
    raw_path: str
    section: str | None
    source: Path
    nested: bool
    head: str = ".include"
    first_word: str | None = None
    first_word_file: Path | None = None


def _micro_fold_observation(
    path: Path, folded: Sequence[ValueSuffixSite], reader: str
) -> dict[str, Any]:
    """The fact that a staged copy spells a source's micro-sign suffixes ``u``.

    Reported only for a simulator that decodes decks as cp1252 (``reader``),
    the one reader for which the staged copy and its source mean different
    things.
    """
    return {
        "code": "micro_sign_folded",
        "kind": "provenance",
        "detail": (
            f"The staged copy of {path.name} spells {len(folded)} micro-sign "
            f"suffix(es) as 'u'. {MICRO_SIGN_READERS} This job's simulator decodes "
            "decks as cp1252, so there the source and its staged copy can differ."
        ),
        "evidence": {
            "file": str(path),
            "tokens": [site.token for site in folded],
            "lines": [site.line for site in folded],
            "reader": reader,
        },
    }


def _read_otherwise_observations(
    readings: Sequence[OtherReading], builds: SessionBuilds | None
) -> list[dict[str, Any]]:
    """The values of the run's source files that an LTspice build the session
    runs reads as another number than the run uses (``stored_values``): one
    observation per build and kind of reading, over every staged file. The run reads each value
    as the server does, whatever the simulator, but the file opened in that
    build is another circuit, and a number drawn or checked from it here (a
    Monte Carlo nominal, a device's size) is not the one that build reads."""
    return [
        {
            "code": summary["code"],
            "kind": "provenance",
            "detail": summary["detail"],
            "evidence": {
                key: value for key, value in summary.items() if key not in ("code", "detail")
            },
        }
        for summary in summaries(readings, builds or {})
    ]


def _sheet_unread_observation(sheet: Path) -> dict[str, Any]:
    """That a sheet run as the server's export could not be read, so how a
    build reads its own values was not checked."""
    return {
        "code": "value_read_otherwise",  # stored_values.CODE
        "kind": "provenance",
        "detail": f"{sheet.name}: {SHEET_UNREAD}.",
        "evidence": {"file": str(sheet), "not_checked": SHEET_UNREAD},
    }


def _passed_as_written(raw_path: str, located: Located) -> str:
    """What a ``live_include`` observation says of a name LTspice may search
    its own folders for, passed to it as written."""
    # What was not searched, said by every answer that names or withholds a file.
    unsearched = "".join(f" Not searched: {sentence}." for sentence in located.not_searched)
    if located.build_reads is not None:
        return (
            f"{raw_path!r} is passed to LTspice as written; {located.searched_by} reads "
            f"{located.build_reads}, the file in its library, ahead of the file of yours of "
            f"that name. The content it reads is not covered by the staged snapshot hash."
            f"{unsearched}"
        )
    if located.refused is not None:
        return (
            f"Which file {raw_path!r} names is not known, so the card is passed to LTspice "
            f"as written; which file it reads, and its content, are not known.{unsearched}"
        )
    if located.searched_by is not None:
        return (
            f"The server found no file {raw_path!r} where {located.searched_by} looks for "
            "it, so the card is passed to LTspice as written, which may stop on it; which "
            "file it reads, and its content, are not known."
        )
    return (
        f"The server did not find {raw_path!r}, so the card is passed to LTspice as "
        "written. Where LTspice looks for the file is not recorded, so the server did not "
        "check that it exists; which file it reads, and its content, are not known."
    )


def _ngspice_start_folder() -> Path | None:
    """The folder ngspice is started in for a run that reads a file in place;
    None when it no longer exists.

    That run's launch names no folder (``runner_base`` passes ``cwd=None``), so
    ngspice inherits this process's, which the server never changes. The runs
    that do name one (native statistics, recoverable execution) refuse a file
    read in place.
    """
    try:
        return Path.cwd()
    except OSError:
        return None


def _names_not_checked(resolved: Path, *, escaped: bool, start: Path | None) -> str:
    """What a ``live_include`` observation says, for ngspice, of the names on
    the cards of ``resolved``, a file read in place.

    ngspice-42 and ngspice-47 both look for a relative name in the folder they
    were started in before any other; they differ on where they look next
    (measured), so that is not said. ``escaped`` says the file is outside the
    allowed folders, which is when adding its folder has it copied."""
    where = f"{start}, the folder it is started in" if start else "the folder it is started in"
    ways = "write full paths on its cards"
    if escaped:
        ways = (
            f"add {resolved.parent} to [security] allowed_paths, so that the file is copied "
            f"with the deck and its names are checked, or {ways}"
        )
    return (
        " The server did not read this file, so the files its cards name are not checked, "
        "not copied and not in the record. ngspice looks for a relative name on one of its "
        f"cards first in {where}, and reads a file of that name there in place of the one "
        f"beside this file. To settle which files are read, {ways}."
    )


def _library_file_read(
    read: list[dict[str, Any]], not_searched: list[str], library: LtspiceLibrary | None
) -> dict[str, Any]:
    """The cards whose bare name was found in LTspice's library or its
    Library Search Path folders rather than beside the file holding them,
    which were staged from there."""
    build = (library.build if library is not None else None) or "LTspice"
    return {
        "code": "library_file_read",
        "kind": "provenance",
        "detail": (
            f"{len(read)} card(s) name a file by a bare name that is not beside the file "
            f"holding the card; {build} reads them from its library or its Library Search "
            "Path folders, and they were staged."
        ),
        "evidence": {
            "build": build,
            "read": read,
            **({"not_searched": not_searched} if not_searched else {}),
        },
    }


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_experiment_paths(
    working_dir: Path,
    job_id: str,
    circuit_id: str,
    simulator: type,
) -> ExperimentPaths:
    """Ask the store where this simulator's staged decks and output may go.

    The routing rule itself (WSL + LTspice needs a Windows-native tree, because
    the SQLite ``.db`` behind ``.MEAS`` cannot be written over the UNC share)
    lives in ``Store.artifact_base`` so every writer applies one decision. This
    wrapper exists to translate its refusal into the staging error code callers
    already handle.
    """
    from ltspice_mcp.lib.store import Store, WindowsNativeStorageUnavailable

    store = Store(working_dir)
    try:
        base = store.artifact_base(simulator)
    except WindowsNativeStorageUnavailable as exc:
        raise DeckStagingError("windows_native_storage_unavailable", str(exc)) from exc
    return ExperimentPaths(
        # Staged decks live inside the job's own run directory: they are part of
        # what that run produced, they must sit on the same filesystem as the
        # output for the WSL case, and grouping them there is what makes a job's
        # files enumerable as a set. The Store names it, so this is not a second
        # copy of the layout that can drift from the one that reads it back.
        staging_root=store.staged_deck_root(job_id, circuit_id, simulator),
        output_folder=base.runs,
        windows_native=base.windows_native,
    )


def stage_deck(
    source_path: Path,
    staging_root: Path,
    allowed_roots: list[Path] | None,
    *,
    origin: Path,
    dialect: str | None,
    allow_live_includes: bool = False,
    max_depth: int = DEFAULT_INCLUDE_DEPTH,
    windows_paths: bool = False,
    simulator_roots: Sequence[Path] = (),
    compact_digests: Collection[str] = (),
    cp1252_reader: str | None = None,
    stated_builds: SessionBuilds | None = None,
    library: LtspiceLibrary | None = None,
    search_path: SearchPath | None = None,
    ngbehavior: str | None = None,
) -> StagedDeck:
    """Copy a primary deck, its include/lib closure and the data files it
    reads into ``staging_root``.

    ``compact_digests`` identifies audited model contents whose only external
    references use the include/lib grammar below. Those dependencies receive
    short filenames; all other sources retain their original relative layout.

    ``allowed_roots`` is the sandbox, or None when there is none. With a
    sandbox, the deck and every file it reaches must lie in one of its roots
    (or, for a reached file, in ``simulator_roots``). With none, the deck's own
    folder is the first root, and a reached file outside every root so far
    adds its own folder as another, so every file that exists is staged.

    The copies retain their topology within their root, and each include and
    library card of a copy names the copy of its file (``_write_card_path``),
    so the simulator consumes the snapshot. The authoring files are never
    modified.

    ``origin`` is the file the primary deck was generated FROM — an ``.asc``
    schematic exported to the ``.net`` handed here, or the deck itself when it
    was hand-written. It is snapshotted and digested like any other source even
    though no simulator reads it, because it is the file the author edits:
    without it the manifest records only the export, and a caller who changes
    the schematic changes nothing this deck's provenance can see. Required
    rather than defaulted, so a new caller has to answer the question instead
    of inheriting an answer that silently records the wrong file.

    A primary deck generated from ``origin`` is staged as if it stood where the
    netlister wrote it, beside ``origin``, wherever it is kept (the server keeps
    exports in its store, ``Store.exports_dir``): it is admitted because
    ``origin`` is, so the store need not sit inside the allowed roots, and its
    relative references resolve against ``origin``'s directory, which is the
    directory the schematic's own ``.include`` lines name files in.

    ``dialect`` is the simulator that reads the deck (``simulator_dialect``),
    which decides the data files it names (``scan_data_references``). Each is
    resolved against the deck's folder, where both simulators look for one
    (``relative_data_path_established``), and refused when it does not exist
    or lies outside ``allowed_roots``. A data file named by a relative path is
    copied, as bytes, and the card is rewritten to name the copy by its
    absolute path, wherever the card is: the run starts from a copy of the
    deck somewhere else. One named by an absolute path is read where it is, a
    live manifest entry, and spelled the Windows way when ``windows_paths``
    is set and it was not.

    ``windows_paths`` renders every full path written on a card in Windows
    form, for a Windows simulator reached across the WSL boundary: it cannot
    open the ``/mnt/c/...`` spelling of the very file it is being handed.

    ``simulator_roots`` are the detected simulator's own library directories
    (``simulator.simulator_library_roots``). They are appended AFTER the
    caller's roots, so a reference inside one is staged and hashed like any
    other dependency while every existing root keeps its index — but the deck
    itself must still live in an allowed root, so this cannot be used to reach
    a deck the sandbox denies.

    Every staged copy spells a micro-sign scale suffix ``u``, and a copy that
    had to be rewritten is written in its source's encoding, so the characters
    it did not rewrite keep their bytes; outside LTspice, a copy that names a
    path that is not ASCII is written in UTF-8 instead, the only encoding
    ngspice opens such a path in. ``cp1252_reader`` names the target
    simulator when it decodes decks as cp1252 (``services.cp1252_ltspice``):
    only then, and only for a file whose signs that build reads otherwise
    (``stored_values``: UTF-8, not cp1252 or UTF-16), does the fold change what
    a value means to the simulator, and only then is it reported, as a
    ``micro_sign_folded`` observation. ``stated_builds`` are the LTspice
    builds the session runs (``services.session_ltspice_builds``): a value of
    a source that one of them reads as another number is reported as a
    ``value_read_otherwise`` observation.

    Which file a reference names is ``locate_reference``'s answer, for an
    LTspice deck with ``library`` and ``search_path`` (the run's build's,
    ``simulator.ltspice_library_of`` and ``ltspice_search_path_of``), for an
    ngspice deck read in the mode ``ngbehavior`` (``simulator.run_ngbehavior``),
    which is said for the reader's own sake: no mode changes which file a name is.
    A file it finds elsewhere than beside the card is staged as a file named by
    its full path is, and reported in one ``library_file_read`` observation. A
    name it does not find is refused (``include_unstaged``), or, with
    ``allow_live_includes``, left as written when LTspice may search its own
    folders for it.
    """
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    source = source_path.resolve(strict=True)
    authored = origin.resolve(strict=True)
    exported = source != authored
    # Where the primary deck stands for the sandbox, for its place in the
    # staging tree, and for its relative references.
    stands_at = authored.parent / source.name if exported else source
    confined = allowed_roots is not None
    allowed = _resolved_roots(allowed_roots) if confined else [stands_at.parent]
    roots = allowed + _resolved_roots(simulator_roots)
    # Authored files are checked against ``allowed`` alone — a prefix of
    # ``roots``, so the index means the same thing in both — which is what
    # keeps the simulator's library a place references may POINT, never a
    # place a deck may be RUN FROM.
    root_index = _containing_root(stands_at, allowed)
    if root_index is None:
        outside = authored if exported else source
        raise DeckStagingError(
            "include_unstaged",
            f"Primary deck {outside} is outside the configured allowed roots",
            reference=str(outside),
        )

    staging_root.mkdir(parents=True, exist_ok=True)
    manifest: list[ManifestEntry] = []
    manifest_keys: set[tuple[Path, str | None]] = set()
    source_destinations: dict[Path, Path] = {}
    destination_owners: dict[str, Path] = {}
    compact_digests = frozenset(compact_digests)
    source_bytes: dict[Path, bytes] = {}
    source_digests: dict[Path, str] = {}
    staged_texts: dict[Path, str] = {}
    staged_digests: dict[Path, str] = {}
    staged_codecs: dict[Path, str] = {}
    rewrites: dict[Path, list[PathRewrite]] = {}
    processed_depths: dict[Path, int] = {}
    processing: set[Path] = set()
    observations: list[dict[str, Any]] = []
    # The values of the staged files another build reads otherwise.
    stated: list[OtherReading] = []
    # The data files read in place, each reported once.
    live_data: set[Path] = set()
    if dialect == "ltspice":
        reader = LibraryReader("ltspice", library=library, search_path=search_path)
    elif dialect == "ngspice":
        from ltspice_mcp.lib.simulator import run_ngbehavior

        reader = LibraryReader("ngspice", run_ngbehavior(mode=ngbehavior))
    else:
        reader = UNDECIDED_READER
    # The references found in a library or the search path, for one observation.
    found_elsewhere: list[dict[str, Any]] = []
    not_searched_elsewhere: list[str] = []

    primary_destination = _destination_for(stands_at, staging_root, roots, root_index)

    def add_manifest(entry: ManifestEntry) -> None:
        key = (entry.path, entry.section)
        if key in manifest_keys:
            return
        manifest_keys.add(key)
        manifest.append(entry)

    def snapshot_file(path: Path, destination: Path, depth: int, *, walk: bool = True) -> Path:
        """Copy one source into the staging tree and record it in the manifest.

        ``walk=False`` stages a file whose references are not ours to follow —
        the authoring origin, which is not SPICE. It still goes through here so
        it lands in the same bookkeeping: a path staged twice is copied once,
        and the copy the walk wrote is never overwritten by a plain one.

        A link keeps its own path here (``Located.card_file``): the names on
        its cards are read from the link's folder, so a file reached through
        two links is two copies, each naming the files of its own folder.
        """
        resolved = path if path.is_symlink() else path.resolve(strict=True)
        prior = source_destinations.get(resolved)
        if prior is None:
            data = resolved.read_bytes()
            # Under the path of the file itself too, which is how a reader that
            # follows links asks for it.
            source_bytes[resolved] = source_bytes[resolved.resolve()] = data
            source_digest = hashlib.sha256(data).hexdigest()
            source_digests[resolved] = source_digest
            if walk and depth > 0 and source_digest in compact_digests:
                destination = _compact_destination(resolved, staging_root)
            owner = destination_owners.setdefault(str(destination).casefold(), resolved)
            if owner != resolved:
                raise DeckStagingError(
                    "staging_collision", "Two captured sources resolve to the same staged filename"
                )
            source_destinations[resolved] = destination
            add_manifest(
                ManifestEntry(
                    path=resolved,
                    sha256=source_digest,
                    staged=True,
                    live=False,
                    staged_path=destination,
                )
            )
        else:
            destination = prior
            data = source_bytes[resolved]
        if not walk:
            if prior is None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(destination, data, durable=True)
            return destination
        if resolved in processing:
            return destination
        prior_depth = processed_depths.get(resolved)
        if prior_depth is not None and prior_depth <= depth:
            return destination
        processing.add(resolved)
        try:
            text, encoding = decode_circuit_bytes(
                data, "deck" if depth == 0 else "include", resolved
            )
            # The deck's references and values are the cards LTspice reads: an
            # include named in its title or after its .END is not staged, and
            # those cards are copied as they are.
            parsed = lex_for_edit(text, deck=depth == 0)
            # Each file is copied from its source anew, so its list is too.
            replaced = rewrites[destination] = []
            anchor = stands_at if resolved == source else resolved

            def name_on_card(reference: IncludeReference, file: Path, *, copied: bool) -> None:
                written = _write_card_path(
                    reference,
                    file,
                    copied=copied,
                    holder=destination,
                    dialect=dialect,
                    windows_paths=windows_paths,
                )
                if written is not None:
                    replaced.append(written)

            for card, error in unreadable_references(parsed.read, dialect):
                raise DeckStagingError(
                    "include_unstaged",
                    f"Cannot stage the reference on line {card.line_start} of "
                    f"{resolved}: {error.message}, so which file it names is not "
                    f"known. {error.suggestion[:1].upper()}{error.suggestion[1:]}.",
                    reference=" ".join(card.body.split()),
                    file=resolved,
                    line=card.line_start,
                )
            for reference in scan_include_references(
                parsed.read, anchor, family=dialect, depth=depth, reader=reader
            ):
                located = locate_reference(
                    anchor,
                    reference.raw_path,
                    reader,
                    head=reference.head,
                    deck=None if depth == 0 else stands_at,
                )
                target = located.path or located.first
                # ``named`` is the file as its cards are read, ``target_resolved``
                # the one the sandbox judges: a link's target.
                named = located.card_file
                if (unchecked := read_in_another_mode(reference, reader)) is not None:
                    observations.append(
                        {
                            "code": "include_mode_not_checked",
                            "kind": "coverage",
                            "detail": f"{unchecked[:1].upper()}{unchecked[1:]}. Name it with "
                            ".include to have it read in the run's mode.",
                            "evidence": {
                                "file": str(resolved),
                                "line": reference.card.line_start,
                                "reference": reference.raw_path,
                            },
                        }
                    )
                target_resolved = resolve_existing(named) if named is not None else None
                target_root = None
                if target_resolved is not None:
                    target_root = _containing_root(target_resolved, roots)
                    if target_root is None and not confined:
                        roots.append(target_resolved.parent)
                        target_root = len(roots) - 1
                reason = _unstaged_reason(
                    target,
                    target_resolved,
                    target_root,
                    depth=depth,
                    max_depth=max_depth,
                )
                missing = target_resolved is None and depth < max_depth
                if missing:
                    # Why nothing is read: where the server looked, what it
                    # did not search, and how to fix the request.
                    reason = _no_file(reference, reader, located)
                if reason is not None:
                    # A refused name with a folder is not passed as written:
                    # LTspice does not search for it, and naming it where the
                    # server would read it names a file that is not the one.
                    refused_in_place = (
                        located.refused is not None and not located.simulator_searches
                    )
                    if not allow_live_includes or refused_in_place:
                        if missing:
                            raise DeckStagingError(
                                "include_unstaged",
                                f"Cannot stage {directive_head(reference.card)} {reference.raw_path} on line "
                                f"{reference.card.line_start} of {resolved}: {reason}"
                                + (
                                    ", or pass allow_live_includes: true to pass the card "
                                    "to LTspice as written"
                                    if located.simulator_searches
                                    and located.refused is None
                                    and reference.first_word is None
                                    else ""
                                )
                                + ".",
                                reference=reference.raw_path,
                                file=resolved,
                                line=reference.card.line_start,
                            )
                        # Only the root escape has these two remedies; an
                        # over-deep chain is not fixed by either, and naming
                        # them there would misdirect.
                        escaped = target_resolved is not None and target_root is None
                        raise DeckStagingError(
                            "include_unstaged",
                            f"Cannot stage reference {reference.raw_path!r} from "
                            f"{resolved}: {reason}"
                            + (f". {_ROOT_ESCAPE_REMEDY}" if escaped else ""),
                            reference=reference.raw_path,
                            file=resolved,
                            line=reference.card.line_start,
                        )
                    # Where a recording shows which file the build reads for
                    # a name refused, the manifest names that file.
                    live_path = located.build_reads or named or target
                    # A name LTspice may search its own folders for is left
                    # as written, so it does; any other is named where the
                    # server would read it.
                    searched_by_simulator = missing and located.simulator_searches
                    add_manifest(
                        ManifestEntry(
                            path=live_path,
                            sha256="",
                            staged=False,
                            live=True,
                            reason=reason,
                            section=reference.section,
                        )
                    )
                    if not searched_by_simulator:
                        name_on_card(reference, live_path, copied=False)
                    start = None
                    names_unchecked = ""
                    if (
                        reader.family == "ngspice"
                        and target_resolved is not None
                        and target_resolved.is_file()
                    ):
                        start = _ngspice_start_folder()
                        names_unchecked = _names_not_checked(
                            target_resolved, escaped=target_root is None, start=start
                        )
                    observations.append(
                        {
                            "code": "live_include",
                            "kind": "provenance",
                            "detail": (
                                _passed_as_written(reference.raw_path, located)
                                if searched_by_simulator
                                else f"Reference {reference.raw_path!r} will be read live; "
                                "its content is not covered by the staged snapshot hash."
                                + names_unchecked
                            ),
                            "evidence": {
                                "file": str(resolved),
                                "reference": reference.raw_path,
                                "reason": reason,
                                **({"started_in": str(start)} if start is not None else {}),
                                **(
                                    {"looked": [str(folder) for folder in located.looked]}
                                    if missing
                                    else {}
                                ),
                            },
                        }
                    )
                    continue

                if located.from_library is not None or located.from_search_path is not None:
                    found_elsewhere.append(
                        {
                            "file": str(resolved),
                            "line": reference.card.line_start,
                            "reference": reference.raw_path,
                            "path": str(named),
                            "looked": [str(folder) for folder in located.looked],
                            **(
                                {"others": [str(other) for other in located.others]}
                                if located.others
                                else {}
                            ),
                        }
                    )
                    not_searched_elsewhere.extend(
                        sentence
                        for sentence in located.not_searched
                        if sentence not in not_searched_elsewhere
                    )

                assert named is not None
                assert target_root is not None
                named_root = (
                    target_root if named == target_resolved else _containing_root(named, roots)
                )
                actual_destination = snapshot_file(
                    named,
                    _destination_for(named, staging_root, roots, named_root)
                    if named_root is not None
                    # A link in a folder outside every root, to a file in one.
                    else staging_root / f"link-{len(source_destinations)}" / named.name,
                    depth + 1,
                )
                add_manifest(
                    ManifestEntry(
                        path=named,
                        sha256=source_digests[named],
                        staged=True,
                        live=False,
                        staged_path=actual_destination,
                        section=reference.section,
                    )
                )
                name_on_card(reference, actual_destination, copied=True)

            data_paths = [
                (named, rewritten)
                for named in scan_data_references(parsed.read, dialect)
                if (rewritten := stage_data_file(named, resolved, depth)) is not None
            ]
            # Last first, so a rewrite never moves a span still to be rewritten
            # on the same card.
            for named, rewritten in sorted(data_paths, key=lambda item: -item[0].start):
                try:
                    replaced.append(
                        _replace_path(
                            named.card,
                            named.start,
                            named.end,
                            rewritten,
                            copied=not is_absolute_reference(named.raw_path),
                        )
                    )
                except SpiceLexError as exc:
                    raise DeckStagingError(
                        "data_file_unstaged",
                        f"Cannot name the staged copy of {named.keyword}{named.raw_path} on "
                        f"line {named.card.line_start} of {resolved}: {exc.message}. Write "
                        "the path on one line of the card.",
                        reference=named.raw_path,
                        file=resolved,
                        line=named.card.line_start,
                    ) from exc

            destination.parent.mkdir(parents=True, exist_ok=True)
            # Every staged SPICE file is a simulator input. A micro-sign suffix
            # is spelled 'u', which every simulator in every encoding reads as
            # micro: a UTF-8 µ reaches LTspice XVII as the two cp1252
            # characters 'Âµ' and silently loses its scale.
            # Read before the fold, which spells the signs the readings name.
            # A sheet's export is the server's file, not one the caller stored:
            # how a build reads its bytes says nothing of how it reads the sheet.
            readings = readings_of_cards(parsed.read, encoding, file=resolved)
            if exported and resolved == source:
                # A sheet's export is the server's file, not one the caller
                # stored: the sheet's own bytes are what a build reads.
                of_sheet = readings_of_sheet(parsed.read, authored)
                if of_sheet is None:
                    observations.append(_sheet_unread_observation(authored))
                else:
                    stated.extend(of_sheet)
            else:
                stated.extend(readings)
            # Before the fold, which skips the path of a card it knows for an
            # include.
            respelled = _write_known_heads(parsed.read, dialect)
            folded = fold_micro_suffix_cards(parsed.read, dialect)
            # The fold changes what a value means only where the cp1252 reader
            # reads the file's sign otherwise (stored_values).
            if (
                folded
                and cp1252_reader is not None
                and any(reading.build == CP1252_BUILD for reading in readings)
            ):
                observations.append(_micro_fold_observation(resolved, folded, cp1252_reader))
            codec = rewrite_codec(encoding)
            if dialect != "ltspice" and not all(path.staged.isascii() for path in replaced):
                codec = "utf-8"
            changed = bool(folded or replaced or respelled)
            staged_text = emit(parsed.cards) if changed else text
            staged_bytes = encode_spice_text(staged_text, codec) if changed else data
            atomic_write_bytes(destination, staged_bytes, durable=True)
            staged_texts[resolved] = staged_text
            staged_digests[resolved] = hashlib.sha256(staged_bytes).hexdigest()
            staged_codecs[resolved] = codec
        finally:
            processing.discard(resolved)
        processed_depths[resolved] = depth
        return destination

    def stage_data_file(data: DataReference, reader: Path, depth: int) -> str | None:
        """Stage the data file ``data`` names on a card of ``reader``; return
        the text that replaces its path on the card, or None to keep it."""
        where = f"{data.keyword}{data.raw_path} on line {data.card.line_start} of {reader}"
        absolute = is_absolute_reference(data.raw_path)
        if not absolute and not relative_data_path_established(dialect, in_deck=depth == 0):
            raise DeckStagingError(
                "data_file_unestablished",
                f"Cannot stage {where}: LTspice builds read a relative data path on "
                "a card in an included file from different folders (LTspice 26 from "
                "the included file's folder, LTspice XVII from the deck's folder; on "
                "a card in the deck both read the deck's folder). Name the file by an "
                "absolute path, or move the card into the deck.",
                reference=data.raw_path,
                file=reader,
                line=data.card.line_start,
            )
        target = _join_reference(stands_at.parent, data.raw_path)
        try:
            located = resolve_safe_path(str(target), allowed_roots)
        except PathSecurityError as exc:
            raise DeckStagingError(
                "data_file_outside_allowed_paths",
                f"Cannot stage {where}: {exc}. Add its folder to [security] "
                "allowed_paths (LTSPICE_MCP_ALLOWED_PATHS), or move the file into "
                "an allowed folder.",
                reference=data.raw_path,
                file=reader,
                line=data.card.line_start,
            ) from exc
        if not located.is_file():
            raise DeckStagingError(
                "data_file_missing",
                f"Cannot stage {where}: {target} "
                + ("is not a file" if located.exists() else "does not exist")
                + (
                    ""
                    if absolute
                    else f". A relative path is read from the deck's folder ({stands_at.parent})"
                )
                + ". Put the file there, or correct the path on the card.",
                reference=data.raw_path,
                file=reader,
                line=data.card.line_start,
            )
        if absolute:
            if located not in live_data:
                live_data.add(located)
                add_manifest(
                    ManifestEntry(
                        path=located,
                        sha256="",
                        staged=False,
                        live=True,
                        reason="data file named by an absolute path, read where it is",
                    )
                )
                observations.append(
                    {
                        "code": "live_data_file",
                        "kind": "provenance",
                        "detail": (
                            f"{data.keyword}{data.raw_path} is named by an absolute path, "
                            "so the run reads it where it is; its content is not covered "
                            "by the staged snapshot hash. Name it relative to the deck to "
                            "have it staged."
                        ),
                        "evidence": {"file": str(reader), "reference": data.raw_path},
                    }
                )
            if windows_paths and not (
                _WINDOWS_DRIVE_RE.match(data.raw_path) or data.raw_path.startswith("\\\\")
            ):
                return _render_path(_render_absolute(located, windows_paths), data.quoted)
            return None
        root = _containing_root(located, roots)
        if root is None:
            roots.append(located.parent)
            root = len(roots) - 1
        copied = snapshot_file(
            located, _destination_for(located, staging_root, roots, root), depth + 1, walk=False
        )
        return _render_path(_render_absolute(copied, windows_paths), data.quoted)

    def _snapshot_origin(resolved: Path) -> str:
        """Snapshot the file the primary deck was generated from; return its digest.

        It carries no include references — it is not SPICE — so it is staged
        without walking. It joins the manifest as a staged entry so every later
        check over that manifest sees it: drift verification is the one that
        matters, since an edit to the schematic leaves the previously exported
        netlist on disk byte-identical.
        """
        if not exported:
            return primary_sha
        origin_root = _containing_root(resolved, allowed)
        if origin_root is None:
            raise DeckStagingError(
                "include_unstaged",
                f"Source {resolved} is outside the configured allowed roots",
                reference=str(resolved),
            )
        snapshot_file(
            resolved,
            _destination_for(resolved, staging_root, roots, origin_root),
            0,
            walk=False,
        )
        return source_digests[resolved]

    staged_primary = snapshot_file(source, primary_destination, 0)
    if found_elsewhere:
        observations.append(_library_file_read(found_elsewhere, not_searched_elsewhere, library))
    # Every staged file's readings, stated together: one observation per build
    # and kind of reading, whatever the number of files and values.
    observations.extend(_read_otherwise_observations(stated, stated_builds))
    primary_sha = next(
        entry.sha256 for entry in manifest if entry.path == source and entry.section is None
    )
    origin_sha = _snapshot_origin(authored)
    return StagedDeck(
        source_path=source,
        stands_at=stands_at,
        staged_deck=staged_primary,
        text=staged_texts[source],
        sha256=primary_sha,
        origin_sha256=origin_sha,
        manifest=manifest,
        observations=observations,
        source_contents=source_bytes,
        includes=[
            StagedFile(
                source=path,
                staged_path=source_destinations[path],
                text=text,
                sha256=staged_digests[path],
                codec=staged_codecs[path],
            )
            for path, text in staged_texts.items()
            if path != source
        ],
        codec=staged_codecs[source],
        rewrites={path: found for path, found in rewrites.items() if found},
    )


def staged_copy_family(family: str | None) -> str | None:
    """The family a staged copy's references are split as, by the readers of
    staged copies below, for a run on ``family``.

    Every family's copy is split alike, since staging writes an LTspice path
    of more than one word in quotes (``stage_deck``) and splits every other
    family's as ngspice does. What differs is which cards name a file: only
    ngspice reads one for ``.incpslt`` and ``.libsave``, which its copy keeps
    (``KEPT_INCLUDE_HEADS``), so a reader of ngspice's copies says so. None, for
    another simulator or a reader not told which, finds the cards every
    simulator reads."""
    return family if family == "ngspice" else None


def staged_reference_targets(
    text: str, source: Path, *, depth: int, family: str | None = None
) -> list[Path]:
    """Return the resolved paths one staged file's include references name, in
    a copy staged for the simulator ``family`` (``staged_copy_family``).

    At ``depth`` 0 the file is the deck, and its references are the ones
    staging followed: none in its title or after its ``.END``.
    """
    return staged_card_reference_targets(
        lex_for_edit(text, deck=depth == 0).read, source, depth=depth, family=family
    )


def staged_card_reference_targets(
    cards: list[SpiceCard], source: Path, *, depth: int, family: str | None = None
) -> list[Path]:
    """Resolve staged references from cards already parsed for this file."""
    return [
        staged_reference_target(source, reference.raw_path).resolve()
        for reference in scan_include_references(
            cards, source, family=staged_copy_family(family), depth=depth
        )
    ]


def rewrite_staged_references(
    text: str,
    source: Path,
    renames: dict[Path, str],
    *,
    depth: int,
    family: str | None = None,
) -> str:
    """Repoint include references at renamed copies sitting beside the originals.

    Only the reference's final path segment is rewritten, so whatever spelling
    staging chose for the rest of it — a full path, a POSIX relative hop between
    two deep LTspice files, a Windows path handed to LTspice across the WSL
    boundary — survives untouched. That is why ``renames`` is keyed by resolved
    path and valued by bare filename: a copy that is not a sibling of its
    original cannot be addressed this way. At ``depth`` 0 the file is the deck, and a
    reference in its title or after its ``.END`` is left as it is.
    """
    lexed = lex_for_edit(text, deck=depth == 0)
    return (
        emit(lexed.cards)
        if rewrite_staged_reference_cards(
            lexed.read, source, renames, depth=depth, family=family
        )
        else text
    )


def rewrite_staged_reference_cards(
    cards: list[SpiceCard],
    source: Path,
    renames: dict[Path, str],
    *,
    depth: int,
    family: str | None = None,
) -> bool:
    """``rewrite_staged_references`` over cards already lexed, in place.

    Returns whether any reference was rewritten.
    """
    changed = False
    for reference in scan_include_references(
        cards, source, family=staged_copy_family(family), depth=depth
    ):
        target = staged_reference_target(source, reference.raw_path).resolve()
        name = renames.get(target)
        if name is None:
            continue
        renamed = _replace_last_segment(reference.raw_path, name)
        # Staging put a name in quotes where it needs them; the copy's needs
        # them too.
        quoted = reference.token.kind == TokenKind.QUOTED and _needs_quotes(renamed)
        _replace_reference(reference, renamed, quoted=quoted, copied=True)
        changed = True
    return changed


def _replace_last_segment(raw_path: str, name: str) -> str:
    cut = max(raw_path.rfind("/"), raw_path.rfind("\\"))
    return name if cut < 0 else raw_path[: cut + 1] + name


def verify_staged_manifest(manifest: list[ManifestEntry]) -> list[dict[str, Any]]:
    """Surface source drift without changing which staged bytes are consumed."""
    observations: list[dict[str, Any]] = []
    checked: set[Path] = set()
    for entry in manifest:
        if not entry.staged or entry.live or entry.path in checked:
            continue
        checked.add(entry.path)
        try:
            current = sha256_file(entry.path)
        except OSError as exc:
            observations.append(
                {
                    "code": "source_unavailable_after_staging",
                    "kind": "provenance",
                    "detail": (
                        f"Source {entry.path} is no longer readable; the staged copy "
                        "remains the experiment input."
                    ),
                    "evidence": {"path": str(entry.path), "error": str(exc)},
                }
            )
            continue
        if current != entry.sha256:
            observations.append(
                {
                    "code": "source_modified_after_staging",
                    "kind": "provenance",
                    "detail": (
                        f"Source {entry.path} changed after the manifest was created; "
                        "the experiment continues to use the staged copy."
                    ),
                    "evidence": {
                        "path": str(entry.path),
                        "manifest_sha256": entry.sha256,
                        "current_sha256": current,
                    },
                }
            )
    return observations


def _resolved_roots(roots: Sequence[Path]) -> list[Path]:
    resolved = []
    for root in roots:
        try:
            resolved.append(root.resolve(strict=True))
        except OSError:
            resolved.append(root.resolve(strict=False))
    return resolved


def _containing_root(path: Path, roots: list[Path]) -> int | None:
    for index, root in enumerate(roots):
        if path == root or path.is_relative_to(root):
            return index
    return None


def _compact_destination(source: Path, staging_root: Path) -> Path:
    """Short, source-specific names in a namespace disjoint from case clones."""
    suffixes = [suffix.casefold() for suffix in source.suffixes]
    suffix = source.suffix.casefold()
    for marker in (".lib", ".sub"):
        if marker in suffixes[:-1]:
            suffix = marker + suffix
            break
    identity = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:32]
    return staging_root / f"model-{identity}{suffix}"


def _destination_for(
    source: Path,
    staging_root: Path,
    roots: list[Path],
    root_index: int,
) -> Path:
    relative = source.relative_to(roots[root_index])
    return staging_root / f"root-{root_index}" / relative


def scan_include_references(
    cards: list[SpiceCard],
    source: Path,
    *,
    family: str | None,
    depth: int = 0,
    exists: Callable[[Path], bool] | None = None,
    reader: LibraryReader | None = None,
) -> list[IncludeReference]:
    """Return quote-aware include/library references from parsed cards.

    ``family`` is the simulator family that reads the cards. The one place a
    ``.lib`` card is split into a path and a section: LTspice reads the whole
    rest of the line as one path, quoted or not (recorded on both builds:
    ``deck/lib_path_space_unquoted``, ``deck/lib_path_space_quoted``,
    ``deck/lib_section``), so its references name no section. Every other
    family reads the second word as the path and a third as the section, as
    ngspice does. A staged copy writes an LTspice path of more than one word
    in quotes (``stage_deck``), so the two readings of a staged copy agree.

    ``depth`` is 0 for the deck itself and >0 for a file reached by following
    a reference out of it — inside such a file a bare ``.lib <name>`` is a
    section declaration, not an include.

    ``reader`` decides whether a name names a file (``locate_reference``);
    by default the family's reader given no library, which looks beside
    ``source`` only.
    """
    probe = reader or _family_reader(family)
    closed = _closed_sections(cards, family)
    references: list[IncludeReference] = []
    for card in cards:
        if card.kind != "directive":
            continue
        try:
            tokens = tokenize_body(card.body)
        except SpiceLexError:
            if include_head(directive_head(card), family) is not None:
                # Which file it names is not known, so the references read
                # are not all of them. Staging refuses the card by its line
                # (``unreadable_references``) before reading any.
                raise
            continue  # a directive that names no file
        tokens = [token for token in tokens if token.kind != TokenKind.COMMENT_TRAIL]
        if len(tokens) < 2:
            continue
        written = tokens[0].text.casefold()
        head = include_head(written, family)
        if head is None:
            continue
        is_lib = head == ".lib"
        path_token = tokens[1]
        raw_path = unquote(path_token.text)
        first_word: str | None = None
        first_word_file: Path | None = None
        if is_lib and family == "ltspice" and len(tokens) > 2:
            # The rest of the line, as written, is one path.
            start, end = tokens[1].body_offset, tokens[-1].body_end
            path_token = Token(
                TokenKind.BARE, card.body[start:end], None, None, start, end - start
            )
            raw_path = path_token.text
            first_word = unquote(tokens[1].text)
            found = locate_reference(source, first_word, probe, head=head, exists=exists)
            if found.names_a_file:
                # None when the lookup refused to settle which file it is.
                first_word_file = found.path
            else:
                first_word = None
            section = None
        else:
            section = unquote(tokens[2].text) if is_lib and len(tokens) > 2 else None
        if not raw_path:
            continue
        if (
            is_lib
            and section is None
            and len(tokens) == 2
            and looks_like_section_declaration(
                raw_path, source, depth, closed=id(card) in closed, exists=exists, reader=probe
            )
        ):
            continue
        references.append(
            IncludeReference(
                card=card,
                token=path_token,
                raw_path=raw_path,
                section=section,
                source=source,
                nested=depth > 0,
                head=head,
                first_word=first_word,
                first_word_file=first_word_file,
            )
        )
    return references


@dataclass(frozen=True)
class DataReference:
    """One data file a card reads when it runs, named in the card's text.

    ``start`` and ``end`` are the span of the path in the card's body as
    written, quotes included, so a rewrite replaces the path and nothing else.
    """

    card: SpiceCard
    start: int
    end: int
    raw_path: str
    quoted: bool
    #: How the card names the file, as a refusal quotes it (``wavefile=``).
    keyword: str


#: The data files each simulator reads, by the words that name them on a card
#: it reads. LTspice: a V or I source's ``wavefile=`` (the
#: ``wavefile-source-nodes`` recordings), the same written ``wavefile level.wav``
#: with no ``=`` (``wavefile-without-equals``), and a PWL source's ``file=``
#: (``data-file-relative-path``). ngspice: a ``filesource`` model's ``file=``
#: (measured on ngspice-42; ``tests/test_staged_data_files.py``). Other
#: simulators' data cards are not read here.
DATA_READING_DIALECTS = frozenset({"ltspice", "ngspice"})


def scan_data_references(cards: list[SpiceCard], dialect: str | None) -> list[DataReference]:
    """The data files ``cards`` name, as the simulator of ``dialect`` reads them.

    The one reader of these cards: staging copies what it returns, and a
    recoverable run checks that each file it returns was frozen with the deck
    (``experiment_inputs._verify_inputs``). A data file is read when the case
    runs, so the staged copy of the deck must name a file the run can open.
    Whether it is known where a simulator looks for a relative path is
    ``relative_data_path_established``.
    """
    if dialect not in DATA_READING_DIALECTS:
        return []
    found: list[DataReference] = []
    for card in cards:
        try:
            tokens = [
                token
                for token in tokenize_body(card.body)
                if token.kind != TokenKind.COMMENT_TRAIL
            ]
        except SpiceLexError:
            continue  # reported by the lint's unreadable-card rule
        if dialect == "ltspice":
            found.extend(_ltspice_data_references(card, tokens))
        else:
            found.extend(_ngspice_data_references(card, tokens))
    return found


def _ltspice_data_references(card: SpiceCard, tokens: list[Token]) -> list[DataReference]:
    if card.kind != "instance" or not tokens or tokens[0].text[:1].upper() not in "VI":
        return []
    found = []
    for index, token in enumerate(tokens):
        if token.kind == TokenKind.KEY_VALUE and (token.key or "").casefold() in {
            WAVEFILE,
            "file",
        }:
            reference = _value_reference(card, card.body, token, 0, f"{token.key}=")
            if reference is not None:
                found.append(reference)
        elif (
            token.kind == TokenKind.BARE
            and token.text.casefold() == WAVEFILE
            and index + 1 < len(tokens)
            and tokens[index + 1].kind in (TokenKind.BARE, TokenKind.QUOTED)
        ):
            path = tokens[index + 1]
            raw = unquote(path.text)
            if raw:
                found.append(
                    DataReference(
                        card,
                        path.body_offset,
                        path.body_end,
                        raw,
                        path.kind == TokenKind.QUOTED,
                        f"{token.text} ",
                    )
                )
    return found


def _ngspice_data_references(card: SpiceCard, tokens: list[Token]) -> list[DataReference]:
    if card.kind != "model" or len(tokens) < 3:
        return []
    if tokens[2].text.split("(", 1)[0].casefold() != "filesource":
        return []
    found = []
    for token in tokens[2:]:
        if token.kind == TokenKind.KEY_VALUE:
            candidates, text, offset = [token], card.body, 0
        elif token.kind == TokenKind.PARENED:
            text = token.text[1:-1]
            offset = token.body_offset + 1
            try:
                candidates = tokenize_body(text)
            except SpiceLexError:
                continue
        else:
            continue
        for candidate in candidates:
            if (
                candidate.kind == TokenKind.KEY_VALUE
                and (candidate.key or "").casefold() == "file"
            ):
                reference = _value_reference(card, text, candidate, offset, f"{candidate.key}=")
                if reference is not None:
                    found.append(reference)
    return found


def _value_reference(
    card: SpiceCard, text: str, token: Token, offset: int, keyword: str
) -> DataReference | None:
    """The path a ``key=path`` token names, with its span in ``card.body``.

    ``text`` is the text the token was read from, which starts at ``offset``
    in the card's body (the inside of a model's parentheses).
    """
    written = text[token.body_offset : token.body_end]
    value = written.split("=", 1)[1]
    start = token.body_offset + len(written) - len(value) + (len(value) - len(value.lstrip()))
    value = value.strip()
    raw = unquote(value)
    if not raw:
        return None
    quoted = raw != value
    return DataReference(card, offset + start, offset + start + len(value), raw, quoted, keyword)


def relative_data_path_established(dialect: str | None, *, in_deck: bool) -> bool:
    """Whether every build of the simulator of ``dialect`` reads a relative
    data path from one folder, the deck's, so staging can copy the file from
    there.

    LTspice reads a relative path on a card in the deck from the deck's
    folder, never from the folder it was started in (the
    ``data-file-relative-path`` recordings, both builds). For a card in an
    included file the builds differ (``data-file-relative-path-in-include``):
    LTspice 26 reads it from the included file's folder, LTspice XVII from
    the deck's folder, and staging does not know which build runs the deck,
    so no folder is established. ngspice-42 reads it
    from the deck's folder for a card in the deck and in an included file
    alike, and only then from the folder it was started in, which the server
    does not choose for a run (``tests/test_staged_data_files.py``).
    """
    return in_deck or dialect != "ltspice"


def unreadable_references(
    cards: list[SpiceCard], family: str | None
) -> list[tuple[SpiceCard, SpiceLexError]]:
    """The include and library cards of ``family`` whose path cannot be read, because the
    card cannot be split into parts (``spice_lex.unreadable_cards``): an
    unclosed quote, brace or parenthesis, or a closer with nothing open.
    ``scan_include_references`` raises the lexer's error on any of them and
    ``card_sections`` on a ``.lib``, so staging refuses them by line first,
    instead of running a deck whose files it could not check."""
    return [
        (card, error)
        for card, error in unreadable_cards(cards)
        if card.kind == "directive" and include_head(directive_head(card), family) is not None
    ]


def closure_depth(index: int) -> int:
    """0 for the deck itself, 1 for anything it pulls in.

    Only that distinction reaches the section predicate — a bare ``.lib X`` is
    a section declaration in any file reached by following a reference — so a
    file three includes deep still reads as depth 1. Written once here, beside
    the predicate that consumes it, so a closure cannot number its files one
    way and have them read another.
    """
    return 0 if index == 0 else 1


def card_sections(
    cards: list[SpiceCard],
    source: Path,
    depth: int = 0,
    *,
    exists: Callable[[Path], bool] | None = None,
    reader: LibraryReader | None = None,
) -> list[str | None]:
    """Name the ``.lib``/``.endl`` section each card sits in, or ``None``.

    The lexer tracks ``.SUBCKT`` nesting but not library sections, so this walks
    the card list once and pairs each card with its enclosing section. With a
    second argument a ``.lib`` is a *select* (``.lib mos.lib ff``) and never
    opens anything; whether a single-argument one names a file or opens a
    section is answered by ``looks_like_section_declaration`` right here, so a
    caller cannot pair up an answer that disagrees with staging's.

    Lives beside that predicate because a second copy that reads a plain include
    as a section opens a section nothing closes: every later card is stamped
    with it, no declaration reads as top level any more, and an exact-name
    target that resolves today is refused as ambiguous.
    """
    sections: list[str | None] = []
    family = reader.family if reader is not None else None
    closed = _closed_sections(cards, family)
    stack: list[str] = []
    for card in cards:
        sections.append(stack[-1] if stack else None)
        if card.kind != "directive":
            continue
        try:
            body_tokens = tokenize_body(card.body)
        except SpiceLexError:
            head = directive_head(card)
            if include_head(head, family) == ".lib":
                # Whether it opens a section is not known; staging refuses it
                # by its line (``unreadable_references``).
                raise
            if head == ".endl" and stack:
                stack.pop()
            continue
        tokens = [token for token in body_tokens if token.kind != TokenKind.COMMENT_TRAIL]
        if not tokens:
            continue
        head = tokens[0].text.casefold()
        if head == ".endl" and stack:
            stack.pop()
        elif include_head(head, family) == ".lib" and len(tokens) == 2:
            name = unquote(tokens[1].text)
            if name and looks_like_section_declaration(
                name, source, depth, closed=id(card) in closed, exists=exists, reader=reader
            ):
                stack.append(name)
    return sections


@dataclass(frozen=True)
class LibraryReader:
    """Who reads a deck's ``.lib`` cards: the simulator family and, for
    ngspice, the compatibility mode it reads the deck in (``""`` for native),
    which decides what a ``.lib`` card brings in (``library_read``).

    For LTspice, ``library`` is the library of the build that runs
    (``simulator.ltspice_library_of``) and ``search_path`` its
    ``LibrarySearchPath`` setting (``simulator.ltspice_search_path_of``),
    which decide where a bare name is found (``locate_reference``). None is
    "this reader was given none": a reader of staged copies, which never
    searches a library.
    """

    family: str | None
    mode: str | None = None
    library: LtspiceLibrary | None = None
    search_path: SearchPath | None = None

    def __post_init__(self) -> None:
        if self.family == "ngspice" and self.mode is None:
            raise ValueError("ngspice reads a .lib card by its mode; give the run's mode")


def _family_reader(family: str | None) -> LibraryReader:
    """The reader of ``family`` given no library, for a reader that splits a
    deck's references but does not read its library cards."""
    return LibraryReader("ltspice") if family == "ltspice" else UNDECIDED_READER


#: The reader for a deck whose simulator's reading of a library is not
#: decided (QSPICE, Xyce, or none named): the reading the server had before
#: it knew ngspice's, kept for them (``library_read``).
UNDECIDED_READER = LibraryReader(None)


@dataclass(frozen=True)
class LibraryRead:
    """What one include or library card brings in (``library_read``).

    ``unread`` says why nothing is read, and ``rule_id`` names the refusal the
    lint gives it; with neither, ``reads`` says which cards of the file are
    read: ``selected`` names the one section read (None reads every
    section), and ``outside`` whether the cards outside every section are.
    """

    selected: str | None = None
    outside: bool = True
    unread: str | None = None
    rule_id: str | None = None

    def reads(self, owner: str | None) -> bool:
        """Whether a card of the file in section ``owner`` (``card_sections``;
        None outside every section) is read. The one comparison of a card's
        section with the section a card selects."""
        if self.unread is not None:
            return False
        if owner is None:
            return self.outside
        return self.selected is None or owner.casefold() == self.selected.casefold()


#: What ngspice does after it fails to find a file a ``.lib`` line names as an
#: include, which differs by build: none of the file's cards are read in
#: either, and only whether the run stops differs (ngspice-42 measured here,
#: ngspice-45 in CI, ``tests/test_library_card_read.py``).
AFTER_A_MISSING_INCLUDE = (
    "whether the run then stops on the missing include or goes on without them, "
    "a wrong number, depends on the ngspice build (ngspice-42 goes on, ngspice-45 stops)"
)

#: The file itself, or a file pulled in whole: every card is read.
WHOLE_FILE = LibraryRead()


def library_read(
    reference: IncludeReference | None,
    sections: Sequence[str | None] | None,
    reader: LibraryReader,
    located: Located | None = None,
    file: Path | None = None,
) -> LibraryRead:
    """What ``reference`` brings in for ``reader``: one section's cards, the
    whole file, or nothing, with the reason.

    ``reference`` is None for the deck itself, which is read whole.
    ``sections`` are the ``card_sections`` of the file it names, or None when
    no such file is found; ``located`` is then the lookup that found none
    (``locate_reference``), whose text says why. ``file`` is the user's file
    that it names, for the full path an advised card gives. The one answer
    every reader of a deck's library cards asks: hierarchy discovery, the
    linter, the analyses a run expects, the comparison of ``verify_circuit``
    and the mismatch plan.

    - LTspice reads the rest of the line as one path
      (``scan_include_references``) and a file by that name whole. No such
      file brings in nothing, and neither does a ``.lib`` of a file that
      declares sections: LTspice 26 and XVII read the file's own ``.lib tt``
      as a library file ``tt`` that does not exist and run nothing
      (``lib-whole-sectioned`` in ``inputs/cases.toml``). What an
      ``.include`` of such a file brings in is not recorded: it is read
      whole, as before.
    - ngspice, measured on ngspice-42 and, where it differs, ngspice-45
      (``tests/test_library_card_read.py``):
      with a section named, only that section's cards, not the cards outside
      every section; in a mode that reads ``.lib`` as an include (``lt`` or
      ``ps`` set) or not at all (``s3``), nothing. With no section, in a mode
      that reads ``.lib`` as an include, the whole file when it declares no
      section, and nothing when it does: the file's own ``.lib tt`` is read as
      an include of a file ``tt`` that does not exist, and no card of the
      file is read. ngspice-42 then runs on without them, a wrong number;
      ngspice-45 stops on the missing include (``AFTER_A_MISSING_INCLUDE``).
      In any other mode ngspice stops on the card
      ("unimplemented dot command '.lib'"). An include of a file that
      declares sections reads its section lines as the deck's own: a mode
      that reads ``.lib`` as an include drops every card of the file, and
      any other stops on the first one.
    - Any other simulator's reading is not decided: a section named reads
      that section and the cards outside every section, and none reads the
      whole file, as before.
    """
    if reference is None:
        return WHOLE_FILE
    missing = LibraryRead(
        unread=_no_file(reference, reader, located), rule_id=_missing_rule(reference, reader)
    )
    if reader.family != "ngspice":
        if sections is None:
            return missing
        if reader.family == "ltspice" and reference.head == ".lib":
            named = _sections_named(sections)
            if named:
                return LibraryRead(
                    unread=(
                        f"LTspice has no library sections: it reads {reference.raw_path} "
                        f"whole, and the file's own section line (.lib {named[0]}) as a "
                        f"library file {named[0]!r} that does not exist, so it runs nothing. "
                        "Include a file that holds only the section's cards"
                    ),
                    rule_id="lib-section-ltspice",
                )
        if reference.head != ".lib" or reader.family == "ltspice":
            return WHOLE_FILE
        return LibraryRead(selected=reference.section) if reference.section else WHOLE_FILE
    if reference.head != ".lib":
        # ngspice reads an include's own section lines as it reads them in a
        # deck: a mode that reads .lib as an include drops every card of the
        # file, and any other stops on the line (measured on ngspice-42).
        if sections is None:
            return missing
        named = _sections_named(sections)
        if not named:
            return WHOLE_FILE
        mode = reader.mode or ""
        fix = f"Read one section with {_section_card(reference, named, mode, file)}"
        if reads_lib_as_includes(mode):
            return LibraryRead(
                unread=(
                    f"ngspice in mode {mode!r} reads the section line of {reference.raw_path} "
                    f"(.lib {named[0]}) as an include of a file that does not exist, so it "
                    f"drops every card of the file: {AFTER_A_MISSING_INCLUDE}. "
                    f"{fix}"
                ),
                rule_id="lib-sections-dropped-ngspice",
            )
        return LibraryRead(
            unread=(
                f"ngspice in mode {mode!r} stops on the section line of {reference.raw_path} "
                f"(.lib {named[0]}: \"unimplemented dot command '.lib'\"). {fix}"
            ),
            rule_id="lib-without-section-ngspice",
        )
    # ngspice. What a named section, or a .lib in a mode that does not read
    # .lib as an include, brings in does not depend on what the file holds.
    mode = reader.mode or ""
    if reference.section is not None:
        if reads_lib_as_includes(mode):
            return LibraryRead(
                unread=(
                    f"ngspice in mode {mode!r} reads .lib {_path_on_card(reference)} "
                    f"{reference.section} as two plain includes: it finds no file "
                    f"{reference.section!r} and reads none of the library's cards: "
                    f"{AFTER_A_MISSING_INCLUDE}"
                ),
                rule_id="lib-section-ngspice",
            )
        if rejects_lib(mode):
            return LibraryRead(
                unread=f"ngspice in mode {mode!r} (s3) does not read .lib at all",
                rule_id="lib-section-ngspice",
            )
        if sections is None:
            return missing
        return LibraryRead(selected=reference.section, outside=False)
    if not reads_lib_as_includes(mode):
        named = _sections_named(sections or ())
        fix = (
            f"Name the section to read: {_section_card(reference, named, mode, file)}"
            if named
            else f"Use .include {_path_on_card(reference)} for a file with no sections"
            if sections is not None
            else f"Name the section to read (.lib {_path_on_card(reference)} <section>), or use "
            ".include for a file with no sections"
        )
        return LibraryRead(
            unread=(
                f"ngspice in mode {mode!r} stops on a .lib card that names no section "
                f"(\"unimplemented dot command '.lib'\"). {fix}"
            ),
            rule_id="lib-without-section-ngspice",
        )
    if sections is None:
        return missing
    named = _sections_named(sections)
    if not named:
        return WHOLE_FILE
    return LibraryRead(
        unread=(
            f"ngspice in mode {mode!r} reads .lib {_path_on_card(reference)} as an include, "
            f"and the file's own section line (.lib {named[0]}) as an include of a "
            f"file that does not exist, so it drops every card of the file: "
            f"{AFTER_A_MISSING_INCLUDE}. Name the section: "
            f"{_section_card(reference, named, mode, file)}"
        ),
        rule_id="lib-sections-dropped-ngspice",
    )


def _sections_named(sections: Sequence[str | None]) -> list[str]:
    """The sections a file declares, each once, in alphabetical order."""
    return sorted({owner for owner in sections if owner is not None}, key=str.casefold)


def _section_card(
    reference: IncludeReference, named: Sequence[str], mode: str, file: Path | None
) -> str:
    """The card that reads the first section of ``named`` from the file of
    ``reference``, ready to write in the deck, with every section it could
    name, and what else has to change for it to be read: the mode when ngspice
    in ``mode`` reads no section, and what ngspice-42 does not read on a card
    that names a section, a path with a space, quoted or not, and a path
    relative to an included file (``tests/test_finding_places.py``)."""
    path, needs = _path_on_card(reference), []
    full = os.path.normpath(file or reference.source.parent / reference.raw_path)
    # As ngspice gets it: a staged card names the staged copy, and ``file`` is
    # then the file it copies.
    given = reference.raw_path if os.path.isabs(reference.raw_path) else full
    if drops_lib_sections(mode):
        needs.append(
            'in a mode that reads sections (set [simulator] ngbehavior = "hsa" in '
            "ltspice-mcp.toml and restart the server, which reads it only when it starts)"
        )
    if reference.nested:
        path = f'"{full}"'
        needs.append(
            "written in the deck in place of this card, since ngspice-42 looks for a library "
            "with a section in the folder it was started in, then in the deck's, and not in "
            "the included file's"
        )
    if any(char.isspace() for char in given):
        needs.append(
            "once no folder or file on the full path of the library, the deck or the server's "
            "working folder has a space in its name, since ngspice-42 stops on one in a .lib "
            "card that names a section"
        )
    return ", ".join([f".lib {path} {named[0]} (sections: {', '.join(named)})", *needs])


def _no_file(reference: IncludeReference, reader: LibraryReader, located: Located | None) -> str:
    """Why a reference to a file that was not found reads nothing: the
    lookup's own text (``Located.unread``) when there was one."""
    if reader.family == "ltspice" and reference.first_word is not None:
        return (
            "LTspice has no library sections: it reads the rest of the line, "
            f"{reference.raw_path!r}, as one file name, and no such file exists; "
            f"{reference.first_word!r} alone names a file"
            + (
                f" ({reference.first_word_file}). "
                if reference.first_word_file is not None
                else ", though which file LTspice would read for it is not known. "
            )
            + "Include the file the "
            "section's models are in, or a copy holding only that section"
        )
    if located is not None and located.unread is not None:
        return located.unread
    return f"no file {reference.raw_path!r} exists"


def _missing_rule(reference: IncludeReference, reader: LibraryReader) -> str | None:
    if (
        reader.family == "ltspice"
        and reference.head == ".lib"
        and any(char.isspace() for char in reference.raw_path)
    ):
        return "lib-section-ltspice"
    return None


def _closed_sections(cards: Sequence[SpiceCard], family: str | None) -> set[int]:
    """The ``id`` of each ``.lib`` card of ``family`` of one name that an ``.endl`` closes:
    the last one open of the name the ``.endl`` gives, or of any name when it
    gives none."""
    closed: set[int] = set()
    opened: list[tuple[str, int]] = []
    for card in cards:
        head = directive_head(card)
        opens = include_head(head, family) == ".lib"
        if not opens and head != ".endl":
            continue
        try:
            tokens = tokenize_body(card.body)
        except SpiceLexError:
            continue  # refused by its line where it is read
        names = [
            unquote(token.text).casefold()
            for token in tokens[1:]
            if token.kind != TokenKind.COMMENT_TRAIL
        ]
        if opens:
            if len(names) == 1:
                opened.append((names[0], id(card)))
            continue
        for at in reversed(range(len(opened))):
            if not names or opened[at][0] == names[0]:
                closed.add(opened[at][1])
                del opened[at:]
                break
    return closed


def read_in_another_mode(reference: IncludeReference, reader: LibraryReader) -> str | None:
    """Why the content of the file ``reference`` names is not checked as the
    run reads it, or None when it is: an ``.incpslt`` card on ngspice.

    ngspice-47 reads that file, and each file it includes, with the ``ps`` and
    ``lt`` flags set whatever the run's mode, and ngspice-42 in the run's mode
    like any include (measured: ``tests/test_staged_card_names.py``). Every
    reader here reads it in the run's mode, which is not the same reading
    where that mode lacks either flag.
    """
    if reader.family != "ngspice" or not directive_head(reference.card).startswith(".incpslt"):
        return None
    if compat_flags(reader.mode) >= {"ps", "lt"}:
        return None
    return (
        f"the content of {reference.raw_path} was not checked as ngspice reads it: ngspice-47 "
        "reads a file named by .incpslt, and each file that one includes, in its PSPICE and "
        f"LTspice modes (ps and lt), and ngspice-42 in the run's mode {reader.mode or ''!r}, "
        "which is how the server read it"
    )


def looks_like_section_declaration(
    raw_path: str,
    source: Path,
    depth: int = 0,
    *,
    closed: bool = False,
    exists: Callable[[Path], bool] | None = None,
    reader: LibraryReader | None = None,
) -> bool:
    """True when a single-token ``.lib X`` declares a section rather than
    naming a file to include.

    Library-context test, in order of authority: any file reached by following
    a reference is one (that is how a sectioned library is entered), and at the
    top level the name has to look like a library. Matching ``.lib`` anywhere
    in the suffixes — not just the last one — is what admits the near-universal
    PDK naming ``<pdk>.lib.spice`` (sky130, gf180); keying on the final suffix
    alone read every corner declaration inside them as a missing file.

    Public because it is the *only* answer to this question: a second one
    written elsewhere can disagree, and then one caller reads a file the other
    reads as a section.

    ``closed`` says that an ``.endl`` closes the card (``_closed_sections``).
    It then opens a section whatever file of that name there is, except for
    LTspice, which has no sections and reads the name as a file's. ngspice-42
    and ngspice-47 read the section past such a file, and in a mode that reads
    ``.lib`` as an include run nothing with or without one (measured).

    ``exists`` may supply captured existence facts for immutable readers.
    Omitting it retains the live filesystem classification used by staging.
    ``reader`` decides whether the name of a card not closed names a file
    (``locate_reference``), by default looking beside ``source`` only.
    """
    reader = reader or UNDECIDED_READER
    if depth == 0 and not any(suffix.casefold() in {".lib", ".sub"} for suffix in source.suffixes):
        return False
    if any(char in raw_path for char in ("/", "\\", ".")):
        return False
    if closed and reader.family != "ltspice":
        return True
    return not locate_reference(
        source, raw_path, reader, head=".lib", exists=exists
    ).names_a_file


def unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _render_path(path: str, quoted: bool) -> str:
    """A path as a card names it: in quotes when it was, or when it holds a space."""
    return f'"{path}"' if quoted or any(char.isspace() for char in path) else path


def _unquoted_words(reference: IncludeReference) -> bool:
    """Whether the path of ``reference`` is more than one word, unquoted."""
    return reference.token.kind != TokenKind.QUOTED and any(
        char.isspace() for char in reference.raw_path
    )


def _needs_quotes(path: str) -> bool:
    """Whether ``path`` out of quotes is read as anything but the one word it
    is: a ``;`` starts a comment, a comma or a bracket ends the word."""
    try:
        (token,) = tokenize_body(path)
    except (SpiceLexError, ValueError):
        return True
    return token.kind != TokenKind.BARE or token.text != path


def _render_absolute(path: Path, windows_paths: bool) -> str:
    """The full path of ``path`` as the simulator opens it: the platform's own
    spelling, as the netlister writes it, or for a Windows simulator driven
    from WSL (``windows_paths``) the Windows one."""
    return wsl.to_windows_path(path) if windows_paths else str(path)


def _write_card_path(
    reference: IncludeReference,
    file: Path,
    *,
    copied: bool,
    holder: Path,
    dialect: str | None,
    windows_paths: bool,
) -> PathRewrite | None:
    """Make the card of ``reference`` in the staged copy ``holder`` name
    ``file``: a staged copy (``copied``) or a file read in place. The one
    place that decides what an include or library card of a staged copy says;
    None when the card already says it.

    The card gets the full path, except on an LTspice card in an included
    file that names a copy.
    """
    if dialect == "ltspice" and reference.nested and copied:
        # LTspice reads a relative name on such a card from the card's own
        # folder first, on both builds (recorded: nested/nested_lib_inc,
        # nfolder/nested_folder_inc, nested_sub/nested_sub_lib_inc), and the
        # copies keep their places relative to each other. No recording has a
        # full path on such a card, so none is written.
        expected = (holder.parent / _portable_relative(reference.raw_path)).resolve()
        if (
            not is_absolute_reference(reference.raw_path)
            and expected == file.resolve()
            # An LTspice path of more than one word is written in quotes, so
            # every reader of the staged copy reads one path
            # (``scan_include_references``).
            and not _unquoted_words(reference)
        ):
            return None
        relative = Path(os.path.relpath(file, holder.parent)).as_posix()
        return _replace_reference(reference, relative, quoted=False, copied=True)
    # The deck runs from a copy in the output folder, away from the files it
    # names. In an included file, ngspice looks for a relative name in the
    # folder it was started in before any other (ngspice-42 and ngspice-47),
    # which the server does not choose; how QSPICE and Xyce look one up is not
    # known. A full path is one file to each of them.
    path = _render_absolute(file, windows_paths)
    quoted = dialect != "ltspice" and _needs_quotes(path)
    return _replace_reference(reference, path, quoted=quoted, copied=copied)


def _write_known_heads(cards: list[SpiceCard], family: str | None) -> bool:
    """Spell each include and library card of a staged copy, and each card that
    opens a library section, as every reader of the copy knows it: ngspice
    takes ``.incl`` for ``.include`` (``spice_lex.include_head``), and those
    readers are not told the simulator. A head that does more than read the
    file stays. Returns whether any card changed."""
    changed = False
    for card in cards:
        written = directive_head(card) if card.kind == "directive" else ""
        head = include_head(written, family)
        if (
            head is not None
            and written not in INCLUDE_HEADS
            and not written.startswith(KEPT_INCLUDE_HEADS)
        ):
            card.replace_span(0, len(written), head)
            changed = True
    return changed


def _replace_reference(
    reference: IncludeReference, path: str, *, quoted: bool, copied: bool
) -> PathRewrite:
    """Name ``path`` on the card of ``reference`` (:func:`_replace_path`), in
    quotes when ``quoted`` or when it holds a space."""
    return _replace_path(
        reference.card,
        reference.token.body_offset,
        reference.token.body_end,
        _render_path(path, quoted),
        copied=copied,
    )


def _replace_path(
    card: SpiceCard, start: int, end: int, rendered: str, *, copied: bool
) -> PathRewrite:
    """Write ``rendered`` over the path at ``card.body[start:end]`` of a card
    being staged, and say what was replaced: the one writer of a path on a
    staged copy, so a finding can quote the card as its source spells it."""
    written = card.body[start:end]
    card.replace_span(start, end, rendered)
    return PathRewrite(card.line_start, written, rendered, copied)


def _path_on_card(reference: IncludeReference) -> str:
    """The path of ``reference`` as a card has to spell it to name the file:
    in quotes when the card quotes it, or when it holds a space."""
    return _render_path(reference.raw_path, reference.token.kind == TokenKind.QUOTED)


def is_absolute_reference(raw_path: str) -> bool:
    """Return whether a SPICE file reference is POSIX, drive, or UNC absolute."""
    return (
        Path(raw_path).is_absolute()
        or _WINDOWS_DRIVE_RE.match(raw_path) is not None
        or raw_path.startswith("\\\\")
    )


def _portable_relative(raw_path: str) -> Path:
    return Path(raw_path.replace("\\", "/"))


def _join_reference(parent: Path, raw_path: str) -> Path:
    """A SPICE file reference — POSIX, Windows drive (via ``/mnt`` on WSL), or
    UNC — joined to ``parent``: the place a name is when it is read from that
    folder. Private: a reader asks ``locate_reference`` (a file the user
    wrote) or ``staged_reference_target`` (a staged copy)."""
    if wsl.is_wsl():  # the mount spellings are WSL interop, never the general path
        if _WINDOWS_DRIVE_RE.match(raw_path):
            windows = PureWindowsPath(raw_path)
            drive = windows.drive.rstrip(":").lower()
            return Path("/mnt") / drive / Path(*windows.parts[1:])
        if raw_path.startswith("\\\\"):
            windows = PureWindowsPath(raw_path)
            host, _, distribution = windows.drive[2:].casefold().partition("\\")
            own = os.environ.get("WSL_DISTRO_NAME", distribution).casefold()
            if host in ("wsl.localhost", "wsl$") and distribution == own:
                # A file of this distribution, as ``wslpath`` spells it for a
                # Windows simulator (``_render_absolute``).
                return Path("/") / Path(*windows.parts[1:])
            return Path("/") / Path(*windows.parts)
    normalized = _portable_relative(raw_path)
    return normalized if normalized.is_absolute() else parent / normalized


def staged_reference_target(card_file: Path, raw_path: str) -> Path:
    """The staged copy a reference on a staged copy ``card_file`` names.

    Staging lays every copy out so that the name joined to the folder of the
    copy holding the card finds it (absolute, or for an LTspice card in an
    included file relative: ``_write_card_path``), so this is that join and
    nothing else. It never
    searches a library, unlike ``locate_reference``, which answers for a file
    the user wrote: a staged copy that was lost is missing, never replaced by
    a library file of the same name, which would change what a recorded job
    reads without a word.
    """
    return _join_reference(card_file.parent, raw_path)


def is_bare_name(raw_path: str) -> bool:
    """A name with no folder: no ``/`` or ``\\``, and not absolute."""
    return not any(char in raw_path for char in "/\\") and not is_absolute_reference(raw_path)


@dataclass(frozen=True)
class Place:
    """One kind of folder an LTspice build may search for a name.

    ``card`` is the folder of the file holding the card; ``deck`` the deck's
    folder, for a card in an included file elsewhere; ``library`` the folder
    ``folder`` under the build's library root (``""`` for the root itself),
    with its subfolders when ``subfolders``; ``search_path`` the folders of
    LTspice's ``LibrarySearchPath`` setting.
    """

    kind: Literal["card", "deck", "library", "search_path"]
    folder: str = ""
    subfolders: bool = False

    @property
    def users(self) -> bool:
        """A folder of the user's: the card's or the deck's."""
        return self.kind in ("card", "deck")

    def describe(self) -> str:
        if self.kind == "card":
            return "the folder of the file holding the card"
        if self.kind == "deck":
            return "the deck's folder"
        if self.kind == "search_path":
            return "the Library Search Path setting's folders"
        where = f"lib/{self.folder}" if self.folder else "lib"
        return f"{where} and its subfolders" if self.subfolders else where


Pair = tuple[Place, Place]


@dataclass(frozen=True)
class BareNameSearch:
    """Where one LTspice build looks for a name on one card head, and how it
    matches it.

    ``order`` is the order in which the lookup takes a file: the first place
    that holds the name gives it. ``recorded`` are the pairs of places
    (earlier, later) whose order a recording of the build shows. A name found
    in two places whose pair is not recorded, or in two folders of one place,
    is refused, since which one the build reads is not known: an order is
    never inferred by chaining two recorded pairs. ``library_first`` are the
    pairs (a library or search-path place, a place of the user's) that a
    recording shows the build reading the other way round: the lookup never
    follows that, and refuses a name found in both. ``unconfirmed`` are
    places of the order that no recording shows the build reading a file
    from: a name found there is looked for, so that it is never passed over
    silently, but never taken; it is refused, naming the file.
    ``not_recorded`` are places the build may search that no recording
    shows, which the lookup does not search and names in
    ``Located.not_searched``. ``ignore_case`` matches a name in any letter
    case. ``nested`` is the search for a card in an included file in another
    folder than the deck's, whose recordings are fewer; None when it is this
    one.
    """

    order: tuple[Place, ...]
    recorded: frozenset[Pair] = frozenset()
    library_first: frozenset[Pair] = frozenset()
    unconfirmed: tuple[Place, ...] = ()
    not_recorded: tuple[Place, ...] = ()
    ignore_case: bool = False
    nested: BareNameSearch | None = None

    def __post_init__(self) -> None:
        kinds = [place.kind for place in self.order]
        users = [i for i, place in enumerate(self.order) if place.users]
        if (
            not kinds
            or kinds[0] != "card"
            or any(not place.users for place in self.order[: users[-1]])
        ):
            raise ValueError(
                "a file beside its card, or beside the deck, is searched before any library"
            )
        for earlier, later in self.recorded:
            if self.order.index(earlier) >= self.order.index(later):
                raise ValueError(f"recorded pair out of order: {earlier}, {later}")
        for outside, users_place in self.library_first:
            if outside.users or not users_place.users:
                raise ValueError("library_first pairs a library place with a place of the user's")
        if not set(self.unconfirmed) <= set(self.order):
            raise ValueError("an unconfirmed place is a place of the order")


_CARD = Place("card")
_DECK = Place("deck")
_SEARCH_PATH = Place("search_path")
_CMP = Place("library", "cmp")
_SUB = Place("library", "sub")

_LIB_ROOT = Place("library")
_SUB_BELOW = Place("library", "sub", subfolders=True)

#: Where each recorded LTspice build looks for a bare name, by card head
#: (``.lib``, ``.include``). ``None``, or a head missing, is "not recorded":
#: the lookup then searches beside the card file only and says that the
#: build's library was not searched. Each entry is filled only from a
#: recording of that build and head (``deck-library-names`` in
#: ``tests/fixtures/ltspice_recorded/inputs/cases.toml``); the names in the
#: comments are its cases. A pair of places is recorded only where one case
#: had the name in both. No case shows a build reading a file beside the deck
#: for a card in an included file elsewhere except XVII on .include, and no
#: case has a name in two Library Search Path folders.
BARE_NAME_SEARCH: dict[str, Mapping[str, BareNameSearch] | None] = {
    "LTspice 26": {
        # Each case lists the files LTspice 26 loaded. Found in lib/cmp
        # (shipped_cmp_lib, probe/probe_b), lib/sub (shipped_sub_lib,
        # probe/probe_a_lib) and the Library Search Path folders
        # (sp/searchpath_only); beside the card before lib/sub
        # (beside/beside_sub), lib/cmp before lib/sub (probe/probe_c), the
        # search path before lib/sub (probe/probe_h); in any letter case
        # (case_sub, probe/probe_i); not lib itself (probe/probe_e) or a
        # subfolder of lib/sub (probe/probe_d).
        ".lib": BareNameSearch(
            order=(_CARD, _DECK, _SEARCH_PATH, _CMP, _SUB),
            recorded=frozenset({(_CARD, _SUB), (_SEARCH_PATH, _SUB), (_CMP, _SUB)}),
            unconfirmed=(_DECK,),
            ignore_case=True,
            # For a card in an included file, lib/cmp only (probe/probe_f,
            # a file in lib/sub naming one in lib/cmp).
            nested=BareNameSearch(
                order=(_CARD, _DECK, _SEARCH_PATH, _CMP, _SUB),
                unconfirmed=(_DECK, _SEARCH_PATH, _SUB),
                ignore_case=True,
            ),
        ),
        # Found in lib/cmp (shipped_cmp_include), lib/sub
        # (shipped_sub_include, probe/probe_a_include) and the Library Search
        # Path folders (sp/searchpath_cmp); beside the card before lib/cmp
        # (beside/beside_cmp) and the search path (sp/searchpath_cmp_beside),
        # the search path before lib/cmp (sp/searchpath_cmp), the included
        # file's folder before the deck's and lib/cmp (nested/nested_lib_both);
        # in any letter case (case_cmp). nested/nested_lib_deck shows LTspice
        # 26 reading lib/cmp ahead of the file beside the deck: the lookup does
        # not follow that over a file of the user's, and refuses a name found
        # in both (library_first). Whether lib itself and the subfolders of
        # lib/sub are searched is recorded on .lib only.
        ".include": BareNameSearch(
            order=(_CARD, _DECK, _SEARCH_PATH, _CMP, _SUB),
            recorded=frozenset(
                {(_CARD, _DECK), (_CARD, _SEARCH_PATH), (_CARD, _CMP), (_SEARCH_PATH, _CMP)}
            ),
            library_first=frozenset({(_CMP, _DECK)}),
            unconfirmed=(_DECK,),
            not_recorded=(_LIB_ROOT, _SUB_BELOW),
            ignore_case=True,
            # For a card in an included file: its folder before the deck's
            # and lib/cmp, lib/cmp ahead of the deck's folder
            # (nested/nested_lib*); no case reads lib/sub or the search path.
            nested=BareNameSearch(
                order=(_CARD, _DECK, _SEARCH_PATH, _CMP, _SUB),
                recorded=frozenset({(_CARD, _DECK), (_CARD, _CMP)}),
                library_first=frozenset({(_CMP, _DECK)}),
                unconfirmed=(_DECK, _SEARCH_PATH, _SUB),
                not_recorded=(_LIB_ROOT, _SUB_BELOW),
                ignore_case=True,
            ),
        ),
    },
    "LTspice XVII": {
        # Read from the raw of each case, whose measured value differs for
        # each candidate file. Found in lib/cmp (shipped_cmp_lib,
        # probe/probe_b), lib/sub (shipped_sub_lib, probe/probe_a_lib) and the
        # Library Search Path folders (sp/searchpath_only); lib/cmp before
        # lib/sub (probe/probe_c), lib/sub before the search path
        # (probe/probe_h), in any letter case (case_sub, probe/probe_i); not
        # lib itself or a subfolder of lib/sub (probe/probe_e, probe/probe_d).
        # beside/beside_sub shows XVII reading lib/sub ahead of the file
        # beside the deck: the lookup does not follow that over a file of the
        # user's, and refuses a name found in both (library_first).
        ".lib": BareNameSearch(
            order=(_CARD, _DECK, _CMP, _SUB, _SEARCH_PATH),
            recorded=frozenset({(_CMP, _SUB), (_SUB, _SEARCH_PATH)}),
            library_first=frozenset({(_SUB, _CARD)}),
            unconfirmed=(_DECK,),
            ignore_case=True,
            # For a card in an included file, lib/cmp only (probe/probe_f).
            nested=BareNameSearch(
                order=(_CARD, _DECK, _CMP, _SUB, _SEARCH_PATH),
                unconfirmed=(_DECK, _SUB, _SEARCH_PATH),
                ignore_case=True,
            ),
        ),
        # Never lib/cmp (shipped_cmp_include, case_cmp, nested/nested_lib).
        # Found in lib/sub (shipped_sub_include, probe/probe_a_include), the
        # Library Search Path folders (sp/searchpath_cmp) and, for a card in
        # an included file, the deck's folder (nested/nested_lib_deck); the
        # file beside the card before the search path
        # (sp/searchpath_cmp_beside) and before the deck's folder
        # (nested/nested_lib_both). Whether lib itself and the subfolders of
        # lib/sub are searched, and the letter case, are recorded on .lib only.
        ".include": BareNameSearch(
            order=(_CARD, _DECK, _SUB, _SEARCH_PATH),
            recorded=frozenset({(_CARD, _DECK), (_CARD, _SEARCH_PATH)}),
            not_recorded=(_LIB_ROOT, _SUB_BELOW),
            # For a card in an included file: its folder, then the deck's
            # (nested/nested_lib_*); no case reads lib/sub or the search path.
            nested=BareNameSearch(
                order=(_CARD, _DECK, _SUB, _SEARCH_PATH),
                recorded=frozenset({(_CARD, _DECK)}),
                unconfirmed=(_SUB, _SEARCH_PATH),
                not_recorded=(_LIB_ROOT, _SUB_BELOW),
            ),
        ),
    },
}

#: Where each recorded LTspice build looks for a name with a folder
#: (``sub/x.lib``), by card head. Neither build reads one from its library
#: (``folder_sub`` on .lib, ``folder_cmp`` on .include). For a card in an
#: included file elsewhere, on .include, LTspice 26 reads it from the
#: included file's folder only (``nfolder/nested_folder_deck`` fails,
#: ``nfolder/nested_folder_inc`` does not), and LTspice XVII from that
#: folder, then the deck's (``nfolder/nested_folder_deck``,
#: ``nfolder/nested_folder_both``); on .lib, whether either build reads the
#: deck's folder is not recorded.
FOLDER_NAME_SEARCH: dict[str, Mapping[str, BareNameSearch] | None] = {
    "LTspice 26": {
        ".lib": BareNameSearch((_CARD, _DECK), unconfirmed=(_DECK,)),
        ".include": BareNameSearch((_CARD,)),
    },
    "LTspice XVII": {
        ".lib": BareNameSearch((_CARD, _DECK), unconfirmed=(_DECK,)),
        ".include": BareNameSearch((_CARD, _DECK), recorded=frozenset({(_CARD, _DECK)})),
    },
}

#: ``locate_reference``'s ``search`` when the recorded entry is wanted.
RECORDED_SEARCH: Final = "recorded"


@dataclass(frozen=True)
class Located:
    """Which file a card of a deck the user wrote names (``locate_reference``).

    ``path`` is the file read, None when none is. ``first`` is the name
    joined to the folder of the card file, the path a reader names when none
    is found. ``looked`` are the folders searched, in order, up to the one
    that held it. ``from_library`` is the library root when the file came
    from it, ``from_search_path`` the Library Search Path folder.
    ``not_searched`` are the places LTspice may search that the server did
    not, each a sentence; ``others`` the files of the same name found later,
    not read; ``refused`` why no file is taken although one may be, with the
    ways on. ``searched_by`` names the build whose recorded order was
    searched.
    """

    raw_path: str
    path: Path | None
    first: Path
    looked: tuple[Path, ...] = ()
    from_library: Path | None = None
    from_search_path: Path | None = None
    not_searched: tuple[str, ...] = ()
    others: tuple[Path, ...] = ()
    refused: str | None = None
    #: For a name refused because the build reads its library's file ahead of
    #: the user's (``BareNameSearch.library_first``), the file it reads.
    build_reads: Path | None = None
    #: Whether the simulator may search folders of its own for the name when
    #: it runs: LTspice, for a bare name.
    simulator_searches: bool = False
    searched_by: str | None = None
    #: Whether the simulator reads the names in the file from the folder of
    #: ``path`` as the card gives it, also where that is a link: ngspice.
    by_link: bool = False

    @property
    def card_file(self) -> Path | None:
        """The file read, by the path that the names on its own cards are read
        from: what every reader passes as the ``card_file`` of the next lookup.
        None when no file is read.

        For ngspice, which joins a name to the folder of the file as the card
        named it (measured on ngspice-42 and ngspice-47), a link stays the
        link. For any other simulator it is the link's target, whose folder
        staging has always read from; no recording shows theirs. Any other
        file is its resolved path, so one file has one path."""
        if self.path is None:
            return None
        resolved = resolve_existing(self.path)
        if resolved is None or not (self.by_link and self.path.is_symlink()):
            return resolved
        return self.path.parent.resolve() / self.path.name

    @property
    def names_a_file(self) -> bool:
        """A file of the name was found, whether or not it is taken."""
        return self.path is not None or self.refused is not None

    @property
    def unread(self) -> str | None:
        """Why no file is read, with where the server looked and how to fix
        the request: the one text every reader of a missing file gives."""
        if self.path is not None:
            return None
        if self.refused is not None:
            return self.refused
        where = _folders(self.looked)
        if is_absolute_reference(self.raw_path):
            text = f"no file {self.first} exists"
        elif self.searched_by is not None and (self.simulator_searches or len(self.looked) > 1):
            text = (
                f"no file {self.raw_path!r} is in the folders {self.searched_by} reads it "
                f"from ({where})"
            )
        elif self.simulator_searches:
            text = f"no file {self.raw_path!r} is beside it ({where})"
        elif len(self.looked) > 1:
            return (
                f"no file {self.raw_path!r} exists in the folder of the file that holds the "
                f"card or in the deck's ({where}). Put the file in one of them, or name it by "
                "its full path"
            )
        elif not is_bare_name(self.raw_path):
            # The name's own folder is read from the card's file's folder.
            text = (
                f"no file {self.first} exists: {self.raw_path!r} is read from {where}, "
                "the folder of the file that holds the card"
            )
        else:
            text = (
                f"no file {self.raw_path!r} exists in {where}, the folder of the file that "
                "holds the card, which is the only folder the server looked in"
            )
        if self.not_searched:
            text += f". Not searched: {'; '.join(self.not_searched)}"
        return text + (
            ". Correct the path on the card"
            if is_absolute_reference(self.raw_path)
            else ". Put the file there, or name it by its full path"
        )


def _folders(folders: Sequence[Path]) -> str:
    return ", ".join(str(folder) for folder in folders)


def _library_sentence(reader: LibraryReader, *, bare: bool, head: str) -> str | None:
    """Why LTspice's library was not searched for a name, or None when it
    was or plays no part."""
    library = reader.library
    if library is None:
        return "LTspice's library, which was not looked up for this reading"
    if library.root is None:
        if len(library.unplaced) > 1:
            return (
                "LTspice's library: which LTspice this executable is was not established, "
                f"and {len(library.unplaced)} libraries were found ({_folders(library.unplaced)}); "
                "a named executable ([simulator.executables]) whose build the server can "
                "read decides which one"
            )
        return (
            "LTspice's library: no LTspice library was found for this executable, "
            "so it was not searched"
        )
    build = library.build or "this LTspice"
    what = "a bare name" if bare else "a name with a folder"
    sentence = (
        f"{build}'s library ({library.root}): where {build} looks for {what} on {head} "
        "is not recorded"
    )
    if library.unplaced:
        sentence += ", and which build the executable is was not established"
    return sentence


def _search_path_sentence(reader: LibraryReader) -> str | None:
    """Why LTspice's Library Search Path setting was not searched, or None
    when it was or plays no part."""
    search_path = reader.search_path
    if search_path is None:
        return None
    if not search_path.readable:
        where = f" ({search_path.ini})" if search_path.ini is not None else ""
        return f"LTspice's Library Search Path setting, which the server could not read{where}"
    if not search_path.in_force:
        return None
    unreachable = [entry for entry in search_path.folders or () if _search_folder(entry) is None]
    if search_path.folders is None or unreachable:
        return f"LTspice's Library Search Path setting ({search_path.value})" + (
            f", whose folder {', '.join(unreachable)} the server cannot reach"
            if search_path.folders is not None
            else ""
        )
    return None


def _search_folder(entry: str) -> Path | None:
    """A folder of the Library Search Path setting as the server reaches it
    (on WSL through ``/mnt``), or None for one it cannot: a relative folder,
    whose base is not recorded, or a drive path off Windows and WSL."""
    folder = _join_reference(Path(), entry)
    return folder if folder.is_absolute() else None


class FileFacts:
    """What a reading asks the file system: whether a path exists, and which
    names a folder holds. Passed as the ``exists`` probe of a lookup
    (``locate_reference``), it answers both from one record: read from disk
    once each, or, made by ``replay``, only from what an earlier reading
    recorded, so a replay answers as that reading did (``hierarchy``)."""

    def __init__(
        self,
        existence: Mapping[Path, bool] | None = None,
        listings: Mapping[Path, tuple[str, ...]] | None = None,
        *,
        live: bool = True,
    ) -> None:
        self.existence: dict[Path, bool] = dict(existence or {})
        self.listings: dict[Path, tuple[str, ...]] = dict(listings or {})
        self._live = live

    @classmethod
    def replay(
        cls, existence: Mapping[Path, bool], listings: Mapping[Path, tuple[str, ...]]
    ) -> FileFacts:
        """Facts that answer only what was recorded, raising ``KeyError`` for
        anything else."""
        return cls(existence, listings, live=False)

    def __call__(self, path: Path) -> bool:
        """Whether ``path`` is a file: a folder of the name is no file a card
        can read."""
        if path not in self.existence:
            if not self._live:
                raise KeyError(path)
            self.existence[path] = path.is_file()
        return self.existence[path]

    def entries(self, folder: Path) -> tuple[str, ...]:
        """The names of the files in ``folder``, sorted; none for a folder not
        read."""
        if folder not in self.listings:
            if not self._live:
                raise KeyError(folder)
            try:
                with os.scandir(folder) as found:
                    self.listings[folder] = tuple(
                        sorted(entry.name for entry in found if entry.is_file())
                    )
            except OSError:
                self.listings[folder] = ()
        return self.listings[folder]


def _matches(
    folder: Path, name: str, *, ignore_case: bool, exists: Callable[[Path], bool]
) -> list[Path]:
    """The files named ``name`` in ``folder``: by the file system's own
    matching, or, ignoring case, every entry whose name folds to it. Both are
    asked of ``exists`` when it is a ``FileFacts``, so a capture holds them."""
    if not ignore_case or not is_bare_name(name):
        candidate = _join_reference(folder, name)
        return [candidate] if exists(candidate) else []
    facts = exists if isinstance(exists, FileFacts) else FileFacts()
    return [
        folder / entry for entry in facts.entries(folder) if entry.casefold() == name.casefold()
    ]


def _place_folders(
    place: Place, card_dir: Path, deck: Path | None, reader: LibraryReader
) -> list[Path]:
    if place.kind == "card":
        return [card_dir]
    if place.kind == "deck":
        return [deck.parent] if deck is not None and deck.parent != card_dir else []
    if place.kind == "library":
        if reader.library is None or reader.library.root is None:
            return []
        top = reader.library.root / place.folder if place.folder else reader.library.root
        if not place.subfolders:
            return [top]
        found = [top]
        for walked, dirs, _files in os.walk(top):
            dirs.sort()
            found.extend(Path(walked) / name for name in dirs)
        return found
    search_path = reader.search_path
    if search_path is None or not search_path.in_force or search_path.folders is None:
        return []
    return [
        folder for entry in search_path.folders if (folder := _search_folder(entry)) is not None
    ]


def _ways_on(bare: bool) -> str:
    """How to go on from a refused name. Only a bare name can be passed to
    LTspice as written: a name with a folder is joined to the folder the
    server reads it from, so ``allow_live_includes`` does not help it."""
    if not bare:
        return "Name the file to read by its full path"
    return (
        "Name the file to read by its full path, or pass allow_live_includes: true to pass "
        "the card to LTspice as written"
    )


def _same(one: Path, other: Path) -> bool:
    return same_location(one.absolute(), other.absolute())


def _same_bytes(one: Path, other: Path) -> bool:
    """Whether two files hold the same bytes; not when one cannot be read."""
    try:
        return (
            one.stat().st_size == other.stat().st_size and one.read_bytes() == other.read_bytes()
        )
    except OSError:
        return False


def _names_a_file_relatively(file: Path) -> bool:
    """Whether an include or library card of the included ``file`` names a file
    by a relative path, which each folder the file is in may answer otherwise.
    A file with a card that cannot be read is refused where it is read, by the
    card's own reason, so it is not one here."""
    try:
        text, _encoding = decode_spice_bytes_with_encoding(file.read_bytes())
        references = scan_include_references(
            lex_for_edit(text, deck=False).read,
            file,
            family="ngspice",
            depth=1,
            exists=lambda _path: True,
        )
    except (OSError, ValueError):
        return False
    return any(not is_absolute_reference(reference.raw_path) for reference in references)


def _two_places_refused(
    name: str,
    head: str,
    build: str,
    taken: tuple[Place, Path],
    other: tuple[Place, Path],
    search: BareNameSearch,
    before_other: str | None = None,
) -> str:
    """Why a name found in two places is refused: the build reads a library
    file ahead of the user's (recorded, not followed), or the order of the
    two places, or of two folders of one place, is not recorded.
    ``before_other`` says why a place the build may search before the
    library file could not be searched, which leaves the file read open."""
    (place, path), (other_place, other_path) = taken, other
    if (other_place, place) in search.library_first and before_other is not None:
        return (
            f"{name!r} is in {place.describe()} ({path}) and in {other_place.describe()} "
            f"({other_path}); {build} reads the file in {other_place.describe()} ahead of "
            f"the other, but it may search a place before it that the server could not "
            f"search: {before_other}. So which file it reads is not known. "
            f"{_ways_on(is_bare_name(name))}"
        )
    if (other_place, place) in search.library_first:
        return (
            f"{name!r} is in {place.describe()} ({path}) and in {other_place.describe()} "
            f"({other_path}); {build} reads {other_path}, the file in "
            f"{other_place.describe()}, which the server does not follow over a file of "
            f"yours. {_ways_on(is_bare_name(name))}"
        )
    which = (
        f"the folders of {place.describe()}"
        if other_place == place
        else f"{place.describe()} and {other_place.describe()}"
    )
    return (
        f"{name!r} names more than one file ({path}, {other_path}), and the order in which "
        f"{build} searches {which} for a name on {head} is not recorded, so which one it "
        f"reads is not known. {_ways_on(is_bare_name(name))}"
    )


def locate_reference(
    card_file: Path,
    raw_path: str,
    reader: LibraryReader,
    *,
    head: str,
    deck: Path | None = None,
    exists: Callable[[Path], bool] | None = None,
    search: BareNameSearch | Literal["recorded"] | None = RECORDED_SEARCH,
) -> Located:
    """Which file the name ``raw_path`` on a ``head`` card (``.lib``,
    ``.include``) of ``card_file``, a file the user wrote, names for
    ``reader``: the one answer for every reader of such a file (staging, the
    lint, the hierarchy, the netlist comparison, instance targeting).

    ``card_file`` is the deck, or for a card in an included file the path the
    lookup that found that file gives (``Located.card_file``).

    An absolute name is that file. For ngspice, a name on a card in an
    included file is the one file of that name in the folder of ``card_file``
    or the deck's, and refused where each holds one, unless the two are equal
    and name no file relatively (``_beside_card_or_deck``). A name for QSPICE, Xyce or no simulator named
    is joined to the folder of ``card_file``. For LTspice, a name is looked for
    in the places the reader's build searches for a name on ``head``
    (``BARE_NAME_SEARCH`` for a bare name, ``search`` replacing that entry;
    ``FOLDER_NAME_SEARCH`` for a name with a folder), in its library
    (``reader.library``) and LTspice's search path (``reader.search_path``),
    beside ``card_file`` first. A name in two places whose order is not
    recorded, or that the build reads from its library ahead of a file of the
    user's, a library that could not be chosen and a search path that is in
    force but could not be read refuse the name (``Located.refused``). Where
    the build's search is not recorded, the name is joined to the folder of
    ``card_file`` and the reply says what was not searched. ``deck`` is the
    deck, for a card in an included file. ``exists`` may give captured
    existence facts.

    ``staged_reference_target`` answers for a staged copy instead, and never
    searches a library: a lost staged copy is not replaced by a library file.
    """
    exists = exists or Path.is_file
    card_dir = card_file.parent
    first = _join_reference(card_dir, raw_path)
    bare = is_bare_name(raw_path)
    if is_absolute_reference(raw_path):
        return Located(
            raw_path,
            first if exists(first) else None,
            first,
            (first.parent,),
            by_link=reader.family == "ngspice",
        )
    if reader.family == "ngspice":
        return _beside_card_or_deck(card_dir, raw_path, first, deck, reader, exists)
    if reader.family != "ltspice":
        return Located(raw_path, first if exists(first) else None, first, (card_dir,))
    library = reader.library
    build = library.build if library is not None else None
    if not bare or search == RECORDED_SEARCH:
        table = BARE_NAME_SEARCH if bare else FOLDER_NAME_SEARCH
        heads = table.get(build) if build is not None else None
        search = heads.get(head) if heads is not None else None
    if search is None or isinstance(search, str):
        found = exists(first)
        not_searched = (
            ()
            if found
            else tuple(
                sentence
                for sentence in (
                    _library_sentence(reader, bare=bare, head=head),
                    _search_path_sentence(reader) if bare else None,
                )
                if sentence is not None
            )
        )
        return Located(
            raw_path,
            first if found else None,
            first,
            (card_dir,),
            not_searched=not_searched,
            simulator_searches=bare,
        )
    return _search_places(card_file, raw_path, head, reader, deck, exists, search)


def _beside_card_or_deck(
    card_dir: Path,
    raw_path: str,
    first: Path,
    deck: Path | None,
    reader: LibraryReader,
    exists: Callable[[Path], bool],
) -> Located:
    """``locate_reference`` for an ngspice name.

    It does not follow ngspice's own search, which no caller can state for a
    run: ngspice looks in the folder it was started in first, then ngspice-42
    in the card's folder (``.include``) or the deck's (``.lib`` with a
    section), and ngspice-47 in the deck's, then the card's. A name is taken
    where those two folders leave one reading, whatever the build, and refused
    where they do not. Two files of the same bytes are one reading, and the
    one beside the card is taken, unless they name another file relatively:
    what that names may differ with the folder, so they are refused too, and
    what they name is not looked up.
    """
    folders = [
        card_dir,
        *(
            folder
            for folder in _place_folders(_DECK, card_dir, deck, reader)
            if not _same(folder, card_dir)
        ),
    ]
    found: list[Path] = []
    for folder in folders:
        file = _join_reference(folder, raw_path)
        if exists(file) and not any(_same(file, seen) for seen in found):
            found.append(file)
    equal = len(found) > 1 and _same_bytes(found[0], found[1])
    if equal and not _names_a_file_relatively(found[0]):
        del found[1:]
    refused = (
        f"{raw_path!r} names two files, {found[0]} and {found[1]}. "
        + (
            "They are equal, but each names another file relatively, which may be a "
            "different one in each folder. "
            if equal
            else ""
        )
        + "Which one ngspice reads "
        "for a card in an included file depends on its version and on the folder it is "
        "started in. Name the file by its full path, or rename one of them"
        if len(found) > 1
        else None
    )
    return Located(
        raw_path,
        found[0] if len(found) == 1 else None,
        first,
        tuple(folders),
        refused=refused,
        by_link=True,
    )


def _search_places(
    card_file: Path,
    raw_path: str,
    head: str,
    reader: LibraryReader,
    deck: Path | None,
    exists: Callable[[Path], bool],
    search: BareNameSearch,
) -> Located:
    """``locate_reference`` for an LTspice name, by ``search``."""
    card_dir = card_file.parent
    first = _join_reference(card_dir, raw_path)
    bare = is_bare_name(raw_path)
    library = reader.library
    build = (library.build if library is not None else None) or "this LTspice"
    nested = deck is not None and deck.parent != card_dir
    if nested and search.nested is not None:
        search = search.nested
    order = list(search.order)
    if bare and _SEARCH_PATH not in order:
        # An order given without the search path: it might come before the
        # library, so a name the library would give is refused while the
        # setting is in force (``SearchPath.in_force``); the places of the
        # user's come before it, as before every library place.
        at = next((i for i, place in enumerate(order) if place.kind == "library"), len(order))
        order.insert(at, _SEARCH_PATH)
        search = replace(
            search,
            order=tuple(order),
            recorded=search.recorded | {(place, _SEARCH_PATH) for place in order[:at]},
        )
    looked: list[Path] = []
    not_searched: list[str] = [
        f"{place.describe()}{', for a card in an included file' if place.kind == 'deck' else ''}"
        f": whether {build} searches it for a name on {head} is not recorded"
        for place in search.not_recorded
        if place.kind != "deck" or nested
    ]
    # (place, file), in the order found; one file found from two places is
    # the one hit (a library file naming a file in its own folder).
    hits: list[tuple[Place, Path]] = []
    # The places that could not be searched, each with why: one the build may
    # search before the file found leaves the answer open.
    blocked: list[tuple[Place, str]] = []
    for place in order:
        if place.kind == "search_path":
            sentence = _search_path_sentence(reader)
            if sentence is not None:
                not_searched.append(sentence)
                if reader.search_path is not None and reader.search_path.in_force:
                    blocked.append((place, sentence))
        elif place.kind == "library" and (library is None or library.root is None):
            sentence = _library_sentence(reader, bare=bare, head=head)
            if sentence is not None and sentence not in not_searched:
                not_searched.append(sentence)
            if sentence is not None and library is not None and len(library.unplaced) > 1:
                blocked.append((place, sentence))
            continue
        for folder in _place_folders(place, card_dir, deck, reader):
            if not hits:
                looked.append(folder)
            found = _matches(folder, raw_path, ignore_case=search.ignore_case, exists=exists)
            if len(found) > 1:
                return Located(
                    raw_path,
                    None,
                    first,
                    tuple(looked),
                    not_searched=tuple(not_searched),
                    refused=(
                        f"{raw_path!r} names more than one file ({_folders(found)}), and they "
                        f"differ only in letter case, so which one LTspice reads is not known. "
                        f"{_ways_on(bare)}"
                    ),
                    simulator_searches=bare,
                    searched_by=build,
                )
            hits.extend(
                (place, file) for file in found if not any(_same(file, seen) for _, seen in hits)
            )
    if not hits:
        return Located(
            raw_path,
            None,
            first,
            tuple(looked),
            not_searched=tuple(not_searched),
            simulator_searches=bare,
            searched_by=build,
        )
    (place, path), rest = hits[0], hits[1:]
    unsettled = [
        other for other in rest if other[0] == place or (place, other[0]) not in search.recorded
    ]
    # Where the one file left open is the library's that a recording shows
    # the build reading ahead of the user's, which file it reads is known,
    # unless a place it may search before that file could not be searched.
    library_first = len(unsettled) == 1 and (unsettled[0][0], place) in search.library_first
    before_library = (
        next(
            (
                sentence
                for other, sentence in blocked
                if (unsettled[0][0], other) not in search.recorded
            ),
            None,
        )
        if library_first
        else None
    )
    build_reads = unsettled[0][1] if library_first and before_library is None else None
    refused = (
        _two_places_refused(raw_path, head, build, hits[0], unsettled[0], search, before_library)
        if unsettled
        else None
    )
    if refused is None and place in search.unconfirmed:
        refused = (
            f"{raw_path!r} is in {place.describe()} ({path}), and whether {build} reads a "
            f"name on {head} from there is not recorded. {_ways_on(bare)}"
        )
    unsearched = next(
        (sentence for other, sentence in blocked if (place, other) not in search.recorded), None
    )
    if refused is None and unsearched is not None:
        refused = (
            f"{raw_path!r} would be read from {path}, but LTspice may search a place "
            f"before it that the server could not search: {unsearched}. {_ways_on(bare)}"
        )
    if refused is not None:
        return Located(
            raw_path,
            None,
            first,
            tuple(looked),
            not_searched=tuple(not_searched),
            refused=refused,
            build_reads=build_reads,
            simulator_searches=bare,
            searched_by=build,
        )
    return Located(
        raw_path,
        path,
        first,
        tuple(looked),
        from_library=library.root if place.kind == "library" and library is not None else None,
        from_search_path=path.parent if place.kind == "search_path" else None,
        not_searched=tuple(not_searched),
        others=tuple(file for _, file in rest),
        simulator_searches=bare,
        searched_by=build,
    )


def resolve_existing(path: Path) -> Path | None:
    try:
        return path.resolve(strict=True)
    except OSError:
        return None


def _unstaged_reason(
    target: Path,
    resolved: Path | None,
    root_index: int | None,
    *,
    depth: int,
    max_depth: int,
) -> str | None:
    if depth >= max_depth:
        return f"include recursion exceeds depth {max_depth}"
    if resolved is None:
        return f"referenced file does not exist: {target}"
    if root_index is None:
        return (
            "referenced file resolves outside allowed roots and outside the "
            f"simulator's own library: {resolved}"
        )
    if not resolved.is_file():
        return f"referenced path is not a file: {resolved}"
    return None
