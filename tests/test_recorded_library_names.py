"""Which file the server says a recorded build reads for the name on a
``.lib`` or ``.include`` card (``deck_staging.locate_reference``), checked
against what that build read when it ran the case (``deck-library-names``).

Each case's files are laid out as the recorder laid them out: the deck and
its extras in one folder, the probe files in a library of the test's own
that also holds stand-ins of the two shipped files the decks name, and the
case's Library Search Path setting pointing into the deck's folder. The
server follows the deck's card, and any card in the file it finds, the way
the build would. Every candidate file gives the deck another measured value,
so the recorded value names the file the build read; a run that failed read
none. LTspice 26 also lists the files it loaded, which must be the files the
server named.

Where a build reads a file of its own library ahead of a file of the user's
of the same name, the server does not take the library file silently: it
refuses and names both, and the test asserts that refusal names the file the
build read.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    LibraryReader,
    Located,
    locate_reference,
    stage_deck,
)
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.simulator import LtspiceLibrary, SearchPath, ltspice_library_of
from ltspice_mcp.lib.simulator_build import Producer
from tests import _ltspice_recorded as rec
from tests.ltspice_recorder import INPUTS

BEHAVIOUR = "deck-library-names"

#: Stand-ins of the files each build ships under these names, told apart
#: from the deck's own files by what they measure.
SHIPPED = {
    "cmp/standard.bjt": "* shipped\n.model 2N3904 NPN(BF=300)\n",
    "sub/UniversalOpAmp2.lib": (
        "* shipped\n.subckt level2 inp inm vp vm out\nE1 out 0 inp 0 1\n.ends level2\n"
    ),
}

#: Where the build read its library's file ahead of the user's file of the
#: same name, which the server refuses rather than take the library file.
LIBRARY_READ_FIRST = {
    ("ltspice17", "deck/libname/beside/beside_sub"),
    ("ltspice26", "deck/libname/nested/nested_lib_deck"),
}

#: Cases whose file the server does not name: it refuses the card, saying that
#: the build's search is not recorded there. For each, the file each build read,
#: by what it measures ("shipped" is the build's own, in lib/sub).
_SUB = "deck/libname/nested_sub/nested_sub_lib"
SEARCH_THE_SERVER_CALLS_NOT_RECORDED = {
    "deck/libname/beside/beside_sub_include": {"ltspice26": "gain 2", "ltspice17": "shipped"},
    _SUB: dict.fromkeys(rec.BUILDS, "shipped"),
    f"{_SUB}_deck": dict.fromkeys(rec.BUILDS, "shipped"),
    f"{_SUB}_inc": dict.fromkeys(rec.BUILDS, "gain 4"),
    f"{_SUB}_both": dict.fromkeys(rec.BUILDS, "gain 4"),
}
_WHAT_WAS_READ = {
    "shipped": "the file in its lib/sub",
    "gain 2": "the file beside the deck",
    "gain 4": "the file beside the included file that holds the card",
}

_CARD = re.compile(r"^\s*(\.lib|\.include)\s+(\S+)\s*$", re.IGNORECASE | re.MULTILINE)
_RECORDING = "C:\\recording\\"
_LIBRARY = {
    "ltspice26": "C:\\Users\\user\\AppData\\Local\\LTspice\\lib\\",
}


def _signature(text: str) -> str:
    """What a model file makes the deck measure, by the line that decides it."""
    if "* shipped" in text:
        return "shipped"
    if gain := re.search(r"BF=(\d+)", text):
        return f"BF={gain.group(1)}"
    if gain := re.search(r"^E1 \S+ 0 \S+ 0 (\d)$", text, re.MULTILINE):
        return f"gain {gain.group(1)}"
    if load := re.search(r"^R1 p 0 (\d)k$", text, re.MULTILINE):
        return f"{load.group(1)}k"
    raise AssertionError(f"no measured value told apart: {text!r}")


def _measured(build: str, case_id: str, scratch: Path) -> str | None:
    """The signature of the file the build read, from its recorded value;
    None when the run failed."""
    if not rec.has(build, f"{case_id}.raw"):
        return None
    point = rec.operating_point(build, case_id, scratch)
    if "ic(q1)" in point:
        ic = point["ic(q1)"]
        return "BF=50" if ic < 6e-4 else "BF=80" if ic < 1.5e-3 else "shipped"
    if "v(out)" in point:
        gain = round(point["v(out)"] / point["v(in)"])
        return "shipped" if gain == 1 else f"gain {gain}"
    return f"{round(point['v(a)'])}k"


@dataclass
class Tree:
    deck: Path
    library: Path
    reader: LibraryReader


def _lay_out(build: str, case_id: str, root: Path) -> Tree:
    case = rec.CASES.case(case_id)
    folder = root / "recording"
    library = root / "lib"
    for name, written in case.copies.items():
        target = folder / written
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(INPUTS / name, target)
    for written, text in SHIPPED.items():
        (library / written).parent.mkdir(parents=True, exist_ok=True)
        (library / written).write_text(text, encoding="utf-8")
    for written, name in case.library.items():
        (library / written).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(INPUTS / name, library / written)
    setting = case.ini.get("LibrarySearchPath", "")
    search_path = SearchPath(
        folder / "LTspice.ini",
        setting.replace("<dir>\\", str(folder) + "/").replace("\\", "/"),
        disabled=case.ini.get("LibrarySearchPathDisabled", "") == "true",
    )
    found = ltspice_library_of(rec.launcher(build))
    assert found is not None and found.build is not None
    reader = LibraryReader(
        "ltspice", library=LtspiceLibrary(found.build, library), search_path=search_path
    )
    return Tree(folder / case.work_name, library, reader)


def _follow(tree: Tree, deck: Path) -> tuple[list[Path], Located | None]:
    """The files the server says the build loads for ``deck``, in order, and
    the lookup that ended the chain without a file, if one did."""
    loaded = [deck]
    card_file = deck
    while card := _CARD.search(card_file.read_text(encoding="utf-8")):
        located = locate_reference(
            card_file, card.group(2), tree.reader, head=card.group(1).lower(), deck=deck
        )
        if located.path is None:
            return loaded, located
        loaded.append(located.path)
        card_file = located.path
    return loaded, None


def _files_loaded(build: str, case_id: str, tree: Tree) -> list[Path]:
    """The files LTspice 26 lists as loaded, mapped into the test's tree."""
    log = rec.recorded(build, f"{case_id}.log").read_text(encoding="utf-8")
    listed = log.split("Files loaded:", 1)[1].strip().split("\n\n", 1)[0].splitlines()
    mapped = []
    for line in listed:
        for prefix, folder in ((_RECORDING, tree.deck.parent), (_LIBRARY[build], tree.library)):
            if line.casefold().startswith(prefix.casefold()):
                mapped.append(folder.joinpath(*line[len(prefix) :].split("\\")))
                break
        else:
            raise AssertionError(f"a loaded file outside the case's tree: {line}")
    return mapped


def _followed(pairs: list[tuple[str, str]], raises: type[Exception]) -> list[Any]:
    """``pairs`` of a build and a case, with those whose search the server
    calls not recorded marked as failing with ``raises``, the file the build read
    as the reason."""
    marked = []
    for build, case_id in pairs:
        read = SEARCH_THE_SERVER_CALLS_NOT_RECORDED.get(case_id, {}).get(build)
        reason = f"{build} read {_WHAT_WAS_READ[read]}, and the server refuses" if read else ""
        marks = pytest.mark.xfail(strict=True, raises=raises, reason=reason) if read else ()
        marked.append(pytest.param(build, case_id, marks=marks))
    return marked


@pytest.mark.parametrize(
    ("build", "case_id"), list(rec.per_build(list(SEARCH_THE_SERVER_CALLS_NOT_RECORDED)))
)
def test_which_file_a_build_read_where_the_server_calls_its_search_not_recorded(
    build: str, case_id: str, tmp_path: Path
):
    """A bare ``.include`` name beside the deck and in lib/sub, and a bare
    ``.lib`` name in an included file of another folder: LTspice looks beside
    that file, then in lib/sub, and never takes the copy beside the deck."""
    read = SEARCH_THE_SERVER_CALLS_NOT_RECORDED[case_id][build]
    assert _measured(build, case_id, tmp_path) == read


RUN_CASES = [case.case_id for case in rec.CASES.of(BEHAVIOUR) if case.kind == "run"]


@pytest.mark.parametrize(
    ("build", "case_id"),
    _followed(
        [pair for pair in rec.per_build(RUN_CASES) if pair not in LIBRARY_READ_FIRST],
        AssertionError,
    ),
)
def test_the_server_names_the_file_each_build_read(build: str, case_id: str, tmp_path: Path):
    tree = _lay_out(build, case_id, tmp_path / "tree")
    read = _measured(build, case_id, tmp_path / "scratch")

    loaded, stopped = _follow(tree, tree.deck)

    if read is None:
        assert stopped is not None and stopped.refused is None, loaded
        return
    assert stopped is None, stopped.refused or stopped.unread
    assert _signature(loaded[-1].read_text(encoding="utf-8")) == read
    if build == "ltspice26":
        # The log spells a file as the card names it, in the card's letter case.
        assert [str(path).casefold() for path in loaded] == [
            str(path).casefold() for path in _files_loaded(build, case_id, tree)
        ]


def _read_first(build: str, case_id: str, tree: Tree, scratch: Path) -> tuple[Path, Located]:
    """Of the files the server's refusal names, the one the build read, by
    its recorded value; and the refused lookup."""
    read = _measured(build, case_id, scratch)
    loaded, stopped = _follow(tree, tree.deck)
    assert stopped is not None and stopped.refused is not None, loaded
    (taken,) = [
        path
        for path in (*tree.deck.parent.rglob("*"), *tree.library.rglob("*"))
        if path.is_file()
        and str(path) in stopped.refused
        and _signature(path.read_text(encoding="utf-8")) == read
    ]
    return taken, stopped


@pytest.mark.parametrize(("build", "case_id"), sorted(LIBRARY_READ_FIRST))
def test_the_server_refuses_where_the_build_reads_its_library_file_ahead_of_the_users(
    build: str, case_id: str, tmp_path: Path
):
    """Decision: the server does not silently replace a file of the user's
    with the library's; it refuses, naming both and the one the build reads."""
    tree = _lay_out(build, case_id, tmp_path / "tree")
    taken, stopped = _read_first(build, case_id, tree, tmp_path / "scratch")

    assert taken.is_relative_to(tree.library)
    assert stopped.refused is not None
    assert f"reads {taken}, the file in" in stopped.refused
    assert stopped.build_reads == taken


@pytest.mark.parametrize(("build", "case_id"), sorted(LIBRARY_READ_FIRST))
def test_a_live_card_the_build_reads_from_its_library_names_that_file(
    build: str, case_id: str, tmp_path: Path
):
    """With ``allow_live_includes``, the card is passed as written, and the
    manifest and the observation name the file the recording shows read."""
    tree = _lay_out(build, case_id, tmp_path / "tree")
    taken, _ = _read_first(build, case_id, tree, tmp_path / "scratch")
    assert tree.reader.library is not None

    staged = stage_deck(
        tree.deck,
        tmp_path / "stage",
        [tmp_path / "tree"],
        origin=tree.deck,
        dialect="ltspice",
        allow_live_includes=True,
        simulator_roots=[tree.library],
        library=tree.reader.library,
        search_path=tree.reader.search_path,
    )

    (entry,) = [item for item in staged.manifest if item.live]
    assert entry.path == taken
    (live,) = [item for item in staged.observations if item["code"] == "live_include"]
    assert f"reads {taken}, the file in its library" in live["detail"]


SHEET_CASES = [case.case_id for case in rec.CASES.of(BEHAVIOUR) if case.kind == "netlist"]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SHEET_CASES)))
def test_a_bare_name_a_sheet_export_writes_is_found_in_the_builds_library(
    build: str, case_id: str, tmp_path: Path
):
    """The model file of a part of the build's own library: the export names
    it by a bare name, which the server finds where the build ships it."""
    tree = _lay_out(build, case_id, tmp_path / "tree")
    netlist = tree.deck.with_suffix(".net")
    netlist.write_text(rec.export_text(build, case_id), encoding="utf-8")

    loaded, stopped = _follow(tree, netlist)

    assert stopped is None, stopped.refused or stopped.unread
    assert loaded[1:] == [tree.library / "sub" / "UniversalOpAmp2.lib"]


#: The runs that read a file the server stages: a run that failed read none.
STAGED_RUNS = [
    (build, case_id)
    for build, case_id in rec.per_build(RUN_CASES)
    if rec.has(build, f"{case_id}.raw") and (build, case_id) not in LIBRARY_READ_FIRST
]


@pytest.mark.parametrize(("build", "case_id"), _followed(STAGED_RUNS, DeckStagingError))
def test_the_staged_copies_hold_the_file_each_build_read(build: str, case_id: str, tmp_path: Path):
    """A run reads staged copies whose cards name each other by path, so the
    staged deck reaches the copy of the file the build read, by any reader."""
    tree = _lay_out(build, case_id, tmp_path / "tree")
    read = _measured(build, case_id, tmp_path / "scratch")
    assert tree.reader.library is not None

    staged = stage_deck(
        tree.deck,
        tmp_path / "stage",
        [tmp_path / "tree"],
        origin=tree.deck,
        dialect="ltspice",
        simulator_roots=[tree.library],
        library=tree.reader.library,
        search_path=tree.reader.search_path,
    )
    copies = load_hierarchy(
        str(staged.staged_deck), None, SemanticProfile.of(Producer("ltspice", None, None), None)
    )

    # The file at the end of the chain is the one that names no other.
    (leaf,) = [
        text
        for item in copies.inputs
        if item.path != staged.staged_deck
        and not _CARD.search(text := item.content.decode("utf-8"))
    ]
    assert _signature(leaf) == read
