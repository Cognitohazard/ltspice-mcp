"""Which file the name on a ``.lib`` or ``.include`` card names
(``deck_staging.locate_reference``), and the library and search path of the
LTspice build that runs (``simulator.ltspice_library_of``,
``simulator.ltspice_search_path_of``).

Where each recorded build looks for a name (``BARE_NAME_SEARCH``,
``FOLDER_NAME_SEARCH``) is checked against the recordings of
``deck-library-names`` in ``tests/test_recorded_library_names.py``. The
search itself is tested here with an order passed in over a tree of the
test's own, which states no LTspice behaviour: it checks that the lookup
follows whatever order it is given, and refuses where that order leaves the
answer open.
"""

from __future__ import annotations

import asyncio
import json
import sys
import typing
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

import ltspice_mcp.lib.run_preflight as run_preflight
import ltspice_mcp.lib.wsl as wsl_mod
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.deck_staging import (
    BARE_NAME_SEARCH,
    FOLDER_NAME_SEARCH,
    UNDECIDED_READER,
    BareNameSearch,
    DeckStagingError,
    FileFacts,
    LibraryReader,
    Place,
    StagedDeck,
    locate_reference,
    looks_like_section_declaration,
    stage_deck,
    staged_card_reference_targets,
    staged_reference_target,
    verify_staged_manifest,
)
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.netlist_graph import parse_netlist_graph
from ltspice_mcp.lib.services import session_reader
from ltspice_mcp.lib.simulator import (
    LIBRARY_PLACE,
    LtspiceLibrary,
    SearchPath,
    bind_named_executable,
    generation_of,
    ltspice_library_of,
    ltspice_search_path_of,
)
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_lex import lex_deck
from ltspice_mcp.lib.stored_values import recorded_build
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.inspect_tools import InspectInput, evaluate_inspect
from tests import _ltspice_recorded as rec
from tests._stand_in_pe import stand_in_windows_program
from tests.conftest import (
    SyncApi,
    dispatched,
    stand_in_program,
    submit_experiment,
    symlink_or_skip,
)
from tests.test_named_executables import RecordingLTspice

CARD, DECK, SUB, CMP = (
    Place("card"),
    Place("deck"),
    Place("library", "sub"),
    Place("library", "cmp"),
)


def _known(*order: Place, **kwargs: typing.Any) -> BareNameSearch:
    """A search of the test's own in ``order``, the order of every pair of
    its places known."""
    pairs = frozenset(
        (earlier, later) for i, earlier in enumerate(order) for later in order[i + 1 :]
    )
    return BareNameSearch(order, recorded=pairs, **kwargs)


#: An order of the test's own: beside the card, then the library's ``sub``,
#: then its ``cmp``. Not any build's.
GIVEN = _known(CARD, SUB, CMP)

AMP = ".subckt amp in out\nR1 in out 1k\n.ends amp\n"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def lib(tmp_path: Path) -> Path:
    """A library root with the two folders a bare name might be found in."""
    root = tmp_path / "lib"
    (root / "sub").mkdir(parents=True)
    (root / "cmp").mkdir()
    return root


def _reader(lib: Path, search_path: SearchPath | None = None) -> LibraryReader:
    return LibraryReader(
        "ltspice", library=LtspiceLibrary("LTspice 26", lib), search_path=search_path
    )


@pytest.fixture
def given_order(monkeypatch: pytest.MonkeyPatch) -> BareNameSearch:
    """Every reader searches by ``GIVEN`` for the build named ``LTspice 26``."""
    monkeypatch.setitem(BARE_NAME_SEARCH, "LTspice 26", {".lib": GIVEN, ".include": GIVEN})
    return GIVEN


# ---------------------------------------------------------------------------
# The library of the build that runs
# ---------------------------------------------------------------------------


def test_each_recorded_build_keeps_its_library_where_the_server_looks_for_it():
    for build in rec.BUILDS:
        root = rec.manifest(build)["library"]["root"]
        assert tuple(root.split("/")[1:]) == LIBRARY_PLACE[rec.generation(build)], build


def test_the_lookup_has_an_entry_for_each_recorded_build_and_no_other():
    """An entry is filled only from a recording of where that build looks."""
    names = {ltspice_library_of(rec.launcher(build)).build for build in rec.BUILDS}  # type: ignore[union-attr]
    assert names == set(BARE_NAME_SEARCH) == set(FOLDER_NAME_SEARCH)


class TestWhichLibrary:
    @pytest.fixture
    def home(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """A user profile holding both builds' libraries where each keeps
        its own, and a third ``lib`` folder neither build keeps its library in."""
        home = tmp_path / "home"
        for library in (
            home / "Documents" / "LTspiceXVII" / "lib",
            home / "AppData" / "Local" / "LTspice" / "lib",
            home / "Documents" / "LTspice" / "lib",
        ):
            (library / "sub").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)
        return home

    @staticmethod
    def _program(tmp_path: Path, version: str, name: str) -> type:
        program = stand_in_windows_program(tmp_path / "programs" / version / name, version)
        return bind_named_executable(LTspice, f"ltspice:v{version.split('.')[0]}", program)

    def test_ltspice_iv_has_no_recorded_build(self, home: Path, tmp_path: Path):
        program = self._program(tmp_path, "4.23.0.0", "scad3.exe")
        assert generation_of(program) == "iv"

        library = ltspice_library_of(program)

        # No build of LTspice IV is recorded, so no recorded build's rules
        # (BARE_NAME_SEARCH, the stored-value readings) are its rules.
        assert library is not None
        assert library.build is None
        assert recorded_build("iv") is None
        assert [recorded_build(g) for g in ("xvii", "current")] == ["LTspice XVII", "LTspice 26"]

    @pytest.mark.parametrize("version", ["24.1.9.0", "25.0.1.0"])
    def test_ltspice_24_and_later_is_keyed_as_the_recorded_build_it_is_read_as(
        self, home: Path, tmp_path: Path, version: str
    ):
        library = ltspice_library_of(self._program(tmp_path, version, "LTspice.exe"))

        # The key of BARE_NAME_SEARCH, as session_ltspice_builds names the build.
        assert library is not None
        assert library.build == "LTspice 26"
        assert library.build in BARE_NAME_SEARCH

    def test_with_both_builds_installed_the_later_one_searches_only_its_own_library(
        self, home: Path, tmp_path: Path
    ):
        library = ltspice_library_of(self._program(tmp_path, "26.0.2.0", "LTspice.exe"))

        assert library is not None
        assert library.build == "LTspice 26"
        assert library.root == (home / "AppData" / "Local" / "LTspice" / "lib").resolve()
        assert (home / "Documents" / "LTspiceXVII" / "lib").resolve() not in library.others

    def test_with_both_builds_installed_xvii_searches_only_its_own_library(
        self, home: Path, tmp_path: Path
    ):
        library = ltspice_library_of(self._program(tmp_path, "17.1.8.0", "XVIIx64.exe"))

        assert library is not None
        assert library.build == "LTspice XVII"
        assert library.root == (home / "Documents" / "LTspiceXVII" / "lib").resolve()

    def test_a_lib_folder_other_than_the_builds_own_is_never_searched_for_a_bare_name(
        self, home: Path, tmp_path: Path, given_order: BareNameSearch
    ):
        library = ltspice_library_of(self._program(tmp_path, "26.0.2.0", "LTspice.exe"))
        _write(home / "Documents" / "LTspice" / "lib" / "sub" / "amp.lib", AMP)
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib amp.lib\n.end\n")

        located = locate_reference(
            deck, "amp.lib", LibraryReader("ltspice", library=library), head=".lib"
        )

        assert located.path is None
        assert located.looked == (
            deck.parent,
            (home / "AppData" / "Local" / "LTspice" / "lib" / "sub").resolve(),
            (home / "AppData" / "Local" / "LTspice" / "lib" / "cmp").resolve(),
        )

    def test_without_its_own_library_a_build_takes_no_other_lib_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        home = tmp_path / "home"
        (home / "Documents" / "LTspice" / "lib" / "sub").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)

        library = ltspice_library_of(self._program(tmp_path, "26.0.2.0", "LTspice.exe"))

        assert library is not None
        assert library.build == "LTspice 26" and library.root is None

    def test_xvii_does_not_take_a_file_only_in_the_later_builds_library(
        self, home: Path, tmp_path: Path
    ):
        later = home / "AppData" / "Local" / "LTspice" / "lib"
        _write(later / "sub" / "amp.lib", AMP)
        library = ltspice_library_of(self._program(tmp_path, "17.1.8.0", "XVIIx64.exe"))
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib amp.lib\n.end\n")
        given = _known(CARD, SUB)

        located = locate_reference(
            deck, "amp.lib", LibraryReader("ltspice", library=library), head=".lib", search=given
        )

        assert located.path is None
        assert located.unread is not None
        assert str(later) not in located.unread and str(later.resolve()) not in located.unread

    def test_with_no_library_found_the_refusal_says_none_was_searched(self, tmp_path: Path):
        library = LtspiceLibrary("LTspice 26", None)
        deck = _write(tmp_path / "d.cir", "* d\n.lib amp.lib\n.end\n")

        located = locate_reference(
            deck, "amp.lib", LibraryReader("ltspice", library=library), head=".lib"
        )

        assert located.unread is not None
        assert (
            "no LTspice library was found for this executable, so it was not searched"
            in located.unread
        )

    def test_a_program_whose_build_is_not_shown_with_two_libraries_names_both(
        self, home: Path, tmp_path: Path
    ):
        wrapper = stand_in_program(tmp_path / "programs" / "run-ltspice.exe", b"#!/bin/sh\n")
        library = ltspice_library_of(bind_named_executable(LTspice, "ltspice:wrapped", wrapper))
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib amp.lib\n.end\n")

        assert library is not None
        assert library.build is None and library.root is None
        assert len(library.unplaced) >= 2
        located = locate_reference(
            deck, "amp.lib", LibraryReader("ltspice", library=library), head=".lib"
        )
        assert located.unread is not None
        assert "which LTspice this executable is was not established" in located.unread
        assert "[simulator.executables]" in located.unread
        for found in library.unplaced:
            assert str(found) in located.unread

    def test_a_program_whose_build_is_not_shown_with_one_library_takes_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        home = tmp_path / "home"
        (home / "AppData" / "Local" / "LTspice" / "lib" / "cmp").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)
        wrapper = stand_in_program(tmp_path / "programs" / "run-ltspice.exe", b"#!/bin/sh\n")

        library = ltspice_library_of(bind_named_executable(LTspice, "ltspice:wrapped", wrapper))

        assert library is not None
        assert library.root == (home / "AppData" / "Local" / "LTspice" / "lib").resolve()

    def test_a_simulator_that_is_not_ltspice_has_no_ltspice_library(self):
        from spicelib.simulators.ngspice_simulator import NGspiceSimulator

        assert ltspice_library_of(NGspiceSimulator) is None
        assert ltspice_search_path_of(NGspiceSimulator, None) is None


# ---------------------------------------------------------------------------
# LTspice's LibrarySearchPath setting
# ---------------------------------------------------------------------------


class TestSearchPathSetting:
    def test_a_setting_written_in_utf16_is_read_and_in_force(self, tmp_path: Path):
        ini = tmp_path / "LTspice.ini"
        ini.write_bytes(
            b"\xff\xfe"
            + "[Options]\r\nLibrarySearchPath=C:\\models\r\nLibrarySearchPathDisabled=false\r\n".encode(
                "utf-16-le"
            )
        )

        found = ltspice_search_path_of(LTspice, ini)

        assert found == SearchPath(ini, "C:\\models", False)
        assert found is not None and found.in_force

    def test_a_setting_switched_off_is_not_in_force(self, tmp_path: Path):
        ini = _write(
            tmp_path / "LTspice.ini",
            "LibrarySearchPath=C:\\models\nLibrarySearchPathDisabled=true\n",
        )

        found = ltspice_search_path_of(LTspice, ini)

        assert found is not None and found.readable and not found.in_force

    def test_an_empty_setting_is_not_in_force(self, tmp_path: Path):
        ini = _write(tmp_path / "LTspice.ini", "[Options]\nOther=1\n")

        found = ltspice_search_path_of(LTspice, ini)

        assert found is not None and found.readable and not found.in_force

    def test_a_missing_settings_file_counts_as_unreadable(self, tmp_path: Path):
        found = ltspice_search_path_of(LTspice, tmp_path / "absent.ini")

        assert found == SearchPath(tmp_path / "absent.ini")
        assert found is not None and not found.readable

    def test_under_wine_the_settings_file_is_not_looked_for(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        if sys.platform == "win32":
            pytest.skip("Wine runs LTspice off Windows only")
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)
        program = stand_in_windows_program(tmp_path / "LTspice.exe", "26.0.2.0")

        found = ltspice_search_path_of(bind_named_executable(LTspice, "ltspice:w", program), None)

        assert found == SearchPath(None)

    def test_on_wsl_the_builds_own_file_in_the_windows_profile_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        if sys.platform == "win32":
            pytest.skip("WSL interop runs off Windows only")
        roaming = tmp_path / "mnt" / "c" / "Users" / "someone" / "AppData" / "Roaming"
        _write(roaming / "LTspiceXVII.ini", "LibrarySearchPath=C:\\xvii\n")
        _write(roaming / "LTspice.ini", "LibrarySearchPath=C:\\later\n")
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: True)
        monkeypatch.setattr(wsl_mod, "_resolve_win_env", {"APPDATA": roaming}.get)
        program = stand_in_windows_program(tmp_path / "XVIIx64.exe", "17.1.8.0")

        found = ltspice_search_path_of(bind_named_executable(LTspice, "ltspice:x", program), None)

        assert found == SearchPath(roaming / "LTspiceXVII.ini", "C:\\xvii")


# ---------------------------------------------------------------------------
# The lookup, following an order it is given
# ---------------------------------------------------------------------------


class TestLookupByAGivenOrder:
    def test_a_file_only_in_the_library_is_found_there(self, tmp_path: Path, lib: Path):
        found = _write(lib / "sub" / "amp.lib", AMP)
        deck = _write(tmp_path / "work" / "d.cir", "")

        located = locate_reference(deck, "amp.lib", _reader(lib), head=".lib", search=GIVEN)

        assert located.path == found
        assert located.from_library == lib
        assert located.looked == (deck.parent, lib / "sub")

    def test_a_file_beside_the_card_is_read_over_the_library_which_is_named(
        self, tmp_path: Path, lib: Path
    ):
        in_library = _write(lib / "sub" / "amp.lib", AMP)
        beside = _write(tmp_path / "work" / "amp.lib", AMP)

        located = locate_reference(
            tmp_path / "work" / "d.cir", "amp.lib", _reader(lib), head=".lib", search=GIVEN
        )

        assert located.path == beside
        assert located.from_library is None
        assert located.others == (in_library,)

    def test_a_build_that_reads_its_library_first_refuses_a_name_found_in_both(
        self, tmp_path: Path, lib: Path
    ):
        in_library = _write(lib / "sub" / "amp.lib", AMP)
        beside = _write(tmp_path / "work" / "amp.lib", AMP)
        given = replace(GIVEN, recorded=frozenset(), library_first=frozenset({(SUB, CARD)}))

        located = locate_reference(
            tmp_path / "work" / "d.cir", "amp.lib", _reader(lib), head=".lib", search=given
        )

        assert located.path is None
        assert located.refused is not None
        assert str(in_library) in located.refused and str(beside) in located.refused
        assert "allow_live_includes" in located.refused

    def test_an_order_searching_a_library_before_the_card_is_refused(self):
        with pytest.raises(ValueError, match="beside its card, or beside the deck"):
            BareNameSearch((SUB, CARD))
        with pytest.raises(ValueError, match="beside its card, or beside the deck"):
            BareNameSearch((CARD, SUB, DECK))

    def test_a_recorded_pair_against_the_order_is_refused(self):
        with pytest.raises(ValueError, match="recorded pair out of order"):
            BareNameSearch((CARD, SUB, CMP), recorded=frozenset({(CMP, SUB)}))

    def test_a_name_in_two_folders_whose_order_is_not_known_is_refused(
        self, tmp_path: Path, lib: Path
    ):
        one = _write(lib / "sub" / "amp.lib", AMP)
        other = _write(lib / "cmp" / "amp.lib", AMP)
        given = BareNameSearch((CARD, SUB, CMP), recorded=frozenset({(CARD, SUB), (CARD, CMP)}))

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib), head=".lib", search=given
        )

        assert located.path is None
        assert located.refused is not None
        assert str(one) in located.refused and str(other) in located.refused

    def test_the_first_folder_in_order_wins_and_names_the_later_one(
        self, tmp_path: Path, lib: Path
    ):
        first = _write(lib / "sub" / "amp.lib", AMP)
        later = _write(lib / "cmp" / "amp.lib", AMP)

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib), head=".lib", search=GIVEN
        )

        assert located.path == first
        assert located.others == (later,)

    def test_subfolders_are_searched_when_the_order_says_so(self, tmp_path: Path, lib: Path):
        nested = _write(lib / "sub" / "vendor" / "amp.lib", AMP)
        given = _known(CARD, Place("library", "sub", subfolders=True))

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib), head=".lib", search=given
        )

        assert located.path == nested

    def test_a_name_in_another_letter_case_is_matched_when_the_order_ignores_case(
        self, tmp_path: Path, lib: Path
    ):
        found = _write(lib / "sub" / "UniversalOpAmp2.lib", AMP)
        given = replace(GIVEN, ignore_case=True)

        located = locate_reference(
            tmp_path / "d.cir", "universalopamp2.LIB", _reader(lib), head=".lib", search=given
        )

        assert located.path == found

    def test_a_lookup_that_ignores_case_answers_a_replay_from_the_listing_it_recorded(
        self, tmp_path: Path, lib: Path
    ):
        found = _write(lib / "sub" / "UniversalOpAmp2.lib", AMP)
        given = replace(GIVEN, ignore_case=True)
        facts = FileFacts()
        first = locate_reference(
            tmp_path / "d.cir",
            "universalopamp2.LIB",
            _reader(lib),
            head=".lib",
            search=given,
            exists=facts,
        )
        assert first.path == found
        assert facts.listings[lib / "sub"] == ("UniversalOpAmp2.lib",)

        found.unlink()
        replay = FileFacts.replay(facts.existence, facts.listings)
        again = locate_reference(
            tmp_path / "d.cir",
            "universalopamp2.LIB",
            _reader(lib),
            head=".lib",
            search=given,
            exists=replay,
        )

        # Answered as the recorded reading was, though the file is gone now.
        assert again.path == found

    def test_two_files_that_differ_only_in_letter_case_are_refused(
        self, tmp_path: Path, lib: Path
    ):
        _write(lib / "sub" / "amp.lib", AMP)
        if (lib / "sub" / "AMP.lib").exists():
            pytest.skip("this file system matches names in any case")
        _write(lib / "sub" / "AMP.lib", AMP)
        given = replace(GIVEN, ignore_case=True)

        located = locate_reference(
            tmp_path / "d.cir", "Amp.lib", _reader(lib), head=".lib", search=given
        )

        assert located.refused is not None and "letter case" in located.refused

    def test_a_search_path_in_force_refuses_a_name_the_library_would_give(
        self, tmp_path: Path, lib: Path
    ):
        _write(lib / "sub" / "amp.lib", AMP)
        setting = SearchPath(tmp_path / "LTspice.ini", "models")  # no drive: reachable nowhere

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib, setting), head=".lib", search=GIVEN
        )

        assert located.path is None
        assert located.refused is not None
        assert "Library Search Path setting (models)" in located.refused
        assert "allow_live_includes" in located.refused

    def test_a_search_path_in_force_leaves_a_file_beside_the_card_alone(
        self, tmp_path: Path, lib: Path
    ):
        _write(lib / "sub" / "amp.lib", AMP)
        beside = _write(tmp_path / "amp.lib", AMP)
        setting = SearchPath(tmp_path / "LTspice.ini", "models")  # no drive: reachable nowhere

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib, setting), head=".lib", search=GIVEN
        )

        assert located.path == beside

    def test_an_unreadable_search_path_takes_the_library_file_and_says_so(
        self, tmp_path: Path, lib: Path
    ):
        found = _write(lib / "sub" / "amp.lib", AMP)
        setting = SearchPath(tmp_path / "absent.ini")

        located = locate_reference(
            tmp_path / "d.cir", "amp.lib", _reader(lib, setting), head=".lib", search=GIVEN
        )

        assert located.path == found
        assert any("could not read" in sentence for sentence in located.not_searched)

    def test_a_card_in_an_included_file_finds_a_name_in_the_decks_folder(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "work" / "d.cir", "")
        included = _write(tmp_path / "models" / "outer.inc", "")
        inner = _write(tmp_path / "work" / "inner.inc", "")
        given = _known(CARD, DECK, SUB)

        located = locate_reference(
            included, "inner.inc", _reader(lib), head=".lib", deck=deck, search=given
        )

        assert located.path == inner
        assert located.looked == (included.parent, deck.parent)

    def test_a_name_with_a_folder_is_read_from_the_cards_folder_only(
        self, tmp_path: Path, lib: Path
    ):
        _write(lib / "sub" / "amp.lib", AMP)

        located = locate_reference(tmp_path / "d.cir", "sub/amp.lib", _reader(lib), head=".lib")

        # Recorded: LTspice 26 reads no name with a folder from its library.
        assert located.path is None
        assert located.unread == (
            f"no file {tmp_path / 'sub' / 'amp.lib'} exists: 'sub/amp.lib' is read from "
            f"{tmp_path}, the folder of the file that holds the card. Put the file there, or "
            "name it by its full path"
        )

    def test_another_simulator_reads_a_bare_name_from_the_cards_folder_only(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        _write(lib / "sub" / "amp.lib", AMP)

        for reader in (LibraryReader("ngspice", mode=""), UNDECIDED_READER):
            located = locate_reference(tmp_path / "d.cir", "amp.lib", reader, head=".lib")
            assert located.path is None
            assert located.unread is not None
            assert "the only folder the server looked in" in located.unread
            assert "allow_live_includes" not in located.unread

    def test_a_staged_copy_is_named_by_its_card_folder_only(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        _write(lib / "sub" / "amp.lib", AMP)

        assert staged_reference_target(tmp_path / "d.cir", "amp.lib") == tmp_path / "amp.lib"


# ---------------------------------------------------------------------------
# Every reader of a deck the user wrote, through the given order
# ---------------------------------------------------------------------------


def _amp_deck(folder: Path) -> Path:
    return _write(
        folder / "d.cir", "* d\n.lib amp.lib\nV1 a 0 1\nX1 a b amp\nR1 b 0 1k\n.op\n.end\n"
    )


class TestEveryReader:
    def test_staging_copies_a_library_file_and_says_where_it_came_from(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        found = _write(lib / "sub" / "amp.lib", AMP)
        deck = _amp_deck(tmp_path / "work")

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [deck.parent],
            origin=deck,
            dialect="ltspice",
            simulator_roots=[lib],
            library=LtspiceLibrary("LTspice 26", lib),
        )

        entry = next(item for item in staged.manifest if item.path == found.resolve())
        assert entry.staged and not entry.live and entry.staged_path is not None
        assert str(entry.staged_path) in staged.staged_deck.read_text()
        (observation,) = [o for o in staged.observations if o["code"] == "library_file_read"]
        assert observation["evidence"]["build"] == "LTspice 26"
        (read,) = observation["evidence"]["read"]
        assert read["path"] == str(found.resolve())
        assert read["looked"] == [str(deck.parent), str(lib / "sub")]

    def test_a_library_file_staged_for_a_windows_ltspice_is_named_the_windows_way(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given_order: BareNameSearch
    ):
        # On WSL the library is on the Windows drive and LTspice opens only a
        # Windows spelling; the conversion is the interop layer's, stood in for.
        monkeypatch.setattr(
            wsl_mod, "to_windows_path", lambda path: f"Z:{path}".replace("/", "\\")
        )
        lib = tmp_path / "mnt" / "c" / "Users" / "u" / "AppData" / "Local" / "LTspice" / "lib"
        found = _write(lib / "sub" / "amp.lib", AMP)
        deck = _amp_deck(tmp_path / "work")

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [deck.parent],
            origin=deck,
            dialect="ltspice",
            windows_paths=True,
            simulator_roots=[lib],
            library=LtspiceLibrary("LTspice 26", lib),
        )

        entry = next(item for item in staged.manifest if item.path == found.resolve())
        assert entry.staged and entry.staged_path is not None
        assert entry.staged_path.is_relative_to(tmp_path / "stage")
        assert f"\n.lib {wsl_mod.to_windows_path(entry.staged_path)}\n" in (
            staged.staged_deck.read_text()
        )

    def test_a_lost_staged_copy_of_a_library_file_is_never_found_in_the_library_again(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        found = _write(lib / "sub" / "amp.lib", AMP)
        deck = _amp_deck(tmp_path / "work")
        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [deck.parent],
            origin=deck,
            dialect="ltspice",
            simulator_roots=[lib],
            library=LtspiceLibrary("LTspice 26", lib),
        )
        entry = next(item for item in staged.manifest if item.path == found.resolve())
        assert entry.staged_path is not None
        entry.staged_path.unlink()

        cards = lex_deck(read_spice_text(staged.staged_deck)).cards
        targets = staged_card_reference_targets(cards, staged.staged_deck, depth=0)

        assert entry.staged_path in targets
        assert found not in targets and found.resolve() not in targets

    def test_a_library_file_changed_after_staging_is_reported(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        found = _write(lib / "sub" / "amp.lib", AMP)
        deck = _amp_deck(tmp_path / "work")
        staged = stage_deck(
            deck,
            tmp_path / "stage",
            None,
            origin=deck,
            dialect="ltspice",
            library=LtspiceLibrary("LTspice 26", lib),
        )

        found.write_text(AMP.replace("1k", "2k"), encoding="utf-8")

        assert [item["code"] for item in verify_staged_manifest(staged.manifest)] == [
            "source_modified_after_staging"
        ]

    def test_the_lint_hierarchy_and_comparison_read_the_library_file(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        _write(lib / "sub" / "amp.lib", AMP)
        deck = _amp_deck(tmp_path / "work")
        library = LtspiceLibrary("LTspice 26", lib)
        profile = SemanticProfile.of(Producer("ltspice", None, None), None, library=library)

        findings = lint_deck(deck.read_text(), deck, "ltspice", "ltspice", library=library)
        hierarchy = load_hierarchy(str(deck), None, profile)
        graph = parse_netlist_graph(deck, reader=profile)

        assert not [f for f in findings if f["rule_id"] in ("model-missing", "include-not-read")]
        assert (lib / "sub" / "amp.lib").resolve() in {
            item.path.resolve() for item in hierarchy.inputs
        }
        assert graph.missing_includes == ()
        assert "amp" in graph.subckts

    def test_a_one_word_lib_card_in_a_library_names_a_file_only_where_one_is_found(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        corners = _write(tmp_path / "corners.lib", ".lib tt\n.endl tt\n")

        assert looks_like_section_declaration("tt", corners, 1, reader=_reader(lib))
        _write(lib / "cmp" / "tt", "")
        assert not looks_like_section_declaration("tt", corners, 1, reader=_reader(lib))


def _build_reader(build: str, lib: Path, search_path: SearchPath | None = None) -> LibraryReader:
    return LibraryReader("ltspice", library=LtspiceLibrary(build, lib), search_path=search_path)


class TestOnlyWhatARecordingShows:
    """Each recorded order is followed only for the pairs of places, the
    places and the card head its recordings show; anything else is refused,
    naming the files, rather than settled by the server."""

    def test_ltspice_26_is_not_taken_to_read_a_file_beside_the_deck(
        self, tmp_path: Path, lib: Path
    ):
        # No case shows LTspice 26 reading a file beside the deck for a card in
        # an included file elsewhere (nested/nested_lib_deck reads lib/cmp).
        deck = _write(tmp_path / "d.cir", "")
        included = _write(tmp_path / "inc" / "outer.inc", "")
        beside_deck = _write(tmp_path / "m.bjt", "")

        for head in (".lib", ".include"):
            located = locate_reference(
                included, "m.bjt", _build_reader("LTspice 26", lib), head=head, deck=deck
            )

            assert located.path is None, head
            assert located.refused is not None and str(beside_deck) in located.refused
            assert f"reads a name on {head} from there is not recorded" in located.refused

    def test_ltspice_26_reads_lib_cmp_ahead_of_the_deck_folder_which_is_refused(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "d.cir", "")
        included = _write(tmp_path / "inc" / "outer.inc", "")
        _write(tmp_path / "m.bjt", "")
        in_cmp = _write(lib / "cmp" / "m.bjt", "")

        located = locate_reference(
            included, "m.bjt", _build_reader("LTspice 26", lib), head=".include", deck=deck
        )

        assert located.refused is not None
        assert f"LTspice 26 reads {in_cmp}, the file in lib/cmp" in located.refused

    def test_a_pair_recorded_on_one_head_is_not_taken_for_the_other(
        self, tmp_path: Path, lib: Path
    ):
        # LTspice 26: beside the card before lib/cmp is recorded on .include
        # (beside/beside_cmp), lib/cmp before lib/sub on .lib (probe/probe_c).
        deck = _write(tmp_path / "d.cir", "")
        beside = _write(tmp_path / "m.bjt", "")
        _write(lib / "cmp" / "m.bjt", "")
        reader = _build_reader("LTspice 26", lib)

        assert locate_reference(deck, "m.bjt", reader, head=".include").path == beside
        located = locate_reference(deck, "m.bjt", reader, head=".lib")
        assert located.path is None
        assert located.refused is not None and "on .lib is not recorded" in located.refused

        in_cmp = _write(lib / "cmp" / "p.lib", "")
        _write(lib / "sub" / "p.lib", "")
        assert locate_reference(deck, "p.lib", reader, head=".lib").path == in_cmp
        located = locate_reference(deck, "p.lib", reader, head=".include")
        assert located.path is None
        assert located.refused is not None and "on .include is not recorded" in located.refused

    def test_an_unreachable_search_path_leaves_open_a_file_it_may_come_before(
        self, tmp_path: Path, lib: Path
    ):
        # Where LTspice XVII's search path stands against lib/cmp on .lib is
        # not recorded; against lib/sub it comes after (probe/probe_h).
        deck = _write(tmp_path / "d.cir", "")
        _write(lib / "cmp" / "m.lib", "")
        in_sub = _write(lib / "sub" / "n.lib", "")
        setting = SearchPath(tmp_path / "LTspice.ini", "models")  # no drive: not reachable
        reader = _build_reader("LTspice XVII", lib, setting)

        located = locate_reference(deck, "m.lib", reader, head=".lib")

        assert located.path is None
        assert located.refused is not None
        assert "may search a place before it that the server could not search" in located.refused
        assert locate_reference(deck, "n.lib", reader, head=".lib").path == in_sub

    def test_the_first_word_of_a_lib_path_found_in_two_places_names_no_one_file(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "d.cir", "* d\n.lib m.lib extra\n.op\n.end\n")
        _write(lib / "cmp" / "m.lib", "")
        _write(tmp_path / "m.lib", "")

        findings = lint_deck(
            deck.read_text(),
            deck,
            "ltspice",
            "ltspice",
            library=LtspiceLibrary("LTspice 26", lib),
            search_path=SearchPath(tmp_path / "LTspice.ini", ""),
        )

        (finding,) = [f for f in findings if f["rule_id"] == "lib-section-ltspice"]
        reason = json.dumps(finding)
        assert (
            "'m.lib' alone names a file, though which file LTspice would read for it is not known"
            in reason
        )
        # Spelled as the JSON text spells it, backslashes escaped on Windows.
        assert json.dumps(str(deck.parent / "m.lib"))[1:-1] not in reason

    def test_a_folder_named_like_the_file_is_not_a_file_of_that_name(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "d.cir", "")
        (tmp_path / "amp.lib").mkdir()
        in_sub = _write(lib / "sub" / "amp.lib", "")

        located = locate_reference(deck, "amp.lib", _build_reader("LTspice 26", lib), head=".lib")

        assert located.refused is None
        assert located.path == in_sub

    @pytest.mark.parametrize(
        ("build", "head", "written"),
        [
            # No case shows a card in an included file read from lib/sub, the
            # search path or (LTspice 26) the deck's folder.
            ("LTspice XVII", ".lib", "lib/sub/m.lib"),
            ("LTspice XVII", ".include", "lib/sub/m.lib"),
            ("LTspice 26", ".lib", "lib/sub/m.lib"),
            ("LTspice 26", ".include", "lib/sub/m.lib"),
            ("LTspice 26", ".include", "searchlib/m.lib"),
            ("LTspice XVII", ".include", "searchlib/m.lib"),
        ],
    )
    def test_a_place_not_recorded_for_a_card_in_an_included_file_is_refused(
        self, tmp_path: Path, lib: Path, build: str, head: str, written: str
    ):
        deck = _write(tmp_path / "d.cir", "")
        included = _write(tmp_path / "inc" / "outer.inc", "")
        found = _write(tmp_path / written, "")
        if written.startswith("lib/"):
            found = _write(lib / written.removeprefix("lib/"), "")
        setting = SearchPath(tmp_path / "LTspice.ini", str(tmp_path / "searchlib"))
        reader = _build_reader(build, lib, setting)

        nested = locate_reference(included, "m.lib", reader, head=head, deck=deck)
        top = locate_reference(deck, "m.lib", reader, head=head)

        assert nested.path is None
        assert nested.refused is not None and str(found) in nested.refused
        assert "is not recorded" in nested.refused
        # The same file for a card of the deck itself is read, as recorded.
        assert top.path == found

    def test_lib_cmp_is_read_for_a_card_in_an_included_file_as_recorded(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "d.cir", "")
        included = _write(tmp_path / "inc" / "outer.inc", "")
        in_cmp = _write(lib / "cmp" / "m.bjt", "")

        for build in ("LTspice 26", "LTspice XVII"):
            for head in (".lib",) if build == "LTspice XVII" else (".lib", ".include"):
                located = locate_reference(
                    included, "m.bjt", _build_reader(build, lib), head=head, deck=deck
                )
                assert located.path == in_cmp, (build, head)

    @pytest.mark.parametrize("build", ["LTspice 26", "LTspice XVII"])
    def test_a_live_card_names_the_library_file_only_where_no_unsearched_place_may_come_first(
        self, tmp_path: Path, lib: Path, build: str
    ):
        # LTspice 26, .include in an included file: the search path may come
        # before lib/cmp (unconfirmed there), so with it unreachable which
        # file the build reads is not known. LTspice XVII, .lib: the search
        # path comes after lib/sub (probe/probe_h), so lib/sub is still read.
        work = tmp_path / "work"
        if build == "LTspice 26":
            head, name, folder = ".include", "m.bjt", "cmp"
            _write(work / "inc" / "outer.inc", f"{head} {name}\n")
            card = ".include inc/outer.inc"
        else:
            head, name, folder = ".lib", "m.lib", "sub"
            card = f"{head} {name}"
        _write(work / name, AMP)
        in_library = _write(lib / folder / name, AMP)
        deck = _write(work / "d.cir", f"* d\n{card}\n.op\n.end\n")
        setting = SearchPath(tmp_path / "LTspice.ini", "models")  # no drive: reachable nowhere

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [tmp_path],
            origin=deck,
            dialect="ltspice",
            allow_live_includes=True,
            library=LtspiceLibrary(build, lib),
            search_path=setting,
        )

        (entry,) = [item for item in staged.manifest if item.live]
        (live,) = [o for o in staged.observations if o["code"] == "live_include"]
        if build == "LTspice 26":
            assert entry.path != in_library
            assert str(in_library) not in live["detail"]
            assert live["detail"].startswith(f"Which file {name!r} names is not known")
            assert "Library Search Path" in live["detail"]
        else:
            assert entry.path == in_library
            assert f"reads {in_library}, the file in its library" in live["detail"]

    def test_a_live_card_naming_the_library_file_says_what_was_not_searched(
        self, tmp_path: Path, lib: Path
    ):
        work = tmp_path / "work"
        included = _write(work / "inc" / "outer.inc", ".include m.bjt\n")
        _write(work / "m.bjt", AMP)
        in_cmp = _write(lib / "cmp" / "m.bjt", AMP)
        deck = _write(work / "d.cir", "* d\n.include inc/outer.inc\n.op\n.end\n")
        library = LtspiceLibrary("LTspice 26", lib)
        setting = SearchPath(tmp_path / "LTspice.ini")  # the settings file was not read
        located = locate_reference(
            included,
            "m.bjt",
            LibraryReader("ltspice", library=library, search_path=setting),
            head=".include",
            deck=deck,
        )
        assert located.build_reads == in_cmp and located.not_searched

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [tmp_path],
            origin=deck,
            dialect="ltspice",
            allow_live_includes=True,
            library=library,
            search_path=setting,
        )

        (live,) = [o for o in staged.observations if o["code"] == "live_include"]
        assert f"reads {in_cmp}, the file in its library" in live["detail"]
        for sentence in located.not_searched:
            assert f"Not searched: {sentence}." in live["detail"]

    @pytest.mark.parametrize("both", [False, True])
    def test_a_refused_name_with_a_folder_is_not_passed_as_written_with_live_includes(
        self, tmp_path: Path, lib: Path, both: bool
    ):
        # LTspice 26 does not search for a name with a folder: passing it as
        # written would read nothing the server named.
        work = tmp_path / "work"
        _write(work / "inc" / "outer.inc", ".lib deep/x.lib\n")
        _write(work / "deep" / "x.lib", AMP)
        if both:
            _write(work / "inc" / "deep" / "x.lib", AMP)
        deck = _write(work / "d.cir", "* d\n.include inc/outer.inc\n.op\n.end\n")
        library = LtspiceLibrary("LTspice 26", lib)
        setting = SearchPath(tmp_path / "LTspice.ini", "")
        profile = SemanticProfile.of(
            Producer("ltspice", None, None), None, library=library, search_path=setting
        )

        messages = []
        for live in (False, True):
            with pytest.raises(DeckStagingError) as refused:
                stage_deck(
                    deck,
                    tmp_path / f"stage{live}",
                    [tmp_path],
                    origin=deck,
                    dialect="ltspice",
                    allow_live_includes=live,
                    library=library,
                    search_path=setting,
                )
            assert refused.value.code == "include_unstaged"
            messages.append(str(refused.value))
        findings = lint_deck(
            deck.read_text(), deck, "ltspice", "ltspice", library=library, search_path=setting
        )
        (finding,) = [f for f in findings if f["rule_id"] == "include-not-read"]
        messages.append(finding["evidence"]["reason"])
        (missing,) = parse_netlist_graph(deck, reader=profile).missing_includes
        messages.append(missing.reason)
        with pytest.raises(NetlistError) as hierarchy:
            load_hierarchy(str(deck), None, profile, simulator_roots=[lib])
        messages.append(str(hierarchy.value))

        for message in messages:
            assert str(work / "deep" / "x.lib") in message, message
            assert "allow_live_includes" not in message, message


@dataclass(frozen=True)
class Layout:
    """One card and where files of its name are, and what each recorded build
    reads for it by the recorded tables: "library", "beside" (beside the
    deck), "search_path" (the file found there), "refused" (the server
    names every file and settles none) or None (no file found). ``nested``
    puts the card in ``work/inc/outer.inc``, which the deck includes."""

    head: str
    name: str
    files: tuple[str, ...]
    answers: dict[str, str | None]
    nested: bool = False


LAYOUTS = {
    "only_in_lib_sub": Layout(
        ".lib", "amp.lib", ("lib/sub/amp.lib",), {"26": "library", "XVII": "library"}
    ),
    "only_beside": Layout(
        ".lib", "amp.lib", ("work/amp.lib",), {"26": "beside", "XVII": "beside"}
    ),
    # XVII reads lib/sub ahead of the file beside the deck (beside/beside_sub).
    "beside_and_in_lib_sub": Layout(
        ".lib",
        "amp.lib",
        ("work/amp.lib", "lib/sub/amp.lib"),
        {"26": "beside", "XVII": "refused"},
    ),
    "only_in_lib_root": Layout(".lib", "amp.lib", ("lib/amp.lib",), {"26": None, "XVII": None}),
    "name_with_a_folder": Layout(
        ".lib", "sub/amp.lib", ("lib/sub/amp.lib",), {"26": None, "XVII": None}
    ),
    "only_in_a_search_path_folder": Layout(
        ".lib",
        "amp.lib",
        ("work/searchlib/amp.lib",),
        {"26": "search_path", "XVII": "search_path"},
    ),
    # No case shows LTspice 26 reading the deck's folder for a card in an
    # included file; XVII does on .include (nested/nested_lib_deck).
    "beside_the_deck_for_an_included_card": Layout(
        ".include", "amp.lib", ("work/amp.lib",), {"26": "refused", "XVII": "beside"}, nested=True
    ),
}


class TestEveryRouteGivesOneAnswer:
    """Staging (``run_experiments``, ``verify_circuit``'s preflight), the
    lint, the hierarchy (``inspect``), the netlist graph (comparison) and the
    reading of the staged copies (instance targeting) name the same file for
    one card, on each recorded build."""

    @pytest.mark.parametrize("layout", sorted(LAYOUTS))
    @pytest.mark.parametrize("build", ["LTspice 26", "LTspice XVII"])
    def test_each_reader_reads_the_file_the_build_reads(
        self, tmp_path: Path, lib: Path, build: str, layout: str
    ):
        case = LAYOUTS[layout]
        answer = case.answers[build.removeprefix("LTspice ")]
        for written in case.files:
            _write(tmp_path / written, AMP)
        card = f"{case.head} {case.name}\n"
        if case.nested:
            _write(tmp_path / "work" / "inc" / "outer.inc", card)
            card = ".include inc/outer.inc\n"
        deck = _write(
            tmp_path / "work" / "d.cir", f"* d\n{card}V1 a 0 1\nX1 a b amp\nR1 b 0 1k\n.op\n.end\n"
        )
        library = LtspiceLibrary(build, lib)
        setting = SearchPath(tmp_path / "LTspice.ini", str(tmp_path / "work" / "searchlib"))
        profile = SemanticProfile.of(
            Producer("ltspice", None, None), None, library=library, search_path=setting
        )
        target = {
            "library": (lib / "sub" / "amp.lib").resolve(),
            "beside": (tmp_path / "work" / "amp.lib").resolve(),
            "search_path": (tmp_path / "work" / "searchlib" / "amp.lib").resolve(),
        }.get(answer or "")

        def stage() -> StagedDeck:
            return stage_deck(
                deck,
                tmp_path / "stage",
                [tmp_path],
                origin=deck,
                dialect="ltspice",
                simulator_roots=[lib],
                library=library,
                search_path=setting,
            )

        if target is None:
            with pytest.raises(DeckStagingError) as caught:
                stage()
            assert caught.value.code == "include_unstaged"
            # A refusal names every file of the name, and a missing name none.
            message = str(caught.value)
            named = [str(tmp_path / written) in message for written in case.files]
            assert named == [answer == "refused"] * len(case.files)
        else:
            staged = stage()
            (entry,) = [item for item in staged.manifest if item.path == target]
            assert entry.staged_path is not None
            # The staged copies are read without a library, as targeting reads them.
            copies = load_hierarchy(
                str(staged.staged_deck),
                None,
                SemanticProfile.of(Producer("ltspice", None, None), None),
            )
            assert entry.staged_path.resolve() in {item.path.resolve() for item in copies.inputs}

        findings = lint_deck(
            deck.read_text(), deck, "ltspice", "ltspice", library=library, search_path=setting
        )
        assert ("include-not-read" in {f["rule_id"] for f in findings}) == (target is None)

        graph = parse_netlist_graph(deck, reader=profile)
        assert (graph.missing_includes == ()) == (target is not None)

        if target is None:
            with pytest.raises(NetlistError):
                load_hierarchy(str(deck), None, profile, simulator_roots=[lib])
        else:
            hierarchy = load_hierarchy(str(deck), None, profile, simulator_roots=[lib])
            assert target in {item.path.resolve() for item in hierarchy.inputs}


# ---------------------------------------------------------------------------
# What a reader says when no file is read
# ---------------------------------------------------------------------------


class TestReplies:
    @pytest.mark.parametrize(
        ("family", "card"),
        [("ltspice", ".lib sub/amp.lib"), ("ngspice", ".include models/x.inc")],
    )
    def test_a_missing_name_with_a_folder_names_the_file_and_the_cards_folder(
        self, tmp_path: Path, family: str, card: str, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "kiltpsa")
        deck = _write(tmp_path / "work" / "d.cir", f"* d\nR1 a 0 1k\n{card}\n.op\n.end\n")
        name = card.split()[1]
        said = (
            f"no file {deck.parent / name} exists: {name!r} is read from {deck.parent}, "
            "the folder of the file that holds the card"
        )
        mode = "kiltpsa" if family == "ngspice" else None
        profile = SemanticProfile.of(Producer(family, None, None), mode)

        with pytest.raises(DeckStagingError) as refused:
            stage_deck(deck, tmp_path / "stage", None, origin=deck, dialect=family)
        with pytest.raises(NetlistError) as hierarchy:
            load_hierarchy(str(deck), None, profile)
        (missing,) = parse_netlist_graph(deck, reader=profile).missing_includes
        findings = lint_deck(deck.read_text(), deck, family, family, ngbehavior=mode)

        assert said in str(refused.value)
        assert said in str(hierarchy.value)
        assert said in missing.reason
        (finding,) = [f for f in findings if f["rule_id"] == "include-not-read"]
        assert said in finding["evidence"]["reason"]
        assert finding["evidence"]["looked"] == [str(deck.parent)]

    def test_a_missing_bare_name_on_ltspice_says_where_it_looked_and_the_ways_on(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib NoSuch.lib\n.op\n.end\n")

        with pytest.raises(DeckStagingError) as refused:
            stage_deck(
                deck,
                tmp_path / "stage",
                None,
                origin=deck,
                dialect="ltspice",
                library=LtspiceLibrary("LTspice 26", lib),
            )

        assert refused.value.code == "include_unstaged"
        message = str(refused.value)
        assert (
            "no file 'NoSuch.lib' is in the folders LTspice 26 reads it from "
            f"({deck.parent}, {lib / 'cmp'}, {lib / 'sub'})"
        ) in message
        assert "Not searched" not in message
        assert "name it by its full path" in message
        assert message.endswith(
            "or pass allow_live_includes: true to pass the card to LTspice as written."
        )

    def test_a_missing_bare_name_on_ngspice_says_the_only_folder_looked_in(self, tmp_path: Path):
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib NoSuch.lib\n.op\n.end\n")

        with pytest.raises(DeckStagingError) as refused:
            stage_deck(deck, tmp_path / "stage", None, origin=deck, dialect="ngspice")

        message = str(refused.value)
        assert f"exists in {deck.parent}, the folder of the file that holds the card" in message
        assert "name it by its full path" in message
        assert "allow_live_includes" not in message

    def test_a_live_bare_name_found_nowhere_is_left_as_written(self, tmp_path: Path, lib: Path):
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib NoSuch.lib\n.op\n.end\n")

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            None,
            origin=deck,
            dialect="ltspice",
            allow_live_includes=True,
            library=LtspiceLibrary("LTspice 26", lib),
        )

        assert ".lib NoSuch.lib\n" in staged.staged_deck.read_text()
        (live,) = [o for o in staged.observations if o["code"] == "live_include"]
        assert live["detail"].startswith(
            "The server found no file 'NoSuch.lib' where LTspice 26 looks for it, so the card "
            "is passed to LTspice as written"
        )
        assert live["evidence"]["looked"] == [str(deck.parent), str(lib / "cmp"), str(lib / "sub")]
        (entry,) = [item for item in staged.manifest if item.live]
        assert entry.reason is not None
        assert "is in the folders LTspice 26 reads it from" in entry.reason

    @pytest.mark.parametrize("library_first", [False, True])
    def test_a_live_name_the_server_refused_names_the_file_only_where_a_recording_shows_it(
        self, tmp_path: Path, lib: Path, monkeypatch: pytest.MonkeyPatch, library_first: bool
    ):
        given = replace(
            GIVEN,
            recorded=frozenset(),
            library_first=frozenset({(SUB, CARD)} if library_first else set()),
        )
        monkeypatch.setitem(BARE_NAME_SEARCH, "LTspice 26", {".lib": given, ".include": given})
        in_library = _write(lib / "sub" / "amp.lib", AMP)
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib amp.lib\n.op\n.end\n")
        _write(deck.parent / "amp.lib", AMP)

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            None,
            origin=deck,
            dialect="ltspice",
            allow_live_includes=True,
            library=LtspiceLibrary("LTspice 26", lib),
        )

        assert ".lib amp.lib\n" in staged.staged_deck.read_text()
        (live,) = [o for o in staged.observations if o["code"] == "live_include"]
        (entry,) = [item for item in staged.manifest if item.live]
        if library_first:
            assert live["detail"].startswith(
                f"'amp.lib' is passed to LTspice as written; LTspice 26 reads {in_library}, "
                "the file in its library"
            )
            assert entry.path == in_library
        else:
            assert live["detail"].startswith(
                "Which file 'amp.lib' names is not known, so the card"
            )

    def test_a_lib_path_whose_first_word_is_a_library_file_names_where_it_was_found(
        self, tmp_path: Path, lib: Path, given_order: BareNameSearch
    ):
        found = _write(lib / "cmp" / "standard.bjt", ".model 2N3904 NPN\n")
        deck = _write(tmp_path / "work" / "d.cir", "* d\n.lib standard.bjt extra\n.op\n.end\n")

        with pytest.raises(DeckStagingError) as refused:
            stage_deck(
                deck,
                tmp_path / "stage",
                None,
                origin=deck,
                dialect="ltspice",
                library=LtspiceLibrary("LTspice 26", lib),
            )

        message = str(refused.value)
        assert f"'standard.bjt' alone names a file ({found})" in message
        # Left live, LTspice would read the whole text as one name, which the
        # server found no file for either, so the live option is not offered.
        assert "allow_live_includes" not in message

    def test_an_include_not_read_is_a_warning_and_the_model_check_stands_down(
        self, tmp_path: Path, lib: Path
    ):
        deck = _write(
            tmp_path / "d.cir", "* d\n.include standard.bjt\nQ1 c b 0 NoSuchModel\n.op\n.end\n"
        )

        findings = lint_deck(
            deck.read_text(),
            deck,
            "ltspice",
            "ltspice",
            library=LtspiceLibrary("LTspice 26", lib),
        )

        rules = {f["rule_id"]: f for f in findings}
        assert "model-missing" not in rules
        assert rules["include-not-read"]["severity"] == "warning"
        assert (
            "is in the folders LTspice 26 reads it from"
            in rules["include-not-read"]["evidence"]["reason"]
        )


@pytest.mark.parametrize("build", rec.BUILDS)
def test_each_build_looks_for_a_bare_name_where_its_recording_shows(build: str):
    """Each recorded build has an entry for both card heads it was recorded
    with; what each holds is checked case by case against the recordings
    (``tests/test_recorded_library_names.py``)."""
    behaviour = rec.CASES.behaviours["deck-library-names"]
    if behaviour.pending:
        pytest.skip(f"deck-library-names is not recorded yet: {behaviour.pending}")
    library = ltspice_library_of(rec.launcher(build))
    assert library is not None and library.build is not None
    for table in (BARE_NAME_SEARCH, FOLDER_NAME_SEARCH):
        entry = table[library.build]
        assert entry is not None and set(entry) == {".lib", ".include"}, build


class TestEntryPoints:
    """Each tool that reads a deck asks the build the session runs for its
    library: a missing bare name names that build's library as not searched,
    where a reader given no library says it was not looked up."""

    @pytest.fixture
    def session(
        self, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[SessionState, Path]:
        """A session running LTspice 26, and the library it keeps in the user profile."""
        home = work_dir / "home"
        library = home / "AppData" / "Local" / "LTspice" / "lib"
        (library / "sub").mkdir(parents=True)
        # expanduser reads USERPROFILE on Windows and HOME elsewhere.
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setattr(wsl_mod, "is_wsl", lambda: False)
        program = stand_in_windows_program(
            work_dir / "programs" / "ADI" / "LTspice.exe", "26.0.2.0"
        )
        # Named as spicelib's class is: the run's dialect is read from the name.
        family = type("LTspice", (RecordingLTspice,), {})
        family.create_from(str(program))
        return SessionState.create(config, {"ltspice": family}, []), library.resolve()

    @pytest.fixture
    def deck(self, work_dir: Path) -> Path:
        return _write(
            work_dir / "d.cir", "* d\nV1 in 0 1\nR1 in 0 1k\n.lib NoSuch.lib\n.op\n.end\n"
        )

    @staticmethod
    def _searched(deck: Path, library: Path) -> str:
        return (
            "no file 'NoSuch.lib' is in the folders LTspice 26 reads it from "
            f"({deck.parent}, {library / 'cmp'}, {library / 'sub'})"
        )

    async def test_run_experiments_stages_against_the_library_of_the_build_it_runs(
        self, session: tuple[SessionState, Path], deck: Path
    ):
        state, library = session
        is_error, data = await submit_experiment(
            state,
            {
                "request_id": "library",
                "circuits": [{"path": str(deck), "id": "dut"}],
                "execution": {"wait_s": 30, "simulator": "ltspice"},
                "lint": "off",
            },
        )

        assert not is_error
        (failure,) = data["failures"]
        assert failure["code"] == "include_unstaged"
        assert self._searched(deck, library) in failure["message"]

    async def test_the_lint_of_a_live_card_names_the_users_folder_not_the_staging_one(
        self, session: tuple[SessionState, Path], deck: Path
    ):
        state, library = session
        _is_error, data = await submit_experiment(
            state,
            {
                "request_id": "lint",
                "circuits": [{"path": str(deck), "id": "dut"}],
                "execution": {"wait_s": 30, "simulator": "ltspice"},
                "lint": "warn",
                "allow_live_includes": True,
            },
        )

        (lint,) = data["lint"]
        (finding,) = lint["findings"]
        assert finding["rule_id"] == "include-not-read"
        # The entry states once the file its findings are in.
        assert lint["file"] == str(deck)
        evidence = finding["evidence"]
        assert self._searched(deck, library) in evidence["reason"]
        assert evidence["looked"] == [str(deck.parent), str(library / "cmp"), str(library / "sub")]
        assert ".ltspice-mcp" not in json.dumps(evidence)

    async def test_verify_circuit_gives_the_library_record_a_run_gives(
        self,
        session: tuple[SessionState, Path],
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        given_order: BareNameSearch,
    ):
        """A name found in two folders of the library, by the check, by the
        run, and by the Python API's check: each card, its line, the file read,
        the folders looked in and the file of the name that is not read."""
        state, library = session
        read, other = (_write(library / at / "amp.lib", AMP) for at in ("sub", "cmp"))
        deck = _amp_deck(work_dir / "work")

        verified = await dispatched(state, "verify_circuit", path=str(deck), checks=["preflight"])
        of_api = await asyncio.to_thread(
            lambda: SyncApi(state).verify_circuit(path=str(deck), checks=["preflight"])
        )
        _is_error, receipt = await submit_experiment(
            state,
            {
                "request_id": "library-record",
                "circuits": [{"path": str(deck), "id": "dut"}],
                "execution": {"wait_s": 30, "simulator": "ltspice"},
            },
        )

        (observed,) = (o for o in receipt["observations"] if o["code"] == "library_file_read")
        record = verified["library_files_read"]
        assert record["build"] == "LTspice 26"
        assert record["read"] == [
            {
                "file": str(deck),
                "line": 2,
                "reference": "amp.lib",
                "path": str(read),
                "looked": [str(deck.parent), str(library / "sub")],
                "others": [str(other)],
            }
        ]
        assert record == of_api["library_files_read"] == observed["evidence"]

    @staticmethod
    def _nested(work_dir: Path, deck_tail: str = "") -> tuple[Path, Path]:
        """A deck that reaches ``inner.inc`` through the staged ``models/outer.inc``."""
        deck = _write(
            work_dir / "nested.cir",
            "* d\n.include models/outer.inc\nV1 in 0 1\nX1 in out amp\nR2 out 0 1k\n"
            f"{deck_tail}.op\n.end\n",
        )
        _write(work_dir / "models" / "outer.inc", ".include inner.inc\n")
        inner = _write(work_dir / "models" / "inner.inc", AMP)
        return deck, inner

    @staticmethod
    async def _lint_after(
        state: SessionState,
        deck: Path,
        monkeypatch: pytest.MonkeyPatch,
        change: typing.Callable[[], object],
    ) -> tuple[bool, dict[str, typing.Any]]:
        """The run of ``deck`` with lint on, where ``change`` alters the user's
        files once staging has copied them, before the lint reads the deck."""
        staged = run_preflight.stage_deck

        def stage_then_change(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            result = staged(*args, **kwargs)
            change()
            return result

        monkeypatch.setattr(run_preflight, "stage_deck", stage_then_change)
        return await submit_experiment(
            state,
            {
                "request_id": "frozen",
                "circuits": [{"path": str(deck), "id": "dut"}],
                "execution": {"wait_s": 30, "simulator": "ltspice"},
                "lint": "block",
            },
        )

    @staticmethod
    def _rule_ids(data: dict[str, typing.Any]) -> set[str]:
        return {
            finding["rule_id"] for lint in data.get("lint", []) for finding in lint["findings"]
        }

    async def test_the_lint_reads_a_nested_staged_file_from_its_copy_not_the_edited_file(
        self,
        session: tuple[SessionState, Path],
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        state, _library = session
        deck, inner = self._nested(work_dir)

        is_error, data = await self._lint_after(
            state,
            deck,
            monkeypatch,
            lambda: inner.write_text(f".include gone.inc\n{AMP}", encoding="utf-8"),
        )

        assert not is_error
        assert not data.get("failures")
        assert not self._rule_ids(data) & {"include-not-read", "model-missing"}

    async def test_the_lint_reads_a_nested_staged_file_from_its_copy_once_the_file_is_gone(
        self,
        session: tuple[SessionState, Path],
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        state, _library = session
        deck, inner = self._nested(work_dir)

        is_error, data = await self._lint_after(state, deck, monkeypatch, inner.unlink)

        assert not is_error
        assert not data.get("failures")
        assert not self._rule_ids(data) & {"include-not-read", "model-missing"}

    async def test_a_deck_whose_nested_files_are_all_staged_has_known_top_level_nodes(
        self,
        session: tuple[SessionState, Path],
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # A .save of a node no staged file connects is read as absent, which
        # needs every file the deck reaches to be a staged copy.
        state, _library = session
        deck, _inner = self._nested(work_dir, ".save V(gone)\n.meas op x find V(gone)\n")

        _is_error, data = await self._lint_after(state, deck, monkeypatch, lambda: None)

        assert "save-meas-coverage" in self._rule_ids(data)

    async def test_the_inspect_hierarchy_reads_with_the_library_of_the_build_it_names(
        self, session: tuple[SessionState, Path], deck: Path
    ):
        state, library = session
        reply = await evaluate_inspect(
            InspectInput.model_validate(
                {"queries": [{"kind": "hierarchy", "path": str(deck), "simulator": "ltspice"}]}
            ),
            state,
        )

        (result,) = reply["results"]
        assert self._searched(deck, library) in result["error"]["message"]

    def test_verify_reads_with_the_library_of_the_session_build(
        self, session: tuple[SessionState, Path]
    ):
        # verify_circuit's compare and export check read every deck with this
        # reader; a comparison reply carries no include's reason to assert on.
        state, library = session

        reader = session_reader(state)

        assert reader.library == LtspiceLibrary("LTspice 26", library)


class TestStagedFilesAreKnownHoweverSpelled:
    """The lint names the user's file for a staged one when the staging
    folder is reached by another spelling than the one staging gave it."""

    @staticmethod
    def _lint(state: SessionState, work_dir: Path, staging_root: Path) -> list[dict[str, typing.Any]]:
        """Stage and lint a deck whose staged ``models/outer.inc`` holds a card
        left as written, with the function ``run_experiments`` does it with."""
        deck = _write(work_dir / "src" / "d.cir", "* d\n.include models/outer.inc\n.op\n.end\n")
        _write(work_dir / "src" / "models" / "outer.inc", "R1 in 0 1k\n.lib NoSuch.lib\n")
        return run_preflight.preflight_deck(
            state,
            deck,
            origin=deck,
            staging_root=staging_root,
            simulator=LTspice,
            reader=Producer("ltspice", None, None),
            ngbehavior=None,
            allow_live_includes=True,
        ).findings

    def _assert_names_the_users_file(
        self, findings: list[dict[str, typing.Any]], work_dir: Path
    ) -> None:
        (finding,) = [f for f in findings if f["rule_id"] == "include-not-read"]
        assert finding["at"]["file"] == str(work_dir / "src" / "models" / "outer.inc")
        assert finding["evidence"]["looked"] == [str(work_dir / "src" / "models")]

    def test_a_staging_folder_behind_a_symbolic_link(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        real = work_dir / "real"
        real.mkdir()
        link = work_dir / "linked"
        symlink_or_skip(link, real, target_is_directory=True)

        findings = self._lint(state_with_sim, work_dir, link / "stage")

        self._assert_names_the_users_file(findings, work_dir)

    def test_a_staging_folder_spelled_through_a_parent_step(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        (work_dir / "detour").mkdir()

        findings = self._lint(state_with_sim, work_dir, work_dir / "detour" / ".." / "stage")

        self._assert_names_the_users_file(findings, work_dir)
