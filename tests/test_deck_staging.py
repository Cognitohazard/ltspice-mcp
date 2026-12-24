"""Dependency-manifest staging and platform routing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.lib import deck_staging, wsl
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    resolve_experiment_paths,
    stage_deck,
    verify_staged_manifest,
)
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.simulator import simulator_library_roots
from tests.conftest import symlink_or_skip


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")
    return path


class TestManifestWalk:
    def test_walks_three_include_levels(self, tmp_path: Path):
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.include "a.inc"\n.op\n.end\n')
        _write(root / "a.inc", '.include "b.inc"\n')
        _write(root / "b.inc", '.include "c.inc"\n')
        _write(root / "c.inc", ".param x=1\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert {entry.path.name for entry in staged.manifest} == {
            "deck.cir",
            "a.inc",
            "b.inc",
            "c.inc",
        }

    def test_origin_is_snapshotted_and_digested_beside_the_deck(self, tmp_path: Path):
        """The file the deck was generated from is a source like any other.

        A netlist exported from a schematic describes the schematic only until
        the schematic is edited, and the export on disk does not change when it
        is. Recording the origin is what lets a later reader tell the two apart.
        """
        root = tmp_path / "root"
        schematic = _write(root / "amp.asc", "Version 4\nSYMATTR Value 1k\n")
        deck = _write(root / "amp.net", "V1 in 0 1\nR1 in 0 1k\n.op\n.end\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=schematic, dialect=None)

        entry = next(item for item in staged.manifest if item.path == schematic.resolve())
        assert entry.staged and not entry.live
        assert entry.sha256 == deck_staging.sha256_file(schematic)
        assert entry.staged_path is not None
        assert entry.staged_path.read_bytes() == schematic.read_bytes()
        assert staged.origin_sha256 == entry.sha256
        # The origin is not part of the deck the simulator reads, so it must not
        # arrive as an include a variation would try to edit.
        assert schematic not in {included.source for included in staged.includes}

        schematic.write_text("Version 4\nSYMATTR Value 2k\n")
        assert [item["code"] for item in verify_staged_manifest(staged.manifest)] == [
            "source_modified_after_staging"
        ]

    def test_origin_equal_to_the_deck_records_one_entry(self, tmp_path: Path):
        """A hand-written deck is its own origin; it must not be listed twice."""
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", ".op\n.end\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert [entry.path for entry in staged.manifest] == [deck.resolve()]
        assert staged.origin_sha256 == staged.sha256

    def test_outside_allowed_root_fails_closed(self, tmp_path: Path):
        root = tmp_path / "root"
        outside = _write(tmp_path / "outside.inc", ".param x=1\n")
        deck = _write(root / "deck.cir", f'* deck\n.include "{outside}"\n.op\n.end\n')

        with pytest.raises(DeckStagingError, match="outside allowed roots"):
            stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

    def test_with_no_sandbox_every_file_the_deck_reaches_is_staged(self, tmp_path: Path):
        """A library beside the deck's folder, one reached through it, and one
        named by an absolute path are all copied and hashed, and the staged
        deck reads the copies."""
        models = tmp_path / "models"
        top = _write(models / "top.lib", ".include sub.inc\n")
        sub = _write(models / "sub.inc", ".model D D\n")
        other = _write(tmp_path / "vendor" / "other.inc", ".param x=1\n")
        deck = _write(
            tmp_path / "bench" / "deck.cir",
            f'V1 a 0 1\n.include ../models/top.lib\n.include "{other}"\n.op\n.end\n',
        )

        staged = stage_deck(deck, tmp_path / "stage", None, origin=deck, dialect=None)

        by_source = {entry.path: entry for entry in staged.manifest}
        for source in (deck, top, sub, other):
            entry = by_source[source.resolve()]
            assert entry.staged and not entry.live, source
            assert entry.sha256 == hashlib.sha256(source.read_bytes()).hexdigest(), source
            assert entry.staged_path is not None and entry.staged_path.is_file(), source
        # The copies that name a file are rewritten to read its copy; the others are not.
        staged_top, staged_sub = (by_source[path.resolve()].staged_path for path in (top, sub))
        assert staged_top is not None and staged_top.read_text() == f".include {staged_sub}\n"
        for source in (sub, other):
            staged_path = by_source[source.resolve()].staged_path
            assert staged_path is not None and staged_path.read_bytes() == source.read_bytes()
        assert not staged.observations
        text = staged.staged_deck.read_text(encoding="utf-8")
        assert str(models) not in text and str(other) not in text

    def test_allow_live_include_marks_manifest_and_observation(self, tmp_path: Path):
        root = tmp_path / "root"
        outside = _write(tmp_path / "outside.inc", ".param x=1\n")
        deck = _write(root / "deck.cir", f'* deck\n.include "{outside}"\n.op\n.end\n')

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [root],
            origin=deck,
            dialect=None,
            allow_live_includes=True,
        )

        live = [entry for entry in staged.manifest if entry.live]
        assert len(live) == 1
        assert live[0].path == outside.resolve()
        assert any(item["code"] == "live_include" for item in staged.observations)

    def test_the_source_layout_is_preserved_and_each_card_names_its_copy_in_full(
        self, tmp_path: Path
    ):
        """The staged tree mirrors the source layout, and every card names
        its copy by its full path: the root deck is copied out to the
        simulator's output folder without its siblings, and a relative name in
        an included file would be looked for in the simulator's working folder
        first."""
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.include "models/device.lib"\n.op\n.end\n')
        _write(root / "models" / "device.lib", '.include "params.inc"\n.model DFAST D\n')
        _write(root / "models" / "params.inc", ".param x=1\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        staged_lib = staged.staged_deck.parent / "models" / "device.lib"
        assert staged_lib.is_file()
        assert staged.text == staged.staged_deck.read_text()

        # Line 1 is the deck's title.
        reference = staged.staged_deck.read_text().splitlines()[1].split()[1].strip('"')
        assert Path(reference).is_absolute()
        assert Path(reference).resolve() == staged_lib.resolve()

        # So does the card of a file deeper in the bundle.
        nested = staged_lib.read_text().splitlines()[0].split()[1].strip('"')
        assert nested == str(staged_lib.parent.resolve() / "params.inc")
        assert Path(nested).is_file()

    def test_lib_section_is_recorded(self, tmp_path: Path):
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.lib "models.lib" TT\n.op\n.end\n')
        _write(root / "models.lib", ".lib TT\n.model DFAST D\n.endl TT\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert any(
            entry.path.name == "models.lib" and entry.section == "TT" for entry in staged.manifest
        )

    def test_include_cycle_is_bounded(self, tmp_path: Path):
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.include "a.inc"\n.op\n.end\n')
        _write(root / "a.inc", '.include "deck.cir"\n')

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert [entry.path.name for entry in staged.manifest].count("deck.cir") == 1
        assert [entry.path.name for entry in staged.manifest].count("a.inc") == 1

    def test_symlink_escape_is_rejected(self, tmp_path: Path):
        root = tmp_path / "root"
        outside = _write(tmp_path / "outside.inc", ".param x=1\n")
        root.mkdir()
        symlink_or_skip(root / "escape.inc", outside)
        deck = _write(root / "deck.cir", '* deck\n.include "escape.inc"\n.op\n.end\n')

        with pytest.raises(DeckStagingError, match="outside allowed roots"):
            stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

    def test_duplicate_includes_copy_once(self, tmp_path: Path):
        root = tmp_path / "root"
        deck = _write(
            root / "deck.cir",
            '* deck\n.include "shared.inc"\n.include "shared.inc"\n.op\n.end\n',
        )
        shared = _write(root / "shared.inc", ".param x=1\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert sum(entry.path == shared.resolve() for entry in staged.manifest) == 1

    def test_quoted_and_windows_path_tokens_are_supported(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        root = tmp_path / "root"
        quoted = _write(root / "models with spaces" / "quoted.lib", ".model DQ D\n")
        windows = _write(root / "windows.lib", ".model DW D\n")
        deck = _write(
            root / "deck.cir",
            "* deck\n"
            '.include "models with spaces/quoted.lib"\n'
            '.include "C:\\vendor\\windows.lib"\n'
            ".op\n.end\n",
        )
        original = deck_staging._join_reference

        def resolve(parent: Path, raw: str) -> Path:
            if raw.startswith("C:\\"):
                return windows
            return original(parent, raw)

        monkeypatch.setattr(deck_staging, "_join_reference", resolve)

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert {quoted.resolve(), windows.resolve()} <= {entry.path for entry in staged.manifest}

    def test_source_change_after_manifest_does_not_change_staged_copy(self, tmp_path: Path):
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.include "value.inc"\n.op\n.end\n')
        included = _write(root / "value.inc", ".param x=1\n")
        original_deck = deck.read_bytes()
        original_include = included.read_bytes()
        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)
        staged_include = next(
            entry.staged_path for entry in staged.manifest if entry.path == included.resolve()
        )
        included.write_text(".param x=2\n")

        observations = verify_staged_manifest(staged.manifest)

        assert staged_include is not None
        assert staged_include.read_text() == ".param x=1\n"
        assert staged.source_contents[deck.resolve()] == original_deck
        assert staged.source_contents[included.resolve()] == original_include
        assert staged.staged_deck.read_bytes() != original_deck
        assert any(item["code"] == "source_modified_after_staging" for item in observations)


class TestPlatformRouting:
    def test_wsl_ltspice_uses_windows_native_staging_and_output(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        windows = tmp_path / "mnt" / "c" / "temp"
        windows.mkdir(parents=True)
        monkeypatch.setattr(wsl, "is_wsl", lambda: True)
        monkeypatch.setattr(wsl, "get_windows_output_dir", lambda: windows)

        paths = resolve_experiment_paths(tmp_path, "exp1", "dut", LTspice)

        assert paths.staging_root.is_relative_to(windows)
        assert paths.output_folder.is_relative_to(windows)

    def test_wsl_ltspice_without_windows_dir_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(wsl, "is_wsl", lambda: True)
        monkeypatch.setattr(wsl, "get_windows_output_dir", lambda: None)

        with pytest.raises(DeckStagingError, match="Windows-native"):
            resolve_experiment_paths(tmp_path, "exp1", "dut", LTspice)

    def test_wsl_ngspice_keeps_linux_staging(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(wsl, "is_wsl", lambda: True)
        monkeypatch.setattr(
            wsl,
            "get_windows_output_dir",
            lambda: pytest.fail("ngspice must not request a Windows temp directory"),
        )

        paths = resolve_experiment_paths(
            tmp_path,
            "exp1",
            "dut",
            NGspiceSimulator,
        )

        # The staged decks sit inside the job's own run directory: they are
        # part of what the run produced, and on the Windows-native route they
        # have to share a filesystem with the output anyway.
        assert paths.output_folder == tmp_path / ".ltspice-mcp" / "runs"
        assert paths.staging_root == (
            tmp_path / ".ltspice-mcp" / "runs" / "exp1" / "staged" / "dut"
        )


class TestFoundryPdkShapes:
    """Staging shapes that only real foundry PDKs exercise.

    Modelled on sky130/gf180: a sectioned corner library named ``*.lib.spice``,
    a device model five include levels below the deck, and the library living
    under a different allowed root than the deck.
    """

    @staticmethod
    def _pdk(tmp_path: Path) -> tuple[Path, Path]:
        pdk = tmp_path / "pdk"
        # Corner sections declared with a bare ``.lib <name>`` inside a file
        # whose final suffix is ``.spice`` — the near-universal PDK naming.
        _write(
            pdk / "models.lib.spice",
            '.lib tt\n.include "corners/tt.spice"\n.endl\n'
            '.lib ss\n.include "corners/ss.spice"\n.endl\n',
        )
        _write(pdk / "corners" / "tt.spice", '.include "../devices/nfet__tt.corner.spice"\n')
        _write(pdk / "corners" / "ss.spice", '.include "../devices/nfet__ss.corner.spice"\n')
        _write(pdk / "devices" / "nfet__tt.corner.spice", '.include "nfet.pm3.spice"\n')
        _write(pdk / "devices" / "nfet__ss.corner.spice", '.include "nfet.pm3.spice"\n')
        _write(pdk / "devices" / "nfet.pm3.spice", ".model nfet nmos level=8\n")
        return pdk, pdk / "models.lib.spice"

    def test_sectioned_library_declarations_are_not_files(self, tmp_path: Path):
        """``.lib tt`` inside a ``*.lib.spice`` declares a section. Reading it
        as a filename fails every real PDK corner selection."""
        root = tmp_path / "root"
        pdk, lib = self._pdk(tmp_path)
        deck = _write(root / "deck.cir", f'* deck\n.lib "{lib}" tt\nM1 d g s b nfet\n.op\n.end\n')

        staged = stage_deck(deck, tmp_path / "stage", [root, pdk], origin=deck, dialect=None)

        names = {entry.path.name for entry in staged.manifest}
        assert "models.lib.spice" in names
        assert "nfet.pm3.spice" in names, "did not reach the device model five levels down"
        assert not any(entry.path.name in {"tt", "ss"} for entry in staged.manifest)

    def test_root_deck_reference_survives_relocation(self, tmp_path: Path):
        """The staged deck is handed to the simulator, which runs it from its
        own output folder — so the root deck's rewritten reference has to
        resolve from anywhere, not just from the staging directory."""
        root = tmp_path / "root"
        pdk, lib = self._pdk(tmp_path)
        deck = _write(root / "deck.cir", f'* deck\n.lib "{lib}" tt\n.op\n.end\n')

        staged = stage_deck(deck, tmp_path / "stage", [root, pdk], origin=deck, dialect=None)

        text = staged.staged_deck.read_text()
        reference = text.splitlines()[1].split()[1].strip('"')
        assert Path(reference).is_absolute(), (
            f"root deck kept a relocatable-only path: {reference}"
        )
        assert Path(reference).exists()

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        moved = elsewhere / "run.cir"
        moved.write_text(text)
        assert (moved.parent / reference).exists(), "reference broke when the deck moved"

    def test_default_depth_reaches_pdk_device_models(self, tmp_path: Path):
        """sky130 puts a device model five levels below the deck, and a bound
        too small for it does not truncate the manifest — it refuses the deck.
        So the default has to clear that chain, and the way to see that it does
        is that the same deck under a smaller bound fails."""
        root = tmp_path / "root"
        pdk, lib = self._pdk(tmp_path)
        deck = _write(root / "deck.cir", f'* deck\n.lib "{lib}" tt\n.op\n.end\n')

        staged = stage_deck(deck, tmp_path / "stage", [root, pdk], origin=deck, dialect=None)

        assert "nfet.pm3.spice" in {entry.path.name for entry in staged.manifest}

        with pytest.raises(DeckStagingError, match="exceeds depth 3"):
            stage_deck(
                deck, tmp_path / "shallow", [root, pdk], max_depth=3, origin=deck, dialect=None
            )


class TestRootDeckSurvivesTheRun:
    """The staged root deck is handed to the simulator and run from the shared
    output folder, leaving its siblings behind. Every reference it carries has
    to resolve from there — including a plain same-directory include, which is
    already correct inside the staging tree and so is easy to leave alone."""

    def test_sibling_include_is_absolute_in_the_root_deck(self, tmp_path: Path):
        root = tmp_path / "root"
        _write(root / "core.inc", "R1 in out 1k\n")
        deck = _write(root / "tb.cir", "V1 in 0 1\n.include core.inc\n.op\n.end\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        reference = staged.staged_deck.read_text().splitlines()[1].split()[1].strip('"')
        assert Path(reference).is_absolute(), (
            f"root deck kept a staging-relative reference: {reference}"
        )
        assert Path(reference).exists()

        # The move the runner actually performs.
        elsewhere = tmp_path / "runs"
        elsewhere.mkdir()
        moved = elsewhere / "case_0.cir"
        moved.write_text(staged.staged_deck.read_text())
        assert (moved.parent / reference).exists(), "include broke when the deck moved"

    def test_windows_paths_render_for_a_windows_simulator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A Windows simulator reached across the WSL boundary cannot open the
        /mnt/c spelling of the file it is handed.

        The conversion itself belongs to the WSL interop layer and depends on
        the host, so it is replaced with a known one here: what this pins is
        that the staged deck names the staged file THROUGH that conversion, and
        names the whole path — a reference that survives the deck being run from
        another directory.
        """
        monkeypatch.setattr(wsl, "to_windows_path", lambda path: f"Z:{path}".replace("/", "\\"))
        root = tmp_path / "root"
        _write(root / "core.inc", "R1 in out 1k\n")
        deck = _write(root / "tb.cir", "V1 in 0 1\n.include core.inc\n.op\n.end\n")

        staged = stage_deck(
            deck, tmp_path / "stage", [root], origin=deck, dialect=None, windows_paths=True
        )

        reference = staged.staged_deck.read_text().splitlines()[1].split()[1].strip('"')
        included = next(item for item in staged.includes if item.source.name == "core.inc")
        assert reference == wsl.to_windows_path(included.staged_path)
        assert Path(reference.replace("\\", "/").removeprefix("Z:")).is_file()

    def test_posix_paths_render_without_the_windows_routing(self, tmp_path: Path):
        """The default is the path the local simulator can open: the Windows
        rendering is a WSL-boundary special case, not the general spelling."""
        root = tmp_path / "root"
        _write(root / "core.inc", "R1 in out 1k\n")
        deck = _write(root / "tb.cir", "V1 in 0 1\n.include core.inc\n.op\n.end\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        reference = staged.staged_deck.read_text().splitlines()[1].split()[1].strip('"')
        included = next(item for item in staged.includes if item.source.name == "core.inc")
        assert reference == str(included.staged_path)  # the platform's own spelling


class TestSimulatorLibraryRoots:
    """The simulator's own model library is trusted like its symbol library.

    LTspice's .asc netlister appends ``.lib <install>/lib/cmp/standard.mos`` to
    every schematic carrying a MOSFET symbol. Under a default
    ``allowed_paths = ["."]`` that reference sits outside the sandbox, so
    before this every transistor schematic failed to stage.
    """

    def test_a_reference_into_the_simulator_library_stages(self, tmp_path: Path):
        root = tmp_path / "root"
        install = tmp_path / "LTspice" / "lib"
        models = _write(install / "cmp" / "standard.mos", ".model NMOS1 NMOS(VTO=0.7)\n")
        schematic = _write(root / "amp.asc", "Version 4\n")
        deck = _write(
            root / "amp.net",
            f"M1 d g s s NMOS1\n.lib {models}\n.op\n.end\n",
        )

        staged = stage_deck(
            deck,
            tmp_path / "stage",
            [root],
            origin=schematic,
            dialect=None,
            simulator_roots=[install],
        )

        entry = next(item for item in staged.manifest if item.path == models.resolve())
        assert entry.staged and not entry.live
        assert entry.staged_path is not None
        assert entry.staged_path.read_text() == models.read_text()
        # Snapshotted, not read live: the deck now names the staged copy, so the
        # run is covered by the manifest hash like any other dependency.
        assert str(entry.staged_path) in staged.text
        assert not any(item["code"] == "live_include" for item in staged.observations)

    def test_the_netlisters_windows_lib_spelling_lands_under_the_mount(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The reference the netlister really writes is a Windows path.

        On WSL the trusted root is discovered as its ``/mnt/<drive>`` spelling,
        so the two only meet if the reference resolver maps one onto the other.
        Anywhere else the reference is the path it names.
        """
        raw = r"C:\Users\me\AppData\Local\LTspice\lib\cmp\standard.mos"
        deck = Path("/work/deck.cir")
        reader = deck_staging.UNDECIDED_READER
        monkeypatch.setattr(wsl, "is_wsl", lambda: True)
        located = deck_staging.locate_reference(deck, raw, reader, head=".include")
        assert located.first == Path("/mnt/c/Users/me/AppData/Local/LTspice/lib/cmp/standard.mos")
        monkeypatch.setattr(wsl, "is_wsl", lambda: False)
        located = deck_staging.locate_reference(deck, raw, reader, head=".include")
        assert located.first == Path("/work") / Path(raw.replace("\\", "/"))

    def test_a_reference_outside_both_still_refuses_and_names_the_remedies(self, tmp_path: Path):
        root = tmp_path / "root"
        install = tmp_path / "LTspice" / "lib"
        _write(install / "cmp" / "standard.mos", ".model NMOS1 NMOS(VTO=0.7)\n")
        outside = _write(tmp_path / "vendor" / "secret.lib", ".model DX D\n")
        deck = _write(root / "deck.cir", f'* deck\n.include "{outside}"\n.op\n.end\n')

        with pytest.raises(DeckStagingError) as excinfo:
            stage_deck(
                deck,
                tmp_path / "stage",
                [root],
                origin=deck,
                dialect=None,
                simulator_roots=[install],
            )

        message = str(excinfo.value)
        assert "allowed_paths" in message
        assert "allow_live_includes" in message

    def test_a_missing_file_is_not_offered_the_root_remedies(self, tmp_path: Path):
        """Neither remedy fixes a reference to a file that is not there, and a
        refusal that names them sends the caller to edit the wrong thing."""
        root = tmp_path / "root"
        deck = _write(root / "deck.cir", '* deck\n.include "absent.inc"\n.op\n.end\n')

        with pytest.raises(DeckStagingError) as excinfo:
            stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        message = str(excinfo.value)
        assert "no file 'absent.inc' exists" in message
        assert "allowed_paths" not in message

    def test_the_simulator_library_is_not_a_place_a_deck_may_run_from(self, tmp_path: Path):
        """Trusting it for references must not turn it into a second sandbox."""
        root = tmp_path / "root"
        root.mkdir()
        install = tmp_path / "LTspice" / "lib"
        deck = _write(install / "deck.cir", ".op\n.end\n")

        with pytest.raises(DeckStagingError, match="outside the configured allowed roots"):
            stage_deck(
                deck,
                tmp_path / "stage",
                [root],
                origin=deck,
                dialect=None,
                simulator_roots=[install],
            )

    def test_roots_are_real_directories_with_no_nested_duplicates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """``get_ltspice_lib_paths`` reports ``lib`` AND ``lib/sym``; the nested
        one adds no reach and a second root index for the same files."""
        install = tmp_path / "LTspice" / "lib"
        (install / "sym").mkdir(parents=True)
        missing = tmp_path / "gone"
        monkeypatch.setattr(
            wsl,
            "get_ltspice_lib_paths",
            lambda generation=None: [str(install / "sym"), str(install), str(missing)],
        )
        roots = simulator_library_roots(LTspice)

        assert install.resolve() in roots
        assert (install / "sym").resolve() not in roots
        assert missing.resolve() not in roots

    def test_no_simulator_has_no_roots(self):
        assert simulator_library_roots(None) == []


class TestMicroSuffixStaging:
    """Every staged SPICE file is read by the simulator, and a file whose
    references were rewritten is re-emitted as UTF-8, so a cp1252 0xB5 reaches
    the simulator as C2 B5 — which LTspice XVII decodes as 'Âµ' and runs as no
    scale at all. Staging spells a micro-sign suffix 'u' in every file it
    writes, and leaves the schematic it snapshots alone."""

    @pytest.mark.parametrize("codec", ["cp1252", "utf-8"])
    def test_staged_deck_and_include_spell_micro_as_u(self, tmp_path: Path, codec: str):
        root = tmp_path / "source"
        root.mkdir()
        core = root / "core.inc"
        core.write_bytes("* core µ\r\nC1 out 0 23µ\r\n".encode(codec))
        deck = root / "bench.cir"
        deck.write_bytes(
            '* bench\n.include "core.inc"\nR1 in out 1k\n.param tau=4.7µ\n.op\n.end\n'.encode(
                codec
            )
        )
        schematic = root / "bench.asc"
        schematic.write_bytes("Version 4\nSYMATTR Value 23µ\n".encode(codec))

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=schematic, dialect=None)

        assert b".param tau=4.7u\n" in staged.staged_deck.read_bytes()
        assert ".param tau=4.7u\n" in staged.text
        (staged_core,) = [item for item in staged.includes if item.source == core.resolve()]
        core_bytes = staged_core.staged_path.read_bytes()
        assert b"C1 out 0 23u\r\n" in core_bytes
        assert staged_core.sha256 == deck_staging.sha256_file(staged_core.staged_path)
        assert "* core µ\r\n" in read_spice_text(staged_core.staged_path)
        # The schematic is a provenance snapshot, never a simulator input.
        origin = next(item for item in staged.manifest if item.path == schematic.resolve())
        assert origin.staged_path is not None
        assert origin.staged_path.read_bytes() == schematic.read_bytes()
        # Spelled 'u', a value means the same to every simulator, so the fold
        # is reported only for one that decodes decks as cp1252.
        assert not [item for item in staged.observations if item["code"] == "micro_sign_folded"]

    def test_the_fold_is_reported_for_a_simulator_that_decodes_decks_as_cp1252(
        self, tmp_path: Path
    ):
        root = tmp_path / "source"
        root.mkdir()
        (root / "core.inc").write_bytes("C1 out 0 23µ\n".encode())
        deck = root / "bench.cir"
        deck.write_bytes('* bench\n.include "core.inc"\n.param tau=4.7µ\n.end\n'.encode())
        reader = "C:\\Program Files\\LTC\\LTspiceXVII\\XVIIx64.exe"

        staged = stage_deck(
            deck, tmp_path / "stage", [root], origin=deck, dialect=None, cp1252_reader=reader
        )

        folded = [item for item in staged.observations if item["code"] == "micro_sign_folded"]
        assert {Path(item["evidence"]["file"]).name for item in folded} == {
            "bench.cir",
            "core.inc",
        }
        assert {token for item in folded for token in item["evidence"]["tokens"]} == {
            "23µ",
            "4.7µ",
        }
        assert {item["evidence"]["reader"] for item in folded} == {reader}

    @pytest.mark.parametrize("codec", ["cp1252", "utf-8", "utf-8-sig"])
    def test_a_rewritten_file_keeps_its_codec(self, tmp_path: Path, codec: str):
        """A copy staging rewrote keeps every byte it did not change: LTspice
        XVII reads a cp1252 '§' as the one byte A7, and would read the two
        bytes of a UTF-8 re-encode as 'Â§', renaming the instance."""
        root = tmp_path / "source"
        root.mkdir()
        (root / "core.inc").write_text("C1 out 0 1n\n")
        deck = root / "bench.cir"
        deck.write_bytes(
            '* bench\n.include "core.inc"\nR§Load out 0 1k\n.op\n.end\n'.encode(codec)
        )

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert '.include "core.inc"' not in staged.text, "the reference is rewritten"
        assert staged.codec == codec
        assert staged.staged_deck.read_bytes() == staged.text.encode(codec)
        assert "R§Load out 0 1k\n" in staged.text

    @pytest.mark.parametrize(
        ("code_page", "words"),
        [("cp932", "フィルタ、抵抗"), ("cp936", "滤波器丂")],
    )
    def test_a_rewritten_file_keeps_text_in_a_code_page_it_cannot_name(
        self, tmp_path: Path, code_page: str, words: str
    ):
        """A deck saved on a Japanese or Chinese Windows is 8-bit text holding
        bytes cp1252 gives no character. LTspice XVII reads it a byte at a
        time, so the copy staging rewrites must hold the same bytes: once they
        were replaced, in the comment and in anything else on the line."""
        root = tmp_path / "source"
        root.mkdir()
        (root / "core.inc").write_text("C1 out 0 1n\n")
        comment = f"* {words}\n".encode(code_page)
        assert set(comment) & {0x81, 0x8D, 0x8F, 0x90, 0x9D}
        deck = root / "bench.cir"
        deck.write_bytes(b'* bench\n.include "core.inc"\n' + comment + b"R1 out 0 1k\n.op\n.end\n")

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert '.include "core.inc"' not in staged.text, "the reference is rewritten"
        assert comment in staged.staged_deck.read_bytes()
        assert "�" not in staged.text

    def test_a_utf16_file_is_rewritten_as_utf8(self, tmp_path: Path):
        """Every step after staging edits a deck as ASCII bytes, so a rewritten
        UTF-16 deck is written as UTF-8, which spells every character it held."""
        root = tmp_path / "source"
        root.mkdir()
        (root / "core.inc").write_text("C1 out 0 1n\n")
        deck = root / "bench.cir"
        deck.write_bytes('* bench\n.include "core.inc"\nR§1 out 0 1k\n.end\n'.encode("utf-16"))

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        assert staged.codec == "utf-8"
        assert "R§1 out 0 1k\n" in staged.staged_deck.read_bytes().decode("utf-8")

    def test_file_with_micro_only_in_a_comment_keeps_its_bytes(self, tmp_path: Path):
        root = tmp_path / "source"
        root.mkdir()
        core = root / "core.inc"
        core.write_bytes(b"* 23\xb5 was the old value\r\nC1 out 0 1n\r\n")
        deck = _write(root / "bench.cir", '* bench\n.include "core.inc"\n.op\n.end\n')

        staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)

        (staged_core,) = staged.includes
        assert staged_core.staged_path.read_bytes() == core.read_bytes()
        assert not [item for item in staged.observations if item["code"] == "micro_sign_folded"]


@pytest.mark.parametrize("rewrite", [False, True])
def test_staged_include_digest_describes_exact_written_bytes(tmp_path, rewrite):
    root = tmp_path / "source"
    root.mkdir()
    leaf = root / "leaf.inc"
    leaf.write_bytes(b"* resistance in \xb5ohm\r\nR1 a 0 10\r\n")
    include = leaf
    if rewrite:
        include = root / "parent.inc"
        include.write_text(f'.include "{leaf.as_posix()}"\n', encoding="utf-8")
    deck = _write(root / "bench.cir", f'* bench\n.include "{include.name}"\n.op\n.end\n')
    staged = stage_deck(deck, tmp_path / "stage", [root], origin=deck, dialect=None)
    for item in staged.includes:
        assert item.sha256 == deck_staging.sha256_file(item.staged_path)
    staged_leaf = next(item for item in staged.includes if item.source == leaf)
    assert staged_leaf.staged_path.read_bytes() == leaf.read_bytes()


def test_compact_staging_keeps_colliding_names_and_library_sections(tmp_path):
    from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy

    source = tmp_path / "source"
    first = _write(source / "first" / "models.lib", ".lib tt\nR1 a 0 1k\n.endl tt\n")
    second = _write(source / "second" / "models.lib", ".lib tt\nR2 b 0 2k\n.endl tt\n")
    branch = _write(
        source / "branch.inc", '.lib "first/models.lib" tt\n.lib "second/models.lib" tt\n'
    )
    bench = _write(source / "bench.cir", '* bench\n.include "branch.inc"\n.op\n.end\n')
    originals = {path: path.read_bytes() for path in (first, second, branch, bench)}
    staging_root = tmp_path / "stage"
    staged = stage_deck(
        bench,
        staging_root,
        [source],
        origin=bench,
        dialect=None,
        compact_digests={deck_staging.sha256_file(first), deck_staging.sha256_file(second)},
    )
    assert all(
        item.staged_path.parent == staging_root
        for item in staged.includes
        if item.source in {first, second}
    )
    preserved = next(item for item in staged.includes if item.source == branch)
    assert preserved.staged_path == staging_root / "root-0" / "branch.inc"
    assert len({item.staged_path for item in staged.includes}) == 3
    assert all(len(item.staged_path.name) <= 50 for item in staged.includes)
    assert {path: path.read_bytes() for path in originals} == originals
    assert staged.source_contents == originals
    for item in staged.includes:
        assert item.sha256 == deck_staging.sha256_file(item.staged_path)
    hierarchy = load_hierarchy(
        str(staged.staged_deck), [staging_root], SemanticProfile("ngspice", "hsa")
    )
    assert {row.reference: row.value.value for row in hierarchy.instances} == {
        "R1": 1000,
        "R2": 2000,
    }
    assert all(binding.section == "tt" for binding in hierarchy.library_bindings)


def test_compact_filename_collision_refuses_overwrite(tmp_path, monkeypatch):
    first = _write(tmp_path / "source" / "first.inc", "R1 a 0 1k\n")
    second = _write(tmp_path / "source" / "second.inc", "R2 b 0 2k\n")
    bench = _write(
        tmp_path / "source" / "bench.cir",
        '* bench\n.include "first.inc"\n.include "second.inc"\n.end\n',
    )
    destination = tmp_path / "stage" / "model-collision.inc"
    monkeypatch.setattr(deck_staging, "_compact_destination", lambda *_: destination)
    with pytest.raises(DeckStagingError) as caught:
        stage_deck(
            bench,
            tmp_path / "stage",
            [tmp_path / "source"],
            origin=bench,
            dialect=None,
            compact_digests={deck_staging.sha256_file(first), deck_staging.sha256_file(second)},
        )
    assert caught.value.code == "staging_collision"
    assert destination.read_bytes() == first.read_bytes()
