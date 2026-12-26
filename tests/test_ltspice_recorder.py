"""The LTspice recorder, the recordings it committed, and whether a build still matches them.

Three layers, all in this module because they share one object: the tree under
``tests/fixtures/ltspice_recorded``.

* The recorder's own mechanics (scrubbing, the privacy guard, the settings
  copy) run everywhere, on bytes built here.
* The committed tree is checked for integrity everywhere: every file a manifest
  lists is present with the digest it was recorded with, every input is the
  one that was run, and every behaviour in the case list is recorded on every
  build or says why it is not.
* With ``LTSPICE_MCP_RUN_LTSPICE_INTEGRATION=1`` each installed build is
  recorded again into a temporary directory and compared with what is
  committed, so a release that changes behaviour fails here by name. A build
  that is not installed skips with that reason.
"""

from __future__ import annotations

import codecs
import json
import os
import re
import struct
import sys
from pathlib import Path

import pytest

from ltspice_mcp.lib import pe_menu
from tests import ltspice_recorder as recorder
from tests._ltspice_recorded import installed_counterpart
from tests._recorded_grids import grids, named_code_exists
from tests.conftest import LIVENESS_S
from tests.ltspice_recorder import (
    BEHAVIOUR_KEYS,
    FIXTURES,
    INPUTS,
    MANIFEST,
    NEUTRAL_DATE,
    NEUTRAL_DIR,
    NEUTRAL_HOME,
    RecorderError,
    Scrubber,
    assert_private,
    load_cases,
    load_manifest,
    neutral_settings,
    read_settings,
    recorded_builds,
    sha256_bytes,
    split_raw,
)
from tests.privacy_scan import scan_bytes

REPO = Path(__file__).resolve().parents[1]
CASES = load_cases()
BUILDS = recorded_builds()

# A made-up home directory, under a name the repository's privacy scan takes
# for a placeholder; the scrubber's own stand-in is a different one.
WORK = "C:\\Users\\dev\\AppData\\Local\\Temp\\rec\\ltspice26\\raw__tran"
HOME = "C:\\Users\\dev"

# A user name and the ANSI code page of a machine it would be found on. The
# katakana one is two bytes a character with a capital letter for the second,
# and the first character of the last has a backslash for its second byte.
LOCAL_NAMES = [
    ("cp936", "\u7528\u6237\u540d"),
    ("cp932", "\u30a2\u30a4\u30a6"),
    ("cp932", "\u30bd\u30d5\u30c8"),
    ("cp1251", "\u0418\u0432\u0430\u043d"),
]


#: XVII names itself only in a raw's Command field, and on the Alternate solver
#: that field ends with the solver. The build is the same one, but
#: ``reported_build`` reads the whole field as its name.
SOLVER_IN_THE_BUILD_NAME_ON_THE_SERVER_ONLY = {("ltspice17", "deck/solver_setting_1")}


def scrubber() -> Scrubber:
    return Scrubber.for_run(Path(WORK), home=Path(HOME))


def utf16(text: str) -> bytes:
    return text.encode("utf-16-le")


class TestScrubbing:
    """What a recording carries from the machine it ran on is rewritten, in
    the file's own encoding, and nothing else is."""

    def test_the_run_directory_becomes_the_neutral_one(self):
        log = f"LTspice 26.1.1 for Windows\nCircuit: {WORK}\\tran.cir\n".encode()
        assert scrubber().bytes(log, "tran.log") == (
            b"LTspice 26.1.1 for Windows\nCircuit: " + NEUTRAL_DIR.encode() + b"\\tran.cir\n"
        )

    def test_a_path_is_found_in_either_separator_and_any_case(self):
        forward = WORK.replace("\\", "/").upper()
        scrubbed = scrubber().bytes(f"* {forward}/sheet.asc\n".encode(), "sheet.net")
        # The neutral directory is spelled with the separator the file used.
        assert scrubbed == b"* " + NEUTRAL_DIR.replace("\\", "/").encode() + b"/sheet.asc\n"

    def test_the_home_directory_becomes_the_placeholder_home(self):
        net = f".lib {HOME}\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n".encode()
        assert scrubber().bytes(net, "sheet.net") == (
            b".lib "
            + NEUTRAL_HOME.encode()
            + b"\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n"
        )

    def test_a_run_directory_inside_the_home_directory_is_replaced_whole(self):
        # Replacing the home prefix first would leave the rest of the run
        # directory behind it.
        scrubbed = scrubber().bytes(f"Circuit: {WORK}\\a.cir\n".encode(), "a.log")
        assert b"AppData" not in scrubbed
        assert NEUTRAL_HOME.encode() not in scrubbed

    @pytest.mark.parametrize(
        "line",
        [
            "Start Time: Tue Oct  6 18:08:06 2026",  # LTspice 26 log: space-padded day
            "Date: Tue Oct 06 18:08:07 2026",  # LTspice XVII log and raw: zero-padded day
            "Date: Fri Dec 25 23:59:59 2026",
        ],
    )
    def test_a_date_is_replaced_by_the_fixed_one(self, line: str):
        key = line.split(":", 1)[0]
        assert scrubber().text(f"x\n{line}\ny\n") == f"x\n{key}: {NEUTRAL_DATE}\ny\n"

    def test_duration_and_thread_count_are_fixed(self):
        text = "Maximum thread count: 32\nTotal elapsed time: 12.345 seconds.\n"
        assert scrubber().text(text) == (
            "Maximum thread count: 1\nTotal elapsed time: 0.000 seconds.\n"
        )

    def test_the_matrix_compiler_report_is_replaced(self):
        # LTspice XVII keeps whichever of two compilers was faster on this run.
        for report in ("off  [0.0]/0.0/0.0", "175 bytes object code size  0.0/0.0/[0.0]"):
            assert scrubber().text(f"Matrix Compiler2: {report}\n") == (
                "Matrix Compiler2: (timing-dependent)\n"
            )

    def test_a_byte_that_is_not_utf8_survives(self):
        # LTspice XVII writes a degree sign as the single cp1252 byte B0.
        log = b"Circuit: * t\n.step temp=-40\xb0C\n"
        assert scrubber().bytes(log, "t.log") == log

    def test_a_utf16_log_stays_utf16(self):
        # The form LTspice XVII leaves when a run fails.
        log = utf16(f"Circuit: * t\n\nFatal Error: cannot open {WORK}\\x.lib\n")
        scrubbed = scrubber().bytes(log, "t.log")
        assert scrubbed == utf16(
            f"Circuit: * t\n\nFatal Error: cannot open {NEUTRAL_DIR}\\x.lib\n"
        )

    def test_a_raw_header_is_scrubbed_and_its_samples_are_not(self):
        header = f"Title: {WORK}\\tran.cir\nDate: Tue Oct  6 18:08:06 2026\nBinary:\n"
        # Samples that happen to spell the run directory must come through as written.
        samples = utf16(WORK) + bytes(range(256))
        scrubbed = scrubber().bytes(utf16(header) + samples, "tran.raw")
        assert scrubbed == (
            utf16(f"Title: {NEUTRAL_DIR}\\tran.cir\nDate: {NEUTRAL_DATE}\nBinary:\n") + samples
        )

    def test_an_eight_bit_raw_header_is_scrubbed(self):
        # LTspice 26 writes its ASCII raw as 8-bit text, header included.
        raw = f"Title: {WORK}\\tran.cir\nValues:\n0\t\t0.0e+00\n".encode()
        assert scrubber().bytes(raw, "tran.raw") == (
            f"Title: {NEUTRAL_DIR}\\tran.cir\nValues:\n0\t\t0.0e+00\n".encode()
        )

    def test_a_raw_cut_off_inside_its_header_is_all_header(self):
        cut = utf16(f"Title: {WORK}\\tran.cir\nPlotname: Trans")
        assert split_raw(cut) == (cut, b"")
        assert utf16(NEUTRAL_DIR) in scrubber().bytes(cut, "tran.raw")

    @pytest.mark.parametrize(
        "name", ["\u7528\u6237\u540d", "Zo\u00eb", "\u05e9\u05dc\u05d5\u05dd"]
    )
    def test_a_home_directory_as_xvii_spells_it_is_replaced(self, name):
        # LTspice XVII writes a path in cp1252 on a machine of any code page,
        # with a question mark for each character cp1252 does not have.
        home = f"C:\\Users\\{name}"
        local = Scrubber.for_run(Path(f"{home}\\rec"), home=Path(home))
        written = f".lib {home}\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n"
        assert local.bytes(written.encode("cp1252", "replace"), "sheet.net") == (
            b".lib "
            + NEUTRAL_HOME.encode()
            + b"\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n"
        )

    @pytest.mark.parametrize(("ansi", "name"), LOCAL_NAMES)
    def test_a_home_directory_in_the_machines_own_code_page_is_replaced(self, ansi, name):
        # Not a spelling either recorded build writes; covered so the scrub
        # does not depend on that.
        home = f"C:\\Users\\{name}"
        local = Scrubber.for_run(Path(f"{home}\\rec"), home=Path(home), ansi=ansi)
        net = f".lib {home}\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n".encode(ansi)
        assert local.bytes(net, "sheet.net") == (
            b".lib "
            + NEUTRAL_HOME.encode()
            + b"\\Documents\\LTspiceXVII\\lib\\cmp\\standard.mos\r\n"
        )

    def test_this_machines_code_page_is_one_python_can_encode_in(self):
        codecs.lookup(recorder.ansi_codec())


class TestPrivacyGuard:
    """A recording that still names the recording machine is refused."""

    @pytest.mark.parametrize(("ansi", "name"), LOCAL_NAMES)
    def test_a_name_in_the_machines_own_code_page_is_refused(self, ansi, name):
        net = f".lib C:\\Users\\{name}\\models.lib\r\n".encode(ansi)
        with pytest.raises(RecorderError):
            assert_private({"sheet.net": net}, [name], ansi=ansi)

    def test_a_clean_recording_passes(self):
        assert_private({"a.log": b"Circuit: C:\\recording\\a.cir\n"}, ["Someone", HOME])

    @pytest.mark.parametrize("encode", [str.encode, utf16])
    def test_a_surviving_name_is_refused_in_either_encoding(self, encode):
        with pytest.raises(RecorderError) as refused:
            assert_private({"a.log": encode("Circuit: D:\\work\\SOMEONE\\a.cir\n")}, ["Someone"])
        # The message names the file, never the private string.
        assert "a.log" in str(refused.value)
        assert "someone" not in str(refused.value).lower()

    def test_a_raw_header_is_checked_and_its_samples_are_not(self):
        header = utf16("Title: * t\nBinary:\n")
        assert_private({"t.raw": header + b"someone"}, ["Someone"])
        with pytest.raises(RecorderError):
            assert_private({"t.raw": utf16("Title: Someone\nBinary:\n")}, ["Someone"])


class TestSettingsCopy:
    """The copy of a build's settings file a case runs against."""

    # grid in [Options] is the waveform window's grid, which changes what a
    # build saves; Grid in [Colors] is a colour.
    ANSI = (
        b"[Options]\r\nLastRunVersion=26.1.1\r\nDefaultTrtol=2\r\nNoGreekMus=true\r\n"
        b"grid=on\r\nSchFontSize=28\r\nBoldSchFont=true\r\nSchematicFont=3\r\n"
        b"ShowCheckSum=false\r\n[Colors]\r\nGrid=1\r\n"
        b"[Recent File List]\r\nFile1=C:\\x\\y.asc\r\n"
    )

    def test_keys_that_change_results_are_removed_and_the_rest_kept(self):
        copy = neutral_settings(self.ANSI, {})
        assert copy == (
            b"[Options]\r\nLastRunVersion=26.1.1\r\nShowCheckSum=false\r\n[Colors]\r\nGrid=1\r\n"
        )

    def test_a_default_on_record_stands_and_one_it_lacks_is_added(self):
        on_record = {"Solver": "0", "RadianMeasure": "false"}
        written_back = {"Solver": "1", "grid": "off", "RawTempDir": "C:\\Users\\dev\\raw"}
        assert recorder.merged_defaults(on_record, written_back) == {
            "Solver": "0",
            "RadianMeasure": "false",
            "grid": "off",
        }
        assert recorder.merged_defaults({}, written_back) == {"Solver": "1", "grid": "off"}

    def test_the_copy_is_never_empty_of_what_marks_a_used_install(self):
        # A build that starts on an empty settings file runs its first-launch
        # steps; what says the build has run before must survive the copy.
        assert b"LastRunVersion=26.1.1" in neutral_settings(self.ANSI, {})

    def test_a_case_can_set_a_key_back(self):
        copy = neutral_settings(self.ANSI, {"NoGreekMus": "true"})
        assert read_settings(copy, BEHAVIOUR_KEYS) == {"NoGreekMus": "true"}
        # Written into [Options], before the next section.
        assert copy.index(b"NoGreekMus=true") < copy.index(b"[Colors]")

    def test_a_setting_can_name_the_folder_the_case_runs_in(self, tmp_path: Path):
        """The block-sheet-search cases set the symbol search path to a folder
        of their own; the run gets that folder and the manifest the setting
        as written."""
        case = CASES.case("blocks/sheet_in_search_path")
        assert case.ini == {"SymbolSearchPath": "<dir>\\lib"}
        given = case.settings_in(tmp_path)
        assert given == {"SymbolSearchPath": f"{tmp_path}\\lib"}
        copy = neutral_settings(self.ANSI, given)
        assert read_settings(copy, BEHAVIOUR_KEYS) == given
        for build in recorder.recorded_builds():
            manifest = recorder.load_manifest(recorder.FIXTURES / build)
            assert manifest["cases"][case.case_id]["settings"] == case.ini

    def test_a_utf16_file_stays_utf16(self):
        # LTspice 26 writes its settings as UTF-16 with a byte order mark.
        source = b"\xff\xfe" + self.ANSI.decode("ascii").encode("utf-16-le")
        copy = neutral_settings(source, {})
        assert copy.startswith(b"\xff\xfe")
        assert copy[2:].decode("utf-16-le") == neutral_settings(self.ANSI, {}).decode("ascii")

    def test_a_byte_outside_cp1252_round_trips(self):
        # The file is in the recording machine's code page, which need not be
        # cp1252: 0x81 has no cp1252 character, and 0x85 read as Latin-1 is a
        # character Python treats as a line break. Both must come back as read.
        source = b"[Options]\r\nSchematicFontName=\x81\x85\x40\r\n"
        assert neutral_settings(source, {}) == source


class TestCaseList:
    """``inputs/cases.toml`` is the inventory of modelled LTspice behaviour."""

    def test_every_behaviour_is_recorded_or_says_why_not(self):
        unexplained = [
            key
            for key, behaviour in CASES.behaviours.items()
            if not CASES.of(key)
            and not behaviour.evidence
            and not behaviour.unrecordable
            and not behaviour.pending
        ]
        assert not unexplained, (
            "every LTspice behaviour the server models needs a recording, or a written "
            f"reason there is none: {unexplained}"
        )

    def test_a_pending_behaviour_has_the_inputs_it_waits_to_record(self):
        """Or, for one only a window shows, names the recorder that asks a
        window (which has no inputs here): a file that is there."""
        repo = Path(__file__).resolve().parent.parent
        for key, behaviour in CASES.behaviours.items():
            if behaviour.pending and not CASES.of(key):
                named = re.findall(r"tests/\w+\.py", behaviour.pending)
                assert named, f"{key} is pending but names no input or recorder"
                assert all((repo / name).is_file() for name in named), named

    def test_a_source_deck_names_the_case_folder_where_it_writes_dir(self, tmp_path: Path):
        """A deck can name a file of its own case by an absolute path; the
        other inputs, and the digest the manifest keeps, are as committed."""
        case = CASES.case("deck/absolute_pwl_file")
        data = (INPUTS / case.source).read_bytes()
        assert b"<dir>" in data
        run = case.input_in(case.source, data, tmp_path)
        assert run == data.replace(b"<dir>", str(tmp_path).encode())
        assert case.input_in("deck/data/level.txt", b"<dir>", tmp_path) == b"<dir>"

    def test_every_behaviour_names_the_code_that_models_it(self):
        """A behaviour recorded before any code models it lists none, and its
        summary says so."""
        for key, behaviour in CASES.behaviours.items():
            if not behaviour.model:
                assert "Nothing in the server models this yet" in behaviour.summary, key
            assert behaviour.model or behaviour.summary, f"{key} names no code"
            for name in behaviour.model:
                # A module, or a name it defines that the recording is
                # evidence for, beside it (``lib/log_parser.py:printed_form``).
                module, _, function = name.partition(":")
                assert named_code_exists(name), f"{key}: {name} is not in the repository"
                if function:
                    assert module in behaviour.model, f"{key}: {name} without its module"
        # Every function a grid names is evidence of some behaviour's recording.
        modelled = {name for behaviour in CASES.behaviours.values() for name in behaviour.model}
        for key, grid in grids().items():
            assert set(grid.functions) <= modelled, (key, set(grid.functions) - modelled)

    def test_a_case_can_start_the_build_in_a_folder_of_its_own(self, tmp_path: Path):
        """``cwd`` names a folder under the case's directory, which the
        recorder starts the build in; one outside it is refused."""
        assert CASES.case("deck/relative_wavefile").cwd == "run"
        assert CASES.case("deck/relative_wavefile").copies == {
            "deck/relative_wavefile.cir": "relative_wavefile.cir",
            "deck/data/level.wav": "data/level.wav",
            "deck/run/data/level.wav": "run/data/level.wav",
        }
        inputs = tmp_path / "inputs"
        (inputs / "deck").mkdir(parents=True)
        (inputs / "deck" / "d.cir").write_text("* d\n.op\n.end\n")
        (inputs / recorder.CASES_FILE).write_text(
            '[behaviour.b]\nsummary = "s"\nmodel = ["lib/format.py"]\n'
            '[[case]]\nid = "deck/d"\nbehaviour = "b"\nsource = "deck/d.cir"\ncwd = "../up"\n'
        )
        with pytest.raises(recorder.RecorderError, match="cwd is a folder under"):
            recorder.load_cases(inputs)

    @pytest.mark.parametrize(
        ("kind", "then", "refused"),
        [("rerun", "deck/e.cir", False), ("rerun", "", True), ("run", "deck/e.cir", True)],
    )
    def test_a_rerun_case_and_only_one_names_the_deck_of_its_second_run(
        self, tmp_path: Path, kind: str, then: str, refused: bool
    ):
        inputs = tmp_path / "inputs"
        (inputs / "deck").mkdir(parents=True)
        (inputs / "deck" / "d.cir").write_text("* d\n.op\n.end\n")
        (inputs / "deck" / "e.cir").write_text("* e\n.op\n.end\n")
        (inputs / recorder.CASES_FILE).write_text(
            '[behaviour.b]\nsummary = "s"\nmodel = ["lib/format.py"]\n'
            f'[[case]]\nid = "deck/d"\nbehaviour = "b"\nsource = "deck/d.cir"\n'
            f'kind = "{kind}"\nthen = "{then}"\n'
        )
        if refused:
            with pytest.raises(recorder.RecorderError, match="names `then`"):
                recorder.load_cases(inputs)
        else:
            (case,) = recorder.load_cases(inputs).cases
            assert case.inputs == ("deck/d.cir", "deck/e.cir")
            assert case.kept() == ("log", "raw")

    def test_every_input_file_belongs_to_a_case(self):
        used = {name for case in CASES.cases for name in (*case.inputs, *case.library.values())}
        present = {
            path.relative_to(INPUTS).as_posix()
            for path in INPUTS.rglob("*")
            if path.is_file() and path.name != recorder.CASES_FILE
        }
        assert present == used

    def test_a_case_stopped_part_way_is_marked_as_varying(self):
        # How far a stopped run got differs every time, so comparing its
        # samples would fail on a build that had not changed.
        for case in CASES.cases:
            if case.kind == "kill":
                assert case.volatile, case.case_id


@pytest.mark.parametrize("build", BUILDS)
class TestCommittedRecordings:
    """Each build's directory is exactly what its manifest says was recorded."""

    def test_the_manifest_identifies_the_build(self, build: str):
        manifest = load_manifest(FIXTURES / build)
        assert manifest["schema"] == recorder.MANIFEST_SCHEMA
        assert manifest["build"] == build
        executable = manifest["executable"]
        assert re.fullmatch(r"[0-9a-f]{64}", executable["sha256"])
        # The digest identifies the build; where it was installed is not kept.
        assert executable["name"] == Path(executable["name"]).name
        assert executable["name"].lower().endswith(".exe")
        assert build == f"ltspice{executable['file_version'].split('.')[0]}"
        assert manifest["reported_build"]

    def test_every_default_on_record_is_for_a_key_the_recorder_removes(self, build: str):
        """The defaults are what a build wrote back for the keys removed from
        its settings copy. LTspice XVII writes back the ones it knows; LTspice
        26 writes none, so what it does on a default is in its recorded files."""
        manifest = load_manifest(FIXTURES / build)
        defaults = manifest["settings"]["defaults"]
        assert {key.casefold() for key in defaults} <= BEHAVIOUR_KEYS
        assert bool(defaults) == (manifest["generation"] == "xvii")

    def test_every_applicable_case_is_recorded_and_no_other(self, build: str):
        manifest = load_manifest(FIXTURES / build)
        generation = manifest["generation"]
        expected = {
            case.case_id
            for case in CASES.cases
            if (not case.builds or generation in case.builds or build in case.builds)
            and not CASES.pending(case)
        }
        assert set(manifest["cases"]) == expected

    def test_every_behaviour_with_a_case_is_recorded_on_this_build(self, build: str):
        """A pending behaviour is expected to have no recording. Once its cases
        are recorded its ``pending`` key goes: left in place, it would excuse the
        behaviour from these checks on every later re-record, so a recording that
        went missing would pass."""
        recorded = {
            entry["behaviour"] for entry in load_manifest(FIXTURES / build)["cases"].values()
        }
        still_pending = {key for key, behaviour in CASES.behaviours.items() if behaviour.pending}
        assert not recorded & still_pending, (
            f"recorded on {build}, so remove `pending` from: {sorted(recorded & still_pending)}"
        )
        expected = {case.behaviour for case in CASES.cases} - still_pending
        assert recorded == expected
        # A case pending on its own comes out the same way once recorded.
        pending_cases = {case.case_id for case in CASES.cases if case.pending}
        cases = set(load_manifest(FIXTURES / build)["cases"])
        assert not cases & pending_cases, (
            f"recorded on {build}, so remove `pending` from: {sorted(cases & pending_cases)}"
        )

    def test_every_recorded_file_is_present_and_unchanged(self, build: str):
        directory = FIXTURES / build
        listed: set[str] = set()
        for case_id, entry in load_manifest(directory)["cases"].items():
            for name, facts in entry["outputs"].items():
                data = (directory / name).read_bytes()
                assert len(data) == facts["bytes"], f"{case_id}: {name}"
                assert sha256_bytes(data) == facts["sha256"], f"{case_id}: {name}"
                listed.add(name)
        present = {
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file() and path.name != MANIFEST
        }
        assert present == listed

    def test_every_case_was_run_on_the_input_that_is_committed(self, build: str):
        stale = [
            f"{case_id}: {name}"
            for case_id, entry in load_manifest(FIXTURES / build)["cases"].items()
            for name, digest in entry["inputs"].items()
            if sha256_bytes((INPUTS / name).read_bytes()) != digest
        ]
        assert not stale, f"inputs changed since they were recorded; record again: {stale}"

    def test_every_case_was_run_on_the_files_it_copies_now(self, build: str):
        """A file added to a behaviour's extra list is copied into each of its
        cases, so each case is recorded again, not only the one it was added for."""
        copies = {case.case_id: set(case.inputs) for case in CASES.cases}
        stale = sorted(
            case_id
            for case_id, entry in load_manifest(FIXTURES / build)["cases"].items()
            if case_id in copies and set(entry["inputs"]) != copies[case_id]
        )
        assert not stale, f"the files a case copies changed since it was recorded: {stale}"

    def test_every_command_is_the_one_the_server_launches(self, build: str):
        """A plot case, a save case and a draw case are the exceptions: the
        first runs the sheet in the window, as the person the sheet is handed
        to does, and the others only open it there."""
        manifest = load_manifest(FIXTURES / build)
        for case_id, entry in manifest["cases"].items():
            command = entry["command"]
            assert command[0] == manifest["executable"]["name"], case_id
            modes = {"netlist": ["-netlist"], "plot": ["-Run"], "save": [], "draw": []}
            mode = modes.get(entry["kind"], ["-Run", "-b"])
            assert command[1 : 1 + len(mode)] == mode, case_id
            assert command[1 + len(mode)].startswith("<dir>/"), case_id

    def test_nothing_recorded_names_a_person_or_a_machine(self, build: str):
        directory = FIXTURES / build
        found = sorted(
            f"{path.relative_to(directory).as_posix()}: {finding.category}"
            for path in directory.rglob("*")
            if path.is_file()
            for finding in scan_bytes(path.read_bytes())
        )
        assert found == []

    def test_every_run_names_the_build_the_way_the_manifest_does(self, build: str):
        """Build detection reads each recorded run's own output to the same answer.

        A run that failed before it wrote a banner, and left no raw, names no
        build; every other run names the one the manifest records.
        """
        from ltspice_mcp.lib.simulator_build import reported_build

        directory = FIXTURES / build
        manifest = load_manifest(directory)
        named = 0
        for case_id in manifest["cases"]:
            log = directory / f"{case_id}.log"
            raw = directory / f"{case_id}.raw"
            if not log.is_file():
                continue  # an export, or a case that kept only its raw
            detected = reported_build(log, raw if raw.is_file() and raw.stat().st_size else None)
            if detected is not None:
                expected = manifest["reported_build"]
                if (build, case_id) in SOLVER_IN_THE_BUILD_NAME_ON_THE_SERVER_ONLY:
                    expected += " -- Alternate Solver"
                assert detected == expected, case_id
                named += 1
        assert named > 50


def test_both_generations_are_recorded():
    """The suite's model of LTspice is checked against the current build and
    against XVII, the two generations the server tells apart."""
    generations = {load_manifest(FIXTURES / build)["generation"] for build in BUILDS}
    assert generations == {"current", "xvii"}


# --------------------------------------------------------------------------
# The opt-in tier: is each installed build still the one that was recorded?
# --------------------------------------------------------------------------

GROUPS = sorted({case.case_id.split("/", 1)[0] for case in CASES.cases})


@pytest.mark.installed_simulators
@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("label", BUILDS)
def test_an_installed_build_still_behaves_as_recorded(label: str, group: str, tmp_path: Path):
    """Record the group again on the installed build and compare.

    A difference is a change in what LTspice does, or something of the
    machine or person recording that the recorder let through. Look at it
    first. For the one, fix the model if the server depended on the old
    behaviour, then record again with ``scripts/record_ltspice_fixtures.py``.
    For the other, teach the recorder: the scrubber for a path, date or
    duration, ``BEHAVIOUR_KEYS`` for a setting.
    """
    build = installed_counterpart(label)
    if isinstance(build, str):
        pytest.skip(build)
    only = [f"{group}/*"]
    recorder.record_build(build, tmp_path / "fresh", only=only, work_root=tmp_path / "work")
    differences = recorder.compare(FIXTURES / label, tmp_path / "fresh" / build.label, only=only)
    version = build.file_version or build.exe.name
    assert not differences, (
        f"LTspice {version} no longer matches the {label} recording:\n  "
        + "\n  ".join(differences[:40])
    )


class TestSettingsSwitch:
    """A build ignores ``-ini`` when the deck's path holds the letters ``ini``."""

    @pytest.mark.parametrize(
        "path",
        ["C:/rec/x_ini0.cir", "C:/rec/mini.cir", "C:/rec/MINI.cir", "D:/Gemini/rec/x.cir"],
    )
    def test_a_path_that_holds_them_is_refused(self, path: str):
        with pytest.raises(RecorderError, match="ignores -ini"):
            recorder.refuse_unread_settings(Path(path), "x")

    def test_the_letters_apart_are_not(self):
        recorder.refuse_unread_settings(Path("C:/rec/in_i.cir"), "x")

    def _cases(self, tmp_path: Path, extra: str = "") -> recorder.CaseFile:
        return load_cases(
            _inputs(
                tmp_path,
                "raw/x.cir",
                '[[case]]\nid = "raw/x_ini0"\nbehaviour = "b"\nsource = "raw/x.cir"\n' + extra,
            )
        )

    def test_a_case_named_with_them_is_refused_before_anything_runs(self, tmp_path: Path):
        with pytest.raises(RecorderError, match="ignores -ini"):
            self._cases(tmp_path)

    def test_a_case_that_names_no_settings_file_has_no_switch_to_lose(self, tmp_path: Path):
        assert self._cases(tmp_path, "settings = false\n").case("raw/x_ini0")


def _menu_item(flags: int, text: str, command: int | None = None) -> bytes:
    """One item of a classic menu template, the form both builds' menus are in."""
    head = flags.to_bytes(2, "little")
    if command is not None:
        head += command.to_bytes(2, "little")
    return head + text.encode("utf-16-le") + b"\0\0"


def _inputs(tmp_path: Path, source: str, cases: str) -> Path:
    """An inputs folder: the bare sheet ``source`` and a cases file of one
    behaviour, ``b``, and ``cases``."""
    (tmp_path / source).parent.mkdir()
    (tmp_path / source).write_text("Version 4\n", encoding="utf-8")
    (tmp_path / "cases.toml").write_text(
        '[behaviour.b]\nsummary = "s"\nmodel = ["m"]\n\n' + cases, encoding="utf-8"
    )
    return tmp_path


def _emf_record(kind: int, *fields: bytes) -> bytes:
    """One record of an enhanced metafile: its type, its size, what it holds."""
    body = b"".join(fields)
    return struct.pack("<II", kind, 8 + len(body)) + body


def _emf_point(x: int, y: int) -> bytes:
    return struct.pack("<2i", x, y)


def _emf_font(handle: int, height: int, escapement: int, weight: int, face: str) -> bytes:
    """An EMR_EXTCREATEFONTINDIRECTW record, the fields a drawing keeps filled in."""
    return _emf_record(
        82,
        struct.pack("<I5i", handle, height, 0, escapement, escapement, weight),
        bytes(8),
        face.encode("utf-16-le").ljust(64, b"\0"),
    )


def _emf_text(
    text: str, at: tuple[int, int], bounds: tuple[int, int, int, int], advances: list[int]
) -> bytes:
    """An EMR_EXTTEXTOUTW record, laid out as both builds write one: the string
    after the fixed fields, and the advances after the string."""
    chars = text.encode("utf-16-le")
    string_at = 76
    return _emf_record(
        84,
        struct.pack("<4i", *bounds),
        struct.pack("<Iff", 1, 1.0, 1.0),
        _emf_point(*at),
        struct.pack("<III", len(text), string_at, 0),
        struct.pack("<4i", 0, 0, -1, -1),
        struct.pack("<I", string_at + len(chars)),
        chars,
        struct.pack(f"<{len(text)}i", *advances),
    )


class TestDrawingOfASheet:
    """What is read from the image a build writes of a sheet."""

    def test_a_stroke_runs_from_where_the_pen_was(self):
        drawing = recorder.read_emf(
            _emf_record(27, _emf_point(1, 2))
            + _emf_record(54, _emf_point(3, 4))
            + _emf_record(54, _emf_point(5, 6))
            + _emf_record(27, _emf_point(7, 8))
            + _emf_record(54, _emf_point(9, 10))
        )
        assert drawing["strokes"] == [[1, 2, 3, 4], [3, 4, 5, 6], [7, 8, 9, 10]]

    def test_a_text_keeps_the_font_and_alignment_it_was_drawn_with(self):
        drawing = recorder.read_emf(
            _emf_font(1, 159, 0, 700, "Tahoma")
            + _emf_font(2, 159, 900, 700, "Tahoma")
            + _emf_record(37, struct.pack("<I", 2))
            + _emf_record(22, struct.pack("<I", 10))
            + _emf_text("66\u00b5", (5, 6), (1, 2, 3, 4), [90, 84, 80])
        )
        assert drawing["texts"] == [
            {
                "text": "66\u00b5",
                "at": [5, 6],
                "bounds": [1, 2, 3, 4],
                "advances": [90, 84, 80],
                "align": 10,
                "font": "Tahoma",
                "height": 159,
                "escapement": 900,
                "weight": 700,
            }
        ]

    def test_an_ellipse_is_kept_by_its_box(self):
        drawing = recorder.read_emf(_emf_record(42, struct.pack("<4i", 1, 2, 3, 4)))
        assert drawing["ellipses"] == [[1, 2, 3, 4]]

    def test_a_record_that_draws_something_unread_is_counted(self):
        # An arc or a polygon would otherwise leave no trace of being missed.
        # The pixel a build sets at the end of a stroke adds nothing to it.
        pixel = _emf_record(15, _emf_point(1, 2), struct.pack("<I", 0))
        arc = _emf_record(45, bytes(32))
        polygon = _emf_record(86, bytes(24))
        assert recorder.read_emf(pixel + polygon + arc + polygon)["other"] == [[45, 1], [86, 2]]

    def test_nothing_of_the_machine_is_kept(self):
        """A file's header gives the display it was written on, and LTspice
        26's description runs on into strings of the program's own."""
        header = _emf_record(1, b"\x00\x0a\x00\x00" * 20, "LTspice image".encode("utf-16-le"))
        drawing = recorder.read_emf(header + _emf_record(27, _emf_point(1, 2)))
        rendered = recorder.render_drawing(drawing)
        assert b"LTspice image" not in rendered
        assert b"2560" not in rendered
        assert json.loads(rendered) == drawing

    def test_a_record_cut_off_ends_the_reading(self):
        whole = _emf_record(27, _emf_point(1, 2)) + _emf_record(54, _emf_point(3, 4))
        assert recorder.read_emf(whole + b"\x36\x00")["strokes"] == [[1, 2, 3, 4]]

    def test_a_drawing_is_ascii_with_one_item_a_line(self):
        drawing = recorder.read_emf(
            _emf_record(27, _emf_point(1, 2))
            + _emf_record(54, _emf_point(3, 4))
            + _emf_record(54, _emf_point(5, 6))
            + _emf_font(1, 159, 0, 700, "Tahoma")
            + _emf_record(37, struct.pack("<I", 1))
            + _emf_text("66\u00b5", (5, 6), (1, 2, 3, 4), [90, 84, 80])
        )
        rendered = recorder.render_drawing(drawing)
        assert rendered.isascii()
        assert rendered.endswith(b"\n")
        lines = rendered.decode("ascii").splitlines()
        assert "[1, 2, 3, 4]," in lines
        assert "[3, 4, 5, 6]" in lines
        assert sum("66" in line for line in lines) == 1

    def test_the_same_drawing_gives_the_same_bytes(self):
        one = recorder.read_emf(_emf_record(27, _emf_point(1, 2)))
        assert recorder.render_drawing(one) == recorder.render_drawing(dict(reversed(one.items())))


@pytest.mark.parametrize(("kind", "kept"), [("save", "asc"), ("draw", "drawn")])
class TestSheetWindowCases:
    """The parts of a case that opens a sheet in the window that run anywhere."""

    def _case(self, tmp_path: Path, kind: str, extra: str = "") -> recorder.Case:
        inputs = _inputs(
            tmp_path,
            "sheets/sheet.asc",
            f'[[case]]\nid = "sheets/x"\nbehaviour = "b"\nkind = "{kind}"\n'
            'source = "sheets/sheet.asc"\n' + extra,
        )
        return load_cases(inputs).case("sheets/x")

    def test_it_opens_the_sheet_and_nothing_else(self, tmp_path: Path, kind: str, kept: str):
        case = self._case(tmp_path, kind)
        build = recorder.Build(Path("C:/apps/LTspice.exe"), "ltspice26", "current", None)
        deck, ini = tmp_path / "work" / case.work_name, tmp_path / "x.ini"
        assert recorder._command(build, case, deck, ini) == [
            str(build.exe),
            deck.as_posix(),
            "-ini",
            str(ini),
        ]

    def test_what_it_keeps_is_what_the_window_wrote(self, tmp_path: Path, kind: str, kept: str):
        case = self._case(tmp_path, kind)
        assert case.kept() == (kept,)
        assert case.work_name == "x.asc"

    def test_it_takes_no_steps(self, tmp_path: Path, kind: str, kept: str):
        with pytest.raises(RecorderError, match="only a plot case"):
            self._case(tmp_path, kind, 'steps = [{ command = "Save" }]\n')


class TestSaveCases:
    """The menu a save case's Save is read from, which runs anywhere."""

    def test_its_save_is_the_schematic_menus_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Several of a build's menus have a Save; the one sent is in the menu
        that also has Label Net, which only the schematic window's does."""
        waveform = (
            b"\0\0\0\0"
            + _menu_item(0x10, "&File")
            + _menu_item(0x80, "&Save Plot Settings\tCtrl+S", 111)
            + _menu_item(0x10 | 0x80, "&Plot Settings")
            + _menu_item(0x80, "Add trace\tCtrl+A", 112)
        )
        schematic = (
            b"\0\0\0\0"
            + _menu_item(0x10, "&File")
            + _menu_item(0x80, "&Save\tCtrl+S", 221)
            + _menu_item(0x10 | 0x80, "&Edit")
            + _menu_item(0x80, "Label &Net\tF4", 222)
        )
        exe = tmp_path / "LTspice.exe"
        exe.write_bytes(b"")
        menus = [pe_menu.menu_items(waveform), pe_menu.menu_items(schematic)]
        monkeypatch.setattr(pe_menu, "menus", lambda _executable: menus)
        recorder.schematic_commands.cache_clear()
        recorder.waveform_commands.cache_clear()
        try:
            assert recorder.schematic_commands(exe) == {"Save": 221, "Label Net": 222}
            assert recorder.waveform_commands(exe) == {
                "Save Plot Settings": 111,
                "Add trace": 112,
            }
            monkeypatch.setattr(pe_menu, "menus", lambda _executable: menus[:1])
            recorder.schematic_commands.cache_clear()
            with pytest.raises(RecorderError, match="no schematic-window menu"):
                recorder.schematic_commands(exe)
        finally:
            recorder.schematic_commands.cache_clear()
            recorder.waveform_commands.cache_clear()


class TestPlotCases:
    """The parts of a plot case that run anywhere: its steps and the menu it reads."""

    def _case_file(self, tmp_path: Path, case: str) -> Path:
        return _inputs(tmp_path, "plot/rc.asc", case)

    def test_a_step_is_a_trace_or_a_command(self, tmp_path: Path):
        inputs = self._case_file(
            tmp_path,
            '[[case]]\nid = "plot/x"\nbehaviour = "b"\nkind = "plot"\nsource = "plot/rc.asc"\n'
            'steps = [{ trace = "V(out)" }, { command = "Add Plot Pane" }]\n',
        )
        (case,) = load_cases(inputs).cases
        assert case.steps == (("trace", "V(out)"), ("command", "Add Plot Pane"))
        assert recorder.DEFAULT_KEEP[case.kind] == ("plt",)

    @pytest.mark.parametrize(
        "steps", ['[{ trace = "V(out)", command = "Add Plot Pane" }]', '[{ pane = "x" }]']
    )
    def test_a_step_that_is_neither_is_refused(self, tmp_path: Path, steps: str):
        inputs = self._case_file(
            tmp_path,
            '[[case]]\nid = "plot/x"\nbehaviour = "b"\nkind = "plot"\nsource = "plot/rc.asc"\n'
            f"steps = {steps}\n",
        )
        with pytest.raises(RecorderError, match="a step is one of"):
            load_cases(inputs)

    def test_a_case_of_another_kind_with_steps_is_refused(self, tmp_path: Path):
        inputs = self._case_file(
            tmp_path,
            '[[case]]\nid = "plot/x"\nbehaviour = "b"\nsource = "plot/rc.asc"\n'
            'steps = [{ trace = "V(out)" }]\n',
        )
        with pytest.raises(RecorderError, match="only a plot case"):
            load_cases(inputs)

    def test_the_plot_settings_go_beside_the_sheet_under_its_name(self, tmp_path: Path):
        inputs = self._case_file(
            tmp_path,
            '[[case]]\nid = "plot/read_x"\nbehaviour = "b"\nkind = "plot"\n'
            'source = "plot/rc.asc"\nplot = "plot/x.plt"\n',
        )
        (inputs / "plot" / "x.plt").write_bytes(b"")
        (case,) = load_cases(inputs).cases
        assert case.copies == {"plot/rc.asc": "read_x.asc", "plot/x.plt": "read_x.plt"}

    def test_a_plot_case_with_nothing_to_read_or_make_is_refused(self, tmp_path: Path):
        inputs = self._case_file(
            tmp_path,
            '[[case]]\nid = "plot/x"\nbehaviour = "b"\nkind = "plot"\nsource = "plot/rc.asc"\n',
        )
        with pytest.raises(RecorderError, match="reads plot settings or makes them"):
            load_cases(inputs)

    def test_a_menu_label_is_the_text_a_case_names(self):
        assert pe_menu.menu_label("&Save Plot Settings\tCtrl+S") == "Save Plot Settings"
        assert pe_menu.menu_label("Save Plot Settings &As...") == "Save Plot Settings As"
        assert pe_menu.menu_label("Add &Plot Pane Below Active Pane") == (
            "Add Plot Pane Below Active Pane"
        )

    def test_a_menu_template_gives_each_item_its_command(self):
        """The classic template form both builds' waveform menus are in."""
        template = (
            b"\0\0\0\0"
            + _menu_item(0x10, "&File")
            + _menu_item(0x80, "&Save Plot Settings\tCtrl+S", 57603)
            + _menu_item(0x10 | 0x80, "&Plot Settings")
            + _menu_item(0, "Add trace\tCtrl+A", 32855)
            + _menu_item(0x80, "Save Plot Settings As...", 32914)
        )
        assert pe_menu.menu_items(template) == [
            (None, "&File"),
            (57603, "&Save Plot Settings\tCtrl+S"),
            (None, "&Plot Settings"),
            (32855, "Add trace\tCtrl+A"),
            (32914, "Save Plot Settings As..."),
        ]


# --------------------------------------------------------------------------
# A build's update prompt, met at the start of a window case
# --------------------------------------------------------------------------

#: A program that stands in for a build at the start of a window case: it puts
#: up a message box titled by its first argument, with the buttons its second
#: names (as MessageBoxW takes them) and the text its third gives, writes the
#: button pressed to its report and exits with it. With no title it puts up
#: nothing and exits 0.
_PROMPTING_BUILD = r"""
import ctypes, sys
title, buttons, text, report = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
answer = ctypes.WinDLL("user32").MessageBoxW(None, text, title, buttons) if title else 0
with open(report, "w", encoding="utf-8") as out:
    out.write(str(answer))
sys.exit(answer)
"""
_MB_OK, _MB_YESNO = 0, 4
_IDNO = 7
_QUESTION = (
    "The last time your installation was updated was 48 days ago.\n   Do you want to update now?"
)
_PROMPT_TEXT = f"Web Sync\n{_QUESTION}"


def _no_desktop_here() -> str | None:
    """Why no window case can be driven here, or None when one can."""
    if sys.platform != "win32":
        return "a window case drives LTspice's window, which needs Windows"
    from ltspice_mcp.lib.hidden_desktop import HiddenDesktop

    with HiddenDesktop(f"ltspice-mcp-recorder-probe-{os.getpid()}") as made:
        if not made.available:
            return "Windows refuses this session a desktop of its own (it is not interactive)"
    return None


def _case_file(tmp_path: Path) -> recorder.Case:
    (tmp_path / "inputs").mkdir()
    inputs = _inputs(
        tmp_path / "inputs",
        "sheets/x.asc",
        '[[case]]\nid = "sheets/x"\nbehaviour = "b"\nkind = "save"\nsource = "sheets/x.asc"\n',
    )
    return load_cases(inputs).case("sheets/x")


@pytest.mark.parametrize("drive", ["drive_save", "drive_draw", "drive_plot"])
class TestUpdatePromptInAWindowCase:
    """A build whose last update check is old asks, in a box titled Web Sync,
    whether to update now. A window case answers No and goes on; it never
    answers Yes, since a build must not update itself or its library under
    the recordings, and it answers no other box.

    A real program stands in for the build, on a desktop of its own, and puts
    up a real box; the case's own driver meets it."""

    @pytest.fixture
    def build_starting(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """A function of a driver's name and a box's title and buttons that
        starts the stand-in, runs the driver on it, and returns how the case
        ended and the button the box was answered with."""
        reason = _no_desktop_here()
        if reason is not None:
            pytest.skip(reason)
        from ltspice_mcp.lib.hidden_desktop import HiddenDesktop
        from ltspice_mcp.lib.windows_job import python_launch

        # The drivers read their commands from the build's menus first.
        menus = [
            pe_menu.menu_items(
                b"\0\0\0\0"
                + _menu_item(0, "&Save\tCtrl+S", 221)
                + _menu_item(0, "Label &Net\tF4", 222)
                + _menu_item(0, "Zoom to &Fit", 223)
                + _menu_item(0x80, "Write image to .emf file", 224)
            ),
            pe_menu.menu_items(
                b"\0\0\0\0"
                + _menu_item(0, "&Save Plot Settings\tCtrl+S", 111)
                + _menu_item(0x80, "Add trace\tCtrl+A", 112)
            ),
        ]
        monkeypatch.setattr(pe_menu, "menus", lambda _executable: menus)
        recorder.schematic_commands.cache_clear()
        recorder.waveform_commands.cache_clear()
        script = tmp_path / "prompting_build.py"
        script.write_text(_PROMPTING_BUILD, encoding="utf-8")
        report = tmp_path / "answer.txt"
        work = tmp_path / "work"
        work.mkdir()
        python, launch_env = python_launch()
        exe = tmp_path / "LTspice.exe"
        exe.write_bytes(b"")
        build = recorder.Build(exe, "ltspice26", "current", None)
        case = _case_file(tmp_path)

        def run(
            drive: str, title: str, buttons: int, text: str = _QUESTION
        ) -> tuple[recorder._Ended, str | None]:
            with HiddenDesktop(f"ltspice-mcp-recorder-test-{os.getpid()}") as desktop:
                command = [python, str(script), title, str(buttons), text, str(report)]
                with desktop.start(command, env=launch_env) as process:
                    try:
                        ended = getattr(recorder, drive)(
                            process, desktop, build, case, work, LIVENESS_S
                        )
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait()
            answer = report.read_text(encoding="utf-8") if report.is_file() else None
            return ended, answer

        yield run
        recorder.schematic_commands.cache_clear()
        recorder.waveform_commands.cache_clear()

    def test_the_prompt_is_answered_no_and_the_case_waits_on(self, build_starting, drive: str):
        """Answered, the case does not stop on the box: it waits on, here
        until the stand-in exits, which ends the case as an exit."""
        ended, answer = build_starting(drive, "Web Sync", _MB_YESNO)
        assert answer == str(_IDNO)
        assert ended == recorder._Ended(stopped=False, exit_code=_IDNO, dismissed=(_PROMPT_TEXT,))

    def test_with_no_prompt_nothing_is_answered(self, build_starting, drive: str):
        ended, answer = build_starting(drive, "", _MB_YESNO)
        assert answer == "0"
        assert ended == recorder._Ended(stopped=False, exit_code=0)

    def test_a_prompt_with_no_no_button_stops_the_case(self, build_starting, drive: str):
        """Only No is ever sent: a Web Sync box that cannot be answered No is
        a box the build waits on, as any other is."""
        ended, answer = build_starting(drive, "Web Sync", _MB_OK)
        assert answer is None
        assert ended.stopped and ended.dialog == _PROMPT_TEXT and not ended.dismissed

    def test_a_box_of_that_title_asking_something_else_is_not_answered(
        self, build_starting, drive: str
    ):
        ended, answer = build_starting(drive, "Web Sync", _MB_YESNO, "Download the new models?")
        assert answer is None
        assert ended.stopped and ended.dialog == "Web Sync\nDownload the new models?"
        assert not ended.dismissed

    def test_another_box_is_not_answered(self, build_starting, drive: str):
        ended, answer = build_starting(drive, "LTspice", _MB_YESNO)
        assert answer is None
        assert ended.stopped and ended.dialog is not None
        assert ended.dialog.startswith("LTspice\n") and not ended.dismissed


@pytest.mark.skipif(sys.platform != "win32", reason="the recorder records only on Windows")
def test_the_output_names_each_prompt_answered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Each answer is told, with the case and what the box said, so a
    recording made past a prompt says so; the manifest entry is the case's own.
    The case's run is stood in for: what is under test is the telling."""
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    (appdata / "LTspice.ini").write_bytes(b"[Options]\r\nUUID=1\r\n")
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    exe = tmp_path / "LTspice.exe"
    exe.write_bytes(b"MZ")
    build = recorder.Build(exe, "ltspice26", "current", None)
    case = _case_file(tmp_path)
    entry = {"behaviour": "b", "kind": "save", "outputs": {}, "reported_build": None}

    def answered_once(*_args: object, **_kwargs: object) -> recorder.CaseResult:
        return recorder.CaseResult(entry=dict(entry), files={}, dismissed=(_PROMPT_TEXT,))

    monkeypatch.setattr(recorder, "run_case", answered_once)
    told: list[str] = []
    manifest = recorder.record_build(
        build,
        tmp_path / "out",
        inputs=tmp_path / "inputs",
        work_root=tmp_path / "w",
        notice=told.append,
    )
    assert told == [
        f"ltspice26: {case.case_id}: answered No to the build's update prompt (Web Sync; "
        "The last time your installation was updated was 48 days ago.; "
        "Do you want to update now?)"
    ]
    assert manifest["cases"][case.case_id] == entry


# --------------------------------------------------------------------------
# Cases that write a probe file into the build's library
# --------------------------------------------------------------------------


def _library_inputs(tmp_path: Path, library: str) -> Path:
    """An inputs folder with one run case writing ``library`` (a TOML inline
    table) into the build's library."""
    (tmp_path / "inputs").mkdir()
    inputs = _inputs(
        tmp_path / "inputs",
        "deck/x.cir",
        f'[[case]]\nid = "deck/x"\nbehaviour = "b"\nsource = "deck/x.cir"\nlibrary = {library}\n',
    )
    (inputs / "deck" / "probe.lib").write_bytes(b"* probe\n")
    return inputs


class TestLibraryProbes:
    @pytest.fixture
    def library(self, tmp_path: Path) -> Path:
        root = tmp_path / "lib"
        (root / "sub").mkdir(parents=True)
        (root / "cmp").mkdir()
        return root

    @pytest.mark.parametrize(
        "destination",
        [
            "sub/probe.lib",
            "sub/../ltmcp_probe_a.lib",
            "../ltmcp_probe_a.lib",
            "/tmp/ltmcp_probe_a.lib",
            "C:/ltmcp_probe_a.lib",
            "sym/ltmcp_probe_a.lib",
            "sub\\ltmcp_probe_a.lib",
            "sub/vendor/ltmcp_probe_a.lib",
        ],
    )
    def test_a_destination_outside_the_probe_names_and_folders_is_refused_on_reading(
        self, tmp_path: Path, destination: str
    ):
        inputs = _library_inputs(tmp_path, f"{{ '{destination}' = 'deck/probe.lib' }}")

        with pytest.raises(RecorderError, match="library destination"):
            load_cases(inputs)

    @pytest.mark.parametrize(
        "destination",
        [
            "sub/ltmcp_probe_a.lib",
            "cmp/ltmcp_probe_b.lib",
            "ltmcp_probe_e.lib",
            "sub/ltmcp_probe_dir/ltmcp_probe_d.lib",
        ],
    )
    def test_a_probe_in_lib_sub_or_cmp_is_written_and_removed(
        self, tmp_path: Path, library: Path, destination: str
    ):
        inputs = _library_inputs(tmp_path, f"{{ '{destination}' = 'deck/probe.lib' }}")
        case = load_cases(inputs).case("deck/x")
        before = sorted(library.rglob("*"))

        with recorder.probes_in_library(case, inputs, library) as record:
            assert (library / destination).read_bytes() == b"* probe\n"

        assert record == {"written": [destination], "removed": [destination], "left": []}
        assert sorted(library.rglob("*")) == before

    def test_nothing_is_written_when_a_destination_exists(self, tmp_path: Path, library: Path):
        inputs = _library_inputs(
            tmp_path,
            '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib", "cmp/ltmcp_probe_b.lib" = "deck/probe.lib" }',
        )
        case = load_cases(inputs).case("deck/x")
        (library / "cmp" / "ltmcp_probe_b.lib").write_bytes(b"someone's own")

        with (
            pytest.raises(RecorderError, match="will not write over"),
            recorder.probes_in_library(case, inputs, library),
        ):
            pytest.fail("the case ran")

        assert not (library / "sub" / "ltmcp_probe_a.lib").exists()
        assert (library / "cmp" / "ltmcp_probe_b.lib").read_bytes() == b"someone's own"

    @staticmethod
    def _failing_write(monkeypatch: pytest.MonkeyPatch) -> None:
        """A probe's write that stops part way, as a full disk stops it."""
        opened = Path.open

        class HalfWriter:
            def __init__(self, handle):
                self.handle = handle

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.handle.close()

            def write(self, data: bytes) -> int:
                self.handle.write(data[:3])
                self.handle.flush()
                raise OSError(28, "No space left on device")

        def open_(path: Path, mode: str = "r", *args, **kwargs):
            handle = opened(path, mode, *args, **kwargs)
            return HalfWriter(handle) if mode == "xb" else handle

        monkeypatch.setattr(Path, "open", open_)

    def test_a_probe_whose_write_fails_is_removed(
        self, tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
    ):
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        case = load_cases(inputs).case("deck/x")
        self._failing_write(monkeypatch)

        with (
            pytest.raises(OSError, match="No space left"),
            recorder.probes_in_library(case, inputs, library),
        ):
            pytest.fail("the case ran")

        assert recorder.leftover_probes(library) == []

    def test_a_failed_probe_that_cannot_be_removed_is_named(
        self, tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch
    ):
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        case = load_cases(inputs).case("deck/x")
        self._failing_write(monkeypatch)
        target = library / "sub" / "ltmcp_probe_a.lib"
        unlink = Path.unlink

        def kept(path: Path, missing_ok: bool = False) -> None:
            if path == target:
                raise PermissionError(13, "in use")
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", kept)

        with (
            pytest.raises(RecorderError, match=r"could not be removed") as refused,
            recorder.probes_in_library(case, inputs, library),
        ):
            pytest.fail("the case ran")

        assert str(target) in str(refused.value)

    def test_the_probe_is_removed_when_the_case_raises(self, tmp_path: Path, library: Path):
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        case = load_cases(inputs).case("deck/x")

        with (
            pytest.raises(RuntimeError, match="the run broke"),
            recorder.probes_in_library(case, inputs, library),
        ):
            raise RuntimeError("the run broke")

        assert recorder.leftover_probes(library) == []

    def test_a_probe_changed_after_it_was_written_is_left_and_named(
        self, tmp_path: Path, library: Path
    ):
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        case = load_cases(inputs).case("deck/x")

        with recorder.probes_in_library(case, inputs, library) as record:
            (library / "sub" / "ltmcp_probe_a.lib").write_bytes(b"changed")

        assert record["left"] == ["sub/ltmcp_probe_a.lib"] and record["removed"] == []
        assert (library / "sub" / "ltmcp_probe_a.lib").read_bytes() == b"changed"

    @pytest.fixture
    def build(self, tmp_path: Path, library: Path, monkeypatch: pytest.MonkeyPatch):
        """A build whose library is ``library``. Running a case is stood in
        for: what is under test is what happens around it."""
        local = tmp_path / "local"
        (local / "LTspice").mkdir(parents=True)
        library.rename(local / "LTspice" / "lib")
        monkeypatch.setenv("LOCALAPPDATA", str(local))
        # A home of the test's own: the temporary folder sits in the real
        # profile on Windows and carries the user name, which the recorder
        # refuses to write into a recording.
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
        monkeypatch.setattr(recorder, "unavailable_reason", lambda _build: None)
        monkeypatch.setattr(
            recorder, "recording_desktop", lambda: type("D", (), {"close": lambda self: None})()
        )
        monkeypatch.setattr(recorder, "executable_record", lambda _build: {"name": "LTspice.exe"})
        ran: list[bool] = []

        def run_case(*_args: object, **_kwargs: object) -> recorder.CaseResult:
            ran.append((local / "LTspice" / "lib" / "sub" / "ltmcp_probe_a.lib").is_file())
            entry = {"behaviour": "b", "kind": "run", "outputs": {}, "reported_build": None}
            return recorder.CaseResult(entry=entry, files={})

        monkeypatch.setattr(recorder, "run_case", run_case)
        exe = tmp_path / "LTspice.exe"
        exe.write_bytes(b"MZ")
        return recorder.Build(exe, "ltspice26", "current", None), local / "LTspice" / "lib", ran

    def test_a_case_writing_the_library_runs_only_once_the_files_are_agreed_to(
        self, tmp_path: Path, build
    ):
        build, library, ran = build
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        shown: list[list[str]] = []

        refused = recorder.record_build(
            build,
            tmp_path / "out",
            inputs=inputs,
            work_root=tmp_path / "w",
            library_consent=lambda files: shown.append(list(files)) or False,
        )
        assert "deck/x" not in refused["cases"] and ran == []
        assert shown == [[f"deck/x: {library}{os.sep}{Path('sub/ltmcp_probe_a.lib')}"]]

        agreed = recorder.record_build(
            build,
            tmp_path / "out",
            inputs=inputs,
            work_root=tmp_path / "w",
            library_consent=lambda files: True,
        )
        assert ran == [True]
        assert agreed["cases"]["deck/x"]["library"] == {
            "written": ["sub/ltmcp_probe_a.lib"],
            "removed": ["sub/ltmcp_probe_a.lib"],
        }
        assert recorder.leftover_probes(library) == []

    def test_a_probe_left_by_an_earlier_run_stops_the_recording_and_is_kept(
        self, tmp_path: Path, build
    ):
        build, library, ran = build
        inputs = _library_inputs(tmp_path, '{ "sub/ltmcp_probe_a.lib" = "deck/probe.lib" }')
        left = library / "cmp" / "ltmcp_probe_z.lib"
        left.write_bytes(b"left")

        with pytest.raises(RecorderError, match=r"ltmcp_probe_z\.lib"):
            recorder.record_build(
                build,
                tmp_path / "out",
                inputs=inputs,
                work_root=tmp_path / "w",
                library_consent=lambda files: True,
            )

        assert ran == [] and left.read_bytes() == b"left"
