"""Which file a card of a staged copy names, and which file a relative name on
a card in an included file is.

Measured on ngspice-42 and ngspice-47. For a relative name, both look in the
folder they were started in first, on every head and at every depth; the
server does not choose that folder. After it ngspice-42 looks in the card's
folder for ``.include`` and in the deck's for ``.lib <file> <section>``, and
ngspice-47 in the deck's folder, then the card's. So outside LTspice staging
writes full paths (``deck_staging._write_card_path``), and a relative name is
taken only where the card's folder and the deck's leave one file
(``deck_staging.locate_reference``).

In the live tests the server's process works in the deck's folder, the card's
or an unrelated one, and a file of the same name with another value is in
each: the value tells which file ngspice read.
"""

from __future__ import annotations

import ast
import asyncio
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import NetlistError, PathSecurityError
from ltspice_mcp.lib import lint_rules, wsl
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    LibraryReader,
    StagedDeck,
    card_sections,
    is_absolute_reference,
    locate_reference,
    scan_include_references,
    stage_deck,
    staged_card_reference_targets,
    staged_reference_target,
    staged_reference_targets,
)
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.netlist_diff import read_deck
from ltspice_mcp.lib.netlist_graph import parse_netlist_graph
from ltspice_mcp.lib.result_observations import deck_ngspice_interp
from ltspice_mcp.lib.run_preflight import preflight_deck
from ltspice_mcp.lib.runner_base import collect_run_outcome
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_lex import lex_for_edit
from ltspice_mcp.state import SessionState
from tests._source_scan import modules, scopes
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    fake_artifact_paths,
    needs_controlled_startup,
    symlink_or_skip,
    terminal_experiment,
)
from tests.test_completion_logs import captured_completion_facts, left_beside

needs_ngspice = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")

#: The resistance each file gives, by the folder it is in; 1 V across it.
BESIDE_THE_CARD, BESIDE_THE_DECK, UNRELATED = "1k", "100", "10"
STARTS = ("deck", "parts", "elsewhere")


def _write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding, newline="\n")
    return path


def _value(name: str, ohms: str) -> str:
    """A file that sets the parameter ``name``, with no section."""
    return f"* {name}\n.param {name}={ohms}\n"


def _section(name: str, ohms: str) -> str:
    """A library whose section ``ff`` sets the parameter ``name``."""
    return f"* {name}\n.lib ff\n.param {name}={ohms}\n.endl ff\n"


def _deck(folder: Path, cards: str, names: list[str], encoding: str = "utf-8") -> Path:
    """A deck with a 1 V source across a resistor for each of ``names``, the
    parameter that gives its value."""
    pairs = "".join(f"V{n} {n} 0 1\nR{n} {n} 0 {{{n}}}\n" for n in names)
    return _write(folder / "deck.cir", f"* deck\n{cards}{pairs}.op\n.end\n", encoding)


def _session(work_dir: Path, mode: str = "kiltpsa", allowed: Path | None = None) -> SessionState:
    config = ServerConfig(
        simulator="ngspice",
        working_dir=work_dir,
        allowed_paths=[allowed or work_dir],
        ngbehavior=mode,
        log_level="DEBUG",
    )
    return SessionState.create(config, detect_simulators(config))


async def _run(state: SessionState, deck: Path, **extra: Any) -> dict[str, Any]:
    execution = {"simulator": "ngspice", "wait_s": LIVENESS_S, **extra.pop("execution", {})}
    return await terminal_experiment(
        state,
        {
            "request_id": "names",
            "circuits": [{"path": str(deck)}],
            "execution": execution,
            **extra,
        },
    )


async def _currents(state: SessionState, receipt: dict[str, Any], names: list[str]) -> dict:
    """The current each source drives, in mA, one value per case."""
    assert receipt["status"] == "completed", receipt.get("failures", receipt)
    read = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": receipt["job_id"]}],
        recipes=[{"key": n, "metric": "value", "expr": f"I(V{n})"} for n in names],
    )
    return {
        n: [abs(row["value"]["value"]) * 1e3 for row in read["results"][n]["values"]]
        for n in names
    }


def _stage(deck: Path, dialect: str | None = "ngspice", **options: Any) -> StagedDeck:
    return stage_deck(
        deck,
        deck.parent.parent / "stage",
        None,
        origin=deck,
        dialect=dialect,
        **options,
    )


def _card_names(text: str, *, depth: int) -> list[str]:
    """The file each include and library card of a staged copy names."""
    return [
        reference.raw_path
        for reference in scan_include_references(
            lex_for_edit(text, deck=depth == 0).read,
            Path("/staged/copy.inc"),
            family=None,
            depth=depth,
            exists=lambda _path: False,
        )
    ]


# --------------------------------------------------------------------------
# Which file ngspice reads (live)
# --------------------------------------------------------------------------


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("started_in", STARTS)
@pytest.mark.parametrize("mode", ["kiltpsa", "hsa"])
async def test_a_file_named_by_its_full_path_in_an_included_file_is_the_file_read(
    mode: str, started_in: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every head, one to three includes deep, one name with a space, and a
    library read by a card inside a library section: each card names a file
    beside it, and a file of that name is beside the deck and in an unrelated
    folder."""
    project = work_dir / "proj"
    folders = [
        project / "parts",
        project / "parts" / "two",
        project / "parts" / "two" / "three",
    ]
    names: list[str] = []
    chain = ""
    for depth, folder in reversed(list(enumerate(folders, start=1))):
        cards = [f"i{depth}", f"n{depth}", f"l{depth}"]
        heads = {
            f"i{depth}": f'.include "{folder / f"i{depth} x.i"}"',
            f"n{depth}": f'.inc "{folder / f"n{depth}.i"}"',
            f"l{depth}": f'.lib "{folder / f"l{depth}.lib"}"' + (" ff" if mode == "hsa" else ""),
        }
        files = {f"i{depth}": f"i{depth} x.i", f"n{depth}": f"n{depth}.i"}
        files[f"l{depth}"] = f"l{depth}.lib"
        for name in cards:
            text = _section if mode == "hsa" and name.startswith("l") else _value
            _write(folder / files[name], text(name, BESIDE_THE_CARD))
            _write(project / files[name], text(name, BESIDE_THE_DECK))
            _write(work_dir / "elsewhere" / files[name], text(name, UNRELATED))
            if folder != folders[0]:
                _write(folders[0] / files[name], text(name, UNRELATED))
        names += cards
        lines = "\n".join(heads.values())
        nested = _write(folder / f"level{depth}.inc", f"* level {depth}\n{lines}\n{chain}")
        chain = f'.include "{nested}"\n'
    if mode == "hsa":
        inner = project / "parts" / "inner.lib"
        for folder, ohms in (
            (inner.parent, BESIDE_THE_CARD),
            (project, BESIDE_THE_DECK),
            (work_dir / "elsewhere", UNRELATED),
        ):
            _write(folder / "inner.lib", _section("q", ohms))
        outer = _write(
            project / "parts" / "outer.lib", f'* outer\n.lib tt\n.lib "{inner}" ff\n.endl tt\n'
        )
        chain += f'.lib "{outer}" tt\n'
        names.append("q")
    deck = _deck(project, chain, names)
    monkeypatch.chdir(
        {"deck": project, "parts": folders[0]}.get(started_in, work_dir / started_in)
    )

    state = _session(work_dir, mode)
    receipt = await _run(state, deck)

    currents = await _currents(state, receipt, names)
    assert currents == {name: [pytest.approx(1.0)] for name in names}


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("started_in", STARTS)
@pytest.mark.parametrize(
    ("beside", "ohms", "expected"),
    [("parts", BESIDE_THE_CARD, 1.0), ("deck", BESIDE_THE_DECK, 10.0)],
)
async def test_a_relative_name_in_an_included_file_is_the_one_file_of_that_name(
    beside: str,
    ohms: str,
    expected: float,
    started_in: str,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The file is beside the card only, or beside the deck only. Another is
    in an unrelated folder, which is not one the name is read from."""
    project = work_dir / "proj"
    where = {"deck": project, "parts": project / "parts", "elsewhere": work_dir / "elsewhere"}
    for folder, resistance in ((where[beside], ohms), (where["elsewhere"], UNRELATED)):
        _write(folder / "c.i", _value("i", resistance))
        _write(folder / "c.lib", _section("l", resistance))
    _write(where["parts"] / "s.inc", "* s\n.include c.i\n.lib c.lib ff\n")
    deck = _deck(project, ".include parts/s.inc\n", ["i", "l"])
    monkeypatch.chdir(where[started_in])

    state = _session(work_dir, "hsa")
    receipt = await _run(state, deck)

    assert await _currents(state, receipt, ["i", "l"]) == {
        "i": [pytest.approx(expected)],
        "l": [pytest.approx(expected)],
    }


@needs_ngspice
@pytest.mark.asyncio
async def test_each_case_reads_its_own_copy_of_a_file_two_includes_deep(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """An edit of a part below another include copies both files for the case,
    and each copy's card names the case's copy, not the shared one."""
    project = work_dir / "proj"
    _write(project / "parts" / "outer.inc", "* outer\n.include inner/part.inc\n")
    part = _write(project / "parts" / "inner" / "part.inc", "* part\nR1 a 0 1k\n")
    original = part.read_bytes()
    deck = _write(project / "deck.cir", "* deck\n.include parts/outer.inc\nVa a 0 1\n.op\n.end\n")
    elsewhere = work_dir / "elsewhere"
    # Names the relative cards of the case's copies would give.
    for index in range(2):
        _write(elsewhere / "inner" / f"case-{index:04d}__part.inc", "* decoy\nR1 a 0 10\n")
    monkeypatch.chdir(elsewhere)

    state = _session(work_dir)
    receipt = await _run(
        state, deck, variations=[{"kind": "assign", "assign": {"R1": ["2k", "4k"]}}]
    )

    assert await _currents(state, receipt, ["a"]) == {
        "a": [pytest.approx(0.5), pytest.approx(0.25)]
    }
    assert part.read_bytes() == original


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("cp1252_file", ["deck", "include"])
@pytest.mark.parametrize("varied", [False, True])
async def test_a_cp1252_file_names_its_copy_in_a_non_ascii_folder(
    cp1252_file: str, varied: bool, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice opens a path only as UTF-8, so a copy that names one with a
    character outside ASCII is written in UTF-8, whatever its source is in,
    and a case's copy is written in the codec recorded for it."""
    project = work_dir / "proj"
    encodings = {"deck": "utf-8", "include": "utf-8", cp1252_file: "cp1252"}
    mark = {name: "* at 25 °C\n" if name == cp1252_file else "" for name in encodings}
    _write(project / "parts" / "c.i", _value("i", BESIDE_THE_CARD))
    _write(work_dir / "elsewhere" / "c.i", _value("i", UNRELATED))
    _write(
        project / "parts" / "s.inc",
        f"* s\n{mark['include']}.include c.i\nRt t 0 1k\n",
        encodings["include"],
    )
    deck = _deck(
        project, f"{mark['deck']}.include parts/s.inc\nVt t 0 1\n", ["i"], encodings["deck"]
    )
    monkeypatch.chdir(work_dir / "elsewhere")

    server = work_dir / "wé"
    server.mkdir()
    state = _session(server, allowed=work_dir)
    extra = {"variations": [{"kind": "assign", "assign": {"Rt": ["2k"]}}]} if varied else {}
    receipt = await _run(state, deck, **extra)

    assert await _currents(state, receipt, ["i", "t"]) == {
        "i": [pytest.approx(1.0)],
        "t": [pytest.approx(0.5 if varied else 1.0)],
    }


@needs_ngspice
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_recoverable_run_reads_the_file_an_ordinary_one_does(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A recoverable run starts ngspice in a folder of its own and checks that
    every file its frozen deck names is frozen with it."""
    project = work_dir / "proj"
    named = _write(project / "parts" / "c.lib", _section("l", BESIDE_THE_CARD))
    _write(work_dir / "elsewhere" / "c.lib", _section("l", UNRELATED))
    _write(project / "parts" / "s.inc", f'* s\n.lib "{named}" ff\n')
    deck = _deck(project, ".include parts/s.inc\n", ["l"])
    monkeypatch.chdir(work_dir / "elsewhere")
    state = _session(work_dir, "hsa")

    ordinary = await _run(state, deck, request_id="ordinary")
    recoverable = await _run(
        state, deck, request_id="recoverable", execution={"recoverable": True}
    )

    expected = {"l": [pytest.approx(1.0)]}
    assert await _currents(state, recoverable, ["l"]) == expected
    assert await _currents(state, ordinary, ["l"]) == expected


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_a_name_that_needs_quotes_keeps_them(nested: bool, work_dir: Path):
    """A semicolon outside quotes starts a comment, so a card that lost the
    quotes would name the file up to it."""
    project = work_dir / "proj"
    folder = project / "parts" if nested else project
    _write(folder / "grid;fine.inc", "* f\nRt t 0 1k\n")
    card = '.include "grid;fine.inc"\n'
    if nested:
        _write(folder / "s.inc", f"* s\n{card}")
        card = ".include parts/s.inc\n"
    deck = _deck(project, f"{card}Vt t 0 1\n", [])
    state = _session(work_dir)

    plain = await _run(state, deck, request_id="plain")
    varied = await _run(
        state,
        deck,
        request_id="varied",
        variations=[{"kind": "assign", "assign": {"Rt": ["2k"]}}],
    )

    assert await _currents(state, plain, ["t"]) == {"t": [pytest.approx(1.0)]}
    assert await _currents(state, varied, ["t"]) == {"t": [pytest.approx(0.5)]}


# --------------------------------------------------------------------------
# A sectioned library whose path has a space
# --------------------------------------------------------------------------


def _sectioned(project: Path, *, nested: bool) -> Path:
    _write(project / "parts" / "c.lib", _section("l", BESIDE_THE_CARD))
    card = ".lib parts/c.lib ff\n"
    if nested:
        _write(project / "parts" / "s.inc", f'* s\n.lib "{project / "parts" / "c.lib"}" ff\n')
        card = ".include parts/s.inc\n"
    return _deck(project, card, ["l"])


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
async def test_a_sectioned_library_under_a_folder_with_a_space_is_read_or_says_how_to_go_on(
    nested: bool, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice-42 cuts the path at its space and ngspice-47 reads it. Where it
    fails, the hint's way on, a working folder with no space, runs the deck."""
    deck = _sectioned(work_dir / "proj", nested=nested)
    monkeypatch.chdir(work_dir / "proj" / "parts")
    spaced = work_dir / "my work"
    spaced.mkdir()
    state = _session(spaced, "hsa", allowed=work_dir)

    receipt = await _run(state, deck)

    if receipt["status"] != "completed":
        (failure,) = receipt["failures"]
        assert failure["code"] == "ngspice_lib_path_space", failure
        assert failure["evidence"]["library_path"] in map(str, spaced.rglob("c.lib"))
        assert "start the server in a folder whose path has no space" in failure["hint"]
        unspaced = work_dir / "my_work"
        unspaced.mkdir()
        state = _session(unspaced, "hsa", allowed=work_dir)
        receipt = await _run(state, deck)
    assert await _currents(state, receipt, ["l"]) == {"l": [pytest.approx(1.0)]}


@needs_ngspice
@pytest.mark.asyncio
async def test_a_library_under_a_project_folder_with_a_space_is_read_once_that_is_renamed(
    work_dir: Path,
):
    """The server's copy keeps the names of the folders above the library, so
    its path can hold a space the working folder does not."""
    project = work_dir / "my proj"
    deck = _sectioned(project, nested=False)
    server = work_dir / "server"
    server.mkdir()
    state = _session(server, "hsa", allowed=work_dir)

    receipt = await _run(state, deck)

    if receipt["status"] != "completed":
        (failure,) = receipt["failures"]
        assert failure["code"] == "ngspice_lib_path_space", failure
        assert "my proj" in failure["evidence"]["library_path"]
        assert "another folder on that path or the file has it, rename that one" in failure["hint"]
        project.rename(work_dir / "my_proj")
        receipt = await _run(state, work_dir / "my_proj" / deck.name, request_id="renamed")
    assert await _currents(state, receipt, ["l"]) == {"l": [pytest.approx(1.0)]}


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("by_full_path", [False, True])
async def test_the_ways_on_from_a_missing_include_work(by_full_path: bool, work_dir: Path):
    """A card of a file read in place is ngspice's to look up."""
    project = work_dir / "proj"
    live = _write(work_dir / "outside" / "live.inc", "* live\n.include wrong.i\n")
    value = _write(live.parent / "c.i", _value("i", BESIDE_THE_CARD))
    deck = _deck(project, f'.include "{live}"\n', ["i"])
    state = _session(project)
    receipt = await _run(state, deck, allow_live_includes=True)

    (failure,) = receipt["failures"]
    assert failure["code"] == "missing_include", failure
    assert "Correct that name on the card, or name the file by its full path" in failure["hint"]
    _write(live, f"* live\n.include {value if by_full_path else value.name}\n")
    receipt = await _run(state, deck, allow_live_includes=True, request_id="corrected")
    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}


@needs_ngspice
@pytest.mark.asyncio
async def test_a_file_read_in_place_says_its_names_are_not_checked_and_where_they_are_read(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The server does not open a file outside the allowed folders, so it
    cannot say which file a card of it names. It says so, with the folder
    ngspice reads that name from, and each way on it names gives the file
    beside the card."""
    project, start = work_dir / "proj", work_dir / "start"
    live = _write(work_dir / "out" / "l.inc", "* live\n.include c.i\n")
    beside = _write(live.parent / "c.i", _value("i", BESIDE_THE_CARD))
    _write(start / "c.i", _value("i", "10k"))
    deck = _deck(project, f'.include "{live}"\n', ["i"])
    monkeypatch.chdir(start)

    state = _session(project)
    receipt = await _run(state, deck, allow_live_includes=True)

    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(0.1)]}
    (said,) = [o for o in receipt["observations"] if o["code"] == "live_include"]
    assert said["evidence"]["started_in"] == str(start)
    assert "the files its cards name are not checked, not copied" in said["detail"]
    assert f"first in {start}, the folder it is started in" in said["detail"]
    assert f"add {live.parent} to [security] allowed_paths" in said["detail"]
    assert "or write full paths on its cards" in said["detail"]

    config = ServerConfig(
        simulator="ngspice", working_dir=project, allowed_paths=[project, live.parent]
    )
    allowed = SessionState.create(config, detect_simulators(config))
    receipt = await _run(allowed, deck, allow_live_includes=True, request_id="allowed")
    assert await _currents(allowed, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}
    assert "live_include" not in [o["code"] for o in receipt.get("observations", [])]

    _write(live, f'* live\n.include "{beside}"\n')
    receipt = await _run(state, deck, allow_live_includes=True, request_id="full-paths")
    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}


@pytest.mark.parametrize("dialect", ["ngspice", "ltspice", "qspice", "xyce"])
def test_only_ngspice_is_said_to_look_where_it_was_started(dialect: str, tmp_path: Path):
    """No recording says where the others look for a name in such a file."""
    project = tmp_path / "proj"
    live = _write(tmp_path / "out" / "l.inc", "* live\n")
    deck = _deck(project, f'.include "{live}"\n', [])

    staged = stage_deck(
        deck,
        tmp_path / "stage",
        [project],
        origin=deck,
        dialect=dialect,
        allow_live_includes=True,
    )

    (said,) = [o for o in staged.observations if o["code"] == "live_include"]
    assert ("started_in" in said["evidence"]) is (dialect == "ngspice")
    assert said["detail"].endswith("staged snapshot hash.") is (dialect != "ngspice")


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    ("folder", "names_the_start", "code"),
    [
        ("my work", True, "ngspice_lib_path_space"),
        # The missing file is another one than the library cut at its space.
        ("my work", False, "missing_include"),
        ("my_work", True, "missing_include"),
    ],
)
async def test_a_missing_library_is_a_path_cut_at_a_space_only_where_it_is_the_start_of_one(
    folder: str,
    names_the_start: bool,
    code: str,
    nested: bool,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The log is the one ngspice-42 writes, so this holds on every host."""
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "hsa")
    deck = _sectioned(work_dir / "proj", nested=nested)
    server = work_dir / folder
    server.mkdir()

    def submit(self, netlist: Path, run_filename: str, callback, **_kwargs):
        log = fake_artifact_paths(self.output_folder, run_filename)[1].with_suffix(".fail")
        library = next(server.rglob("c.lib"))
        name = str(library).split(" ")[0] if names_the_start else str(server.parent / "other")
        log.write_text(f"Error: Could not find library file {name}\n", encoding="utf-8")
        self.loop.call_soon_threadsafe(
            callback,
            collect_run_outcome(
                ".",
                str(log),
                left=left_beside(log),
                logs=captured_completion_facts(log.parent, log),
                netlist=netlist,
                simulator=self.simulator_class,
                ngbehavior="hsa",
            ),
        )
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    state = SessionState.create(
        ServerConfig(
            simulator="ngspice", working_dir=server, allowed_paths=[work_dir], ngbehavior="hsa"
        ),
        available={"ngspice": NGspiceSimulator},
    )

    (failure,) = (await _run(state, deck))["failures"]

    assert failure["code"] == code, failure
    if code == "missing_include":
        assert "beside" not in failure["hint"] and "full path" in failure["hint"]


# --------------------------------------------------------------------------
# Which file a relative name in an included file is
# --------------------------------------------------------------------------


def _two_files(root: Path, card: str = ".include c.i") -> Path:
    """A deck whose included file names ``c.i``, one beside each of them."""
    project = root / "proj"
    _write(project / "parts" / "c.i", _value("i", BESIDE_THE_CARD))
    _write(project / "c.i", _value("i", BESIDE_THE_DECK))
    _write(project / "parts" / "s.inc", f"* s\n{card}\n")
    return _deck(project, ".include parts/s.inc\n", ["i"])


NGSPICE = SemanticProfile("ngspice", "kiltpsa")


def _linked(work_dir: Path, *, beside_the_target: bool = True) -> Path:
    """A deck whose included file is a link to one in another folder, with a
    ``c.i`` beside the link and, when asked, another beside its target."""
    project = work_dir / "proj"
    target = _write(work_dir / "sh" / "s.inc", "* s\n.include c.i\n")
    _write(project / "parts" / "c.i", _value("i", BESIDE_THE_CARD))
    if beside_the_target:
        _write(target.parent / "c.i", _value("i", UNRELATED))
    symlink_or_skip(project / "parts" / "s.inc", target)
    return _deck(project, ".include parts/s.inc\n", ["i"])


def _read_by(deck: Path) -> dict[str, str]:
    """What each reader of a deck's files answers for it, staging, the
    hierarchy, the lint and the comparison: ``read``, or its refusal."""
    answers: dict[str, str] = {}
    try:
        _stage(deck)
        answers["staging"] = "read"
    except DeckStagingError as exc:
        answers["staging"] = str(exc)
    try:
        load_hierarchy(str(deck), None, NGSPICE)
        answers["hierarchy"] = "read"
    except NetlistError as exc:
        answers["hierarchy"] = str(exc)
    findings = lint_deck(deck.read_text(encoding="utf-8"), deck, "ngspice", "ngspice")
    answers["lint"] = (
        "".join(str(f["evidence"]) for f in findings if f["rule_id"] == "include-not-read")
        or "read"
    )
    missing = parse_netlist_graph(deck, reader=NGSPICE).missing_includes
    answers["comparison"] = "".join(item.reason for item in missing) or "read"
    return answers


def test_a_name_with_a_file_beside_the_card_and_the_deck_is_refused_by_every_reader(
    tmp_path: Path,
):
    deck = _two_files(tmp_path)
    beside_the_card, beside_the_deck = deck.parent / "parts" / "c.i", deck.parent / "c.i"

    answers = _read_by(deck)

    for reader, answer in answers.items():
        assert "'c.i' names two files" in answer, (reader, answer)
        for file in (beside_the_card, beside_the_deck):
            assert str(file) in answer or repr(str(file))[1:-1] in answer, (reader, answer)
    # Each way on it names, followed.
    said = re.search(r"names two files, (.+?) and (.+?)\. Which one", answers["staging"])
    assert said is not None
    assert "Name the file by its full path, or rename one of them" in answers["staging"]
    for named in said.groups():
        _write(deck.parent / "parts" / "s.inc", f'* s\n.include "{named}"\n')
        assert set(_read_by(deck).values()) == {"read"}
        assert Path(named).resolve() in {entry.path for entry in _stage(deck).manifest}
    _write(deck.parent / "parts" / "s.inc", "* s\n.include c.i\n")
    beside_the_deck.rename(deck.parent / "d.i")
    assert set(_read_by(deck).values()) == {"read"}


@pytest.mark.asyncio
async def test_the_tools_refuse_a_name_with_two_files_alike(work_dir: Path):
    deck = _two_files(work_dir)
    state = SessionState.create(
        ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir]),
        available={"ngspice": NGspiceSimulator},
    )

    # Naming the file in place is not a way on: which one it would be is open.
    run = await _run(state, deck, allow_live_includes=True)
    (failure,) = run["failures"]
    assert failure["code"] == "include_unstaged"
    (query,) = (
        await dispatched(
            state,
            "inspect",
            queries=[{"kind": "hierarchy", "path": str(deck), "simulator": "ngspice"}],
        )
    )["results"]
    verified = await dispatched(state, "verify_circuit", path=str(deck), checks=["preflight"])
    for reply in (failure, query, verified):
        assert "'c.i' names two files" in str(reply), reply


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "beside",
    [("library",), ("deck",), ("library", "deck"), ("one folder",)],
)
async def test_a_section_line_is_read_past_a_file_of_its_name(
    beside: tuple[str, ...], work_dir: Path
):
    """The library's own ``.lib ff`` opens the section, wherever a file ``ff``
    is: beside the library, beside the deck, both, or in the one folder they
    share. The file is staged too, by another card, so the copies lie as the
    files do."""
    project = work_dir / "proj"
    folder = project if beside == ("one folder",) else project / "parts"
    for place in beside:
        _write((project if place == "deck" else folder) / "ff", _value("l", UNRELATED))
    library = _write(folder / "c.lib", _section("l", BESIDE_THE_CARD))
    named = library.relative_to(project).as_posix()
    also = "".join(
        f'.include "{file}"\n' for file in sorted(project.rglob("ff")) if file.parent == folder
    )
    deck = _deck(project, f"{also}.lib {named} ff\n", ["l"])
    state = _session(work_dir, "hsa")

    receipt = await _run(state, deck, variations=[{"kind": "assign", "assign": {"VL": [1, 2]}}])

    assert await _currents(state, receipt, ["l"]) == {
        "l": [pytest.approx(1.0), pytest.approx(2.0)]
    }
    hierarchy = load_hierarchy(str(deck), None, SemanticProfile("ngspice", "hsa"))
    assert {row.reference for row in hierarchy.instances} == {"Vl", "Rl"}


@pytest.mark.parametrize("dialect", ["ngspice", "xyce", None])
def test_a_closed_section_line_stays_as_written_outside_ltspice(
    dialect: str | None, tmp_path: Path
):
    """In every simulator that has sections. LTspice has none, and reads the
    name as a file's; so does a line that no ``.endl`` closes, below."""
    project = tmp_path / "proj"
    text = "* l\n.lib tt\n.lib ff\n.endl tt\n"
    library = _write(project / "c.lib", text)
    for name in ("tt", "ff"):
        _write(project / name, "* f\n")
    deck = _deck(project, ".lib c.lib tt\n" if dialect else ".include c.lib\n", [])

    staged = {item.source.name: item.text for item in _stage(deck, dialect).includes}

    lines = staged[library.name].splitlines()
    assert lines[1] == ".lib tt" and lines[3] == ".endl tt"
    # ``.endl tt`` closes ``tt``, so ``ff`` in it is a file's name.
    assert is_absolute_reference(lines[2].removeprefix(".lib ").strip('"'))
    assert "tt" not in staged


@needs_ngspice
@pytest.mark.asyncio
async def test_two_files_of_the_same_bytes_are_one_reading(work_dir: Path):
    """The one beside the card is read and recorded; one byte more in either
    makes them two, and the name is refused with both."""
    deck = _two_files(work_dir)
    beside_the_card, beside_the_deck = deck.parent / "parts" / "c.i", deck.parent / "c.i"
    beside_the_deck.write_bytes(beside_the_card.read_bytes())

    assert set(_read_by(deck).values()) == {"read"}
    recorded = {entry.path for entry in _stage(deck).manifest}
    assert beside_the_card.resolve() in recorded and beside_the_deck.resolve() not in recorded
    state = _session(work_dir)
    receipt = await _run(state, deck)
    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}

    # The same length, so only the content tells them apart.
    text = beside_the_card.read_text(encoding="utf-8")
    beside_the_deck.write_text(text.replace("1k", "2k"), encoding="utf-8", newline="\n")
    for reader, answer in _read_by(deck).items():
        assert "'c.i' names two files" in answer, (reader, answer)
        assert "They are equal" not in answer, (reader, answer)
        assert "parts" in answer, reader


@pytest.mark.asyncio
@pytest.mark.parametrize("started_in", STARTS)
async def test_equal_files_that_name_a_file_relatively_are_refused_by_every_route(
    started_in: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Each reads the file beside itself, so the two are two readings: plain
    ngspice-42 and ngspice-47 differ on this deck. With a full path in them
    they are one."""
    project = work_dir / "proj"
    files = [folder / "x" / "c.i" for folder in (project / "parts", project)]
    for file, ohms in zip(files, (BESIDE_THE_CARD, UNRELATED), strict=True):
        _write(file, "* c\n.include d.i\n")
        _write(file.parent / "d.i", _value("i", ohms))
    _write(project / "parts" / "s.inc", "* s\n.include x/c.i\n")
    deck = _deck(project, ".include parts/s.inc\n", ["i"])
    start = {"deck": project, "parts": project / "parts", "elsewhere": work_dir / "elsewhere"}
    start[started_in].mkdir(exist_ok=True)
    monkeypatch.chdir(start[started_in])
    state = SessionState.create(
        ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir]),
        available={"ngspice": NGspiceSimulator},
    )

    receipt = await _run(state, deck)
    assert receipt["status"] == "completed_with_failures", receipt
    (failure,) = receipt["failures"]
    assert failure["code"] == "include_unstaged"
    (query,) = (
        await dispatched(
            state,
            "inspect",
            queries=[{"kind": "hierarchy", "path": str(deck), "simulator": "ngspice"}],
        )
    )["results"]
    verified = await dispatched(state, "verify_circuit", path=str(deck), checks=["preflight"])
    said = {"run": failure, "inspect": query, "verify_circuit": verified, **_read_by(deck)}
    for route, reply in said.items():
        assert "They are equal, but each names another file relatively" in str(reply), route
        for file in files:
            assert repr(str(file))[1:-1] in str(reply) or str(file) in str(reply), route

    for file in files:
        _write(file, f'* c\n.include "{files[0].parent / "d.i"}"\n')
    assert set(_read_by(deck).values()) == {"read"}


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("beside_the_target", [True, False])
async def test_a_name_in_a_linked_file_is_read_beside_the_link(
    beside_the_target: bool, work_dir: Path
):
    """ngspice joins the name to the folder of the file as the card names it.
    The run, its record and every reader answer so."""
    deck = _linked(work_dir, beside_the_target=beside_the_target)
    beside_the_link = deck.parent / "parts" / "c.i"

    state = _session(work_dir)
    receipt = await _run(state, deck)

    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}
    staged = _stage(deck)
    assert [entry.path for entry in staged.manifest if entry.path.name == "c.i"] == [
        beside_the_link.resolve()
    ]
    assert set(_read_by(deck).values()) == {"read"}
    hierarchy = load_hierarchy(str(deck), None, NGSPICE)
    assert [item.path for item in hierarchy.inputs if item.path.name == "c.i"] == [
        beside_the_link.resolve()
    ]


def test_every_reader_follows_a_link_to_the_file_beside_it(tmp_path: Path):
    """The files differ in what each reader reports: a model, a subcircuit and
    an option, all only in the file beside the link."""
    deck = _linked(tmp_path)
    _write(
        deck.parent / "parts" / "c.i",
        "* c\n.model near D\n.subckt here a\nR1 a 0 1\n.ends\n.options interp\n.param i=1\n",
    )

    assert deck_ngspice_interp(deck) == (True, None)
    graph = parse_netlist_graph(deck, reader=NGSPICE)
    assert "here" in graph.subckts and not graph.missing_includes
    _deck(deck.parent, ".include parts/s.inc\nD1 i 0 near\n", ["i"])
    findings = lint_deck(deck.read_text(encoding="utf-8"), deck, "ngspice", "ngspice")
    assert "model-missing" not in {finding["rule_id"] for finding in findings}


def test_one_file_behind_two_links_is_a_copy_for_each_folder(tmp_path: Path):
    """The names on its cards are different files in the two folders."""
    deck = _linked(tmp_path)
    other = _write(deck.parent / "other" / "c.i", _value("j", "2k"))
    symlink_or_skip(other.parent / "s.inc", tmp_path / "sh" / "s.inc")
    _deck(deck.parent, ".include parts/s.inc\n.include other/s.inc\n", [])

    staged = _stage(deck)

    copies = {item.source: item for item in staged.includes if item.source.name == "s.inc"}
    parts, others = (deck.parent.resolve() / name / "s.inc" for name in ("parts", "other"))
    assert set(copies) == {parts, others}
    for link, copy in copies.items():
        (named,) = staged_card_reference_targets(
            lex_for_edit(copy.text, deck=False).read, copy.staged_path, depth=1
        )
        assert named.read_bytes() == (link.parent / "c.i").read_bytes()


def test_a_link_out_of_the_allowed_folders_is_refused_by_every_reader(tmp_path: Path):
    """The folder of the link is where names are read from, not what is
    allowed: that is judged by the file it leads to."""
    deck = _linked(tmp_path)
    allowed = [deck.parent]

    with pytest.raises(DeckStagingError, match="outside allowed roots"):
        stage_deck(deck, tmp_path / "stage", allowed, origin=deck, dialect="ngspice")
    with pytest.raises(PathSecurityError, match="outside"):
        load_hierarchy(str(deck), allowed, NGSPICE)
    assert not list((tmp_path / "stage").rglob("s.inc"))


def test_a_link_outside_the_allowed_folders_to_a_file_in_them_is_its_own_copy(tmp_path: Path):
    """Beside the copy of the file itself, which the deck names too."""
    project = tmp_path / "proj"
    target = _write(project / "parts" / "s.inc", "* s\n.param z=1\n")
    link = tmp_path / "elsewhere" / "s.inc"
    link.parent.mkdir()
    symlink_or_skip(link, target)
    deck = _deck(project, f'.include "{link}"\n.include parts/s.inc\n', [])

    staged = stage_deck(deck, tmp_path / "stage", [project], origin=deck, dialect="ngspice")

    named = [Path(name) for name in _card_names(staged.text, depth=0)]
    assert len(set(named)) == 2
    assert [path.read_bytes() for path in named] == [target.read_bytes()] * 2


def test_a_link_in_ltspice_is_still_read_beside_its_target(tmp_path: Path):
    """No recording has a linked file, so its lookup is the one it had."""
    deck = _linked(tmp_path)
    recorded = {entry.path for entry in _stage(deck, "ltspice").manifest}
    assert (tmp_path / "sh" / "c.i").resolve() in recorded


def test_one_file_reached_by_both_folders_is_read(tmp_path: Path):
    """The file beside the deck is a link to the one beside the card."""
    deck = _two_files(tmp_path)
    (deck.parent / "c.i").unlink()
    symlink_or_skip(deck.parent / "c.i", deck.parent / "parts" / "c.i")

    assert set(_read_by(deck).values()) == {"read"}


def test_a_folder_spelled_through_another_is_the_folder_itself(tmp_path: Path):
    """``parts/../s.inc`` is in the deck's folder, so its names have one."""
    deck = _two_files(tmp_path)
    (deck.parent / "parts" / "s.inc").replace(deck.parent / "s.inc")
    _deck(deck.parent, ".include parts/../s.inc\n", ["i"])

    assert set(_read_by(deck).values()) == {"read"}


def test_a_name_in_neither_folder_names_the_folders_looked_in(tmp_path: Path):
    deck = _two_files(tmp_path, ".include missing.i")
    parts = deck.parent / "parts"

    with pytest.raises(DeckStagingError, match=r"no file 'missing\.i'") as apart:
        _stage(deck)
    assert f"{parts}, {deck.parent}" in str(apart.value)
    # The way on: the file put in either folder is read.
    _write(deck.parent / "missing.i", _value("i", "1k"))
    assert set(_read_by(deck).values()) == {"read"}

    # An included file in the deck's folder has the one folder to look in.
    _write(deck.parent / "own.inc", "* own\n.include absent.i\n")
    _deck(deck.parent, ".include own.inc\n", ["i"])
    with pytest.raises(DeckStagingError, match="the only folder the server looked in"):
        _stage(deck)


def test_the_card_advised_for_a_library_beside_the_deck_names_that_library(tmp_path: Path):
    """The advice gives a library's full path, for a name an included file
    gives relative to the deck."""
    deck = _two_files(tmp_path, ".include corners.lib")
    library = _write(deck.parent / "corners.lib", _section("i", "1k"))

    with pytest.raises(NetlistError, match="Read one section") as refused:
        load_hierarchy(str(deck), None, SemanticProfile("ngspice", "hsa"))
    (missing,) = parse_netlist_graph(
        deck, reader=SemanticProfile("ngspice", "hsa")
    ).missing_includes
    for text in (str(refused.value), missing.reason):
        assert f'.lib "{library}" ff' in text


def _preflight(work_dir: Path, deck: Path, stage: Path, mode: str) -> list[dict[str, Any]]:
    """What the checks before a run on ngspice in ``mode`` find."""
    found = preflight_deck(
        _session(work_dir, mode, allowed=deck.parent),
        deck,
        origin=deck,
        staging_root=stage,
        simulator=NGspiceSimulator,
        reader=Producer("ngspice", None, None),
        ngbehavior=mode,
        allow_live_includes=True,
    )
    assert found.staged is not None, found.refusal
    return list(found.findings)


@pytest.mark.parametrize(
    ("beside", "warned"), [(("deck",), True), (("card",), False), (("deck", "card"), True)]
)
def test_a_name_in_a_file_read_in_place_is_not_taken_from_beside_the_deck(
    beside: tuple[str, ...], warned: bool, work_dir: Path, tmp_path: Path
):
    """No copy is made of such a file, so its cards stay as written, and the
    deck ngspice opens is a copy away from the user's folder: a file beside the
    user's deck is not one it finds."""
    project = work_dir / "proj"
    live = _write(tmp_path / "outside" / "live.inc", "* live\n.include c.i\n")
    for place, folder in (("deck", project), ("card", live.parent)):
        if place in beside:
            _write(folder / "c.i", _value("i", "1k") + f"* {place}\n")
    deck = _deck(project, f'.include "{live}"\n', ["i"])

    found = _preflight(work_dir, deck, tmp_path / "stage", "kiltpsa")

    rules = [finding["rule_id"] for finding in found]
    assert ("include-not-read" in rules) is warned, found


def test_the_advised_card_asks_for_no_space_only_in_the_path_ngspice_gets(
    work_dir: Path, tmp_path: Path
):
    """ngspice opens the server's copy, so a space above the user's own
    project does not matter, and one in the staging folder does."""
    project = work_dir / "my work"
    _write(project / "c.lib", _section("l", "1k"))
    _write(project / "parts" / "s.inc", "* s\n.lib ../c.lib\n")
    deck = _deck(project, ".include parts/s.inc\n", ["l"])
    library = project / "c.lib"

    for folder, asks in (("stage", False), ("my stage", True)):
        stage = tmp_path / folder
        staged = stage_deck(deck, stage, [project], origin=deck, dialect="ngspice")
        found = lint_deck(
            staged.text,
            staged.staged_deck,
            "ngspice",
            NGspiceSimulator,
            ngbehavior="hsa",
            includes=[(item.staged_path, item.text, item.codec) for item in staged.includes],
            authored=staged.authored_files,
        )
        (reason,) = (
            finding["evidence"]["reason"]
            for finding in found
            if finding["rule_id"] == "lib-without-section-ngspice"
        )
        assert f'.lib "{library}" ff' in reason
        assert ("has a space in its name" in reason) is asks, folder


def test_a_staged_file_is_not_compared_with_every_other_to_find_its_source(
    work_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The comparison reads the disk, so one for each pair of files makes the
    checks of a deck with hundreds of includes take minutes."""
    project = work_dir / "proj"
    names = [f"m{number}.i" for number in range(10)]
    for name in names:
        _write(project / name, f"* {name}\n")
    deck = _deck(project, "".join(f".include {name}\n" for name in names), [])
    compared: list[Path] = []
    same = lint_rules.same_location
    monkeypatch.setattr(lint_rules, "same_location", lambda a, b: compared.append(a) or same(a, b))

    _preflight(work_dir, deck, tmp_path / "stage", "kiltpsa")

    assert len(compared) <= len(names)


def test_a_section_line_is_not_a_file_beside_the_deck(tmp_path: Path):
    """``.lib ff`` opens a section of the library, whatever is beside the deck."""
    project = tmp_path / "proj"
    _write(project / "ff", _value("l", UNRELATED))
    library = _write(project / "parts" / "c.lib", _section("l", BESIDE_THE_CARD))
    deck = _deck(project, ".lib parts/c.lib ff\n", ["l"])

    staged = _stage(deck, ngbehavior="hsa")

    assert {entry.path for entry in staged.manifest} == {deck.resolve(), library.resolve()}


def test_an_option_in_a_file_beside_the_deck_is_read_and_one_of_two_files_is_not(tmp_path: Path):
    """Whether a run's points were interpolated is read from the deck's files,
    found by the same rule."""
    deck = _two_files(tmp_path, ".include opts.i")
    _write(deck.parent / "opts.i", "* o\n.options interp\n")
    assert deck_ngspice_interp(deck) == (True, None)

    _write(deck.parent / "parts" / "opts.i", "* o\n.param z=1\n")
    interp, why = deck_ngspice_interp(deck)
    assert interp is None and why is not None and "'opts.i' names two files" in why


# --------------------------------------------------------------------------
# What a staged card says
# --------------------------------------------------------------------------


def _written_every_way(root: Path) -> Path:
    """A deck whose includes reach each other by every spelling: absolute,
    bare, quoted, with a folder, up a folder, in a library's section, back to
    the deck, and one file by two routes."""
    project = root / "proj"
    shared = _write(project / "other" / "shared.i", _value("s", "1k"))
    _write(project / "parts" / "sub" / "deep.i", "* deep\n.include ../bare.i\n")
    _write(project / "parts" / "bare.i", _value("b", "1k"))
    _write(project / "parts" / "c.lib", f'* c\n.lib ff\n.include "{shared}"\n.endl ff\n')
    _write(
        project / "parts" / "s.inc",
        '* s\n.include "bare.i"\n.inc sub/deep.i\n.lib c.lib ff\n.include ../deck.cir\n'
        ".include ../other/shared.i\n",
    )
    return _deck(project, ".include parts/s.inc\n.include other/shared.i\n", ["s", "b"])


@pytest.mark.parametrize("dialect", ["ngspice", "qspice", "xyce", None])
def test_every_staged_card_outside_ltspice_names_a_staged_file_by_its_full_path(
    dialect: str | None, tmp_path: Path
):
    """A cycle back to the deck, and a file reached by two routes, included:
    each file has one copy, and every card that names it says the same."""
    staged = _stage(_written_every_way(tmp_path), dialect, ngbehavior="hsa")

    copies = {entry.staged_path for entry in staged.manifest}
    assert len(copies) == len({entry.path for entry in staged.manifest}) == 6
    texts = [(staged.text, 0), *((item.text, 1) for item in staged.includes)]
    named = [name for text, depth in texts for name in _card_names(text, depth=depth)]
    assert len(named) == 9
    assert all(is_absolute_reference(name) for name in named), named
    assert set(map(Path, named)) == copies
    assert named.count(next(name for name in named if name.endswith("shared.i"))) == 3


def test_an_ltspice_card_in_an_included_file_stays_relative_unlike_every_other_simulators(
    tmp_path: Path,
):
    """LTspice reads a relative name on a card in an included file from the
    card's own folder first (recorded: ``nested/nested_lib_inc``,
    ``nfolder/nested_folder_inc``, ``nested_sub/nested_sub_lib_inc``), and no
    recording has an absolute one there, so its cards keep the relative form
    that ngspice may read from the folder it was started in."""
    project = tmp_path / "proj"
    outside = _write(tmp_path / "outside" / "o.i", "* o\n")
    for name in ("bare.i", "two words.lib", "sub/deep.i"):
        _write(project / "parts" / name, "* f\n")
    _write(
        project / "parts" / "s.inc",
        f'* s\n.include "bare.i"\n.lib two words.lib\n.include sub/deep.i\n'
        f'.include "{project / "parts" / "bare.i"}"\n.include "{outside}"\n',
    )
    deck = _deck(project, ".include parts/s.inc\n", [])

    ltspice = {item.source.name: item.text for item in _stage(deck, "ltspice").includes}
    assert ltspice["s.inc"].splitlines()[1:] == [
        '.include "bare.i"',
        '.lib "two words.lib"',
        ".include sub/deep.i",
        ".include bare.i",
        ".include ../../root-1/o.i",
    ]

    _write(project / "parts" / "two", "* f\n")
    other = {item.source.name: item.text for item in _stage(deck, "ngspice").includes}
    assert all(is_absolute_reference(name) for name in _card_names(other["s.inc"], depth=1))


def test_an_ltspice_name_with_a_semicolon_is_staged_without_quotes(tmp_path: Path):
    """What LTspice reads for one in quotes is recorded for no full path, so
    its staged deck keeps the text it had."""
    deck = _deck(tmp_path / "proj", '.include "a;b.i"\n', [])
    _write(deck.parent / "a;b.i", "* f\n")

    staged = _stage(deck, "ltspice")

    (copy,) = staged.includes
    assert staged.text.splitlines()[1] == f".include {copy.staged_path}"


@pytest.mark.parametrize("dialect", ["ltspice", "ngspice"])
def test_a_file_read_in_place_is_named_as_the_simulator_opens_it(
    dialect: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A card below the deck that names a file outside the sandbox: a Windows
    simulator driven from WSL needs the Windows spelling of it."""
    monkeypatch.setattr(wsl, "to_windows_path", lambda path: f"Z:{path}".replace("/", "\\"))
    project = tmp_path / "proj"
    live = _write(tmp_path / "outside" / "live.i", "* live\n")
    _write(project / "parts" / "s.inc", f'* s\n.include "{live}"\n')
    deck = _deck(project, ".include parts/s.inc\n", [])

    for windows_paths, spelled in ((False, str(live)), (True, wsl.to_windows_path(live))):
        staged = stage_deck(
            deck,
            tmp_path / f"stage-{windows_paths}",
            [project],
            origin=deck,
            dialect=dialect,
            allow_live_includes=True,
            windows_paths=windows_paths,
        )
        (included,) = staged.includes
        assert _card_names(included.text, depth=1) == [spelled]
        assert [entry.path for entry in staged.manifest if entry.live] == [live]


def test_the_windows_spelling_of_a_linux_file_is_read_back_as_the_file(
    monkeypatch: pytest.MonkeyPatch,
):
    """``wslpath -w`` spells a file of the Linux side as a share, and the
    readers of a staged copy (the lint, a run's requirements) open the file."""
    monkeypatch.setattr(wsl, "is_wsl", lambda: True)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    for share in ("wsl.localhost", "wsl$"):
        named = staged_reference_target(Path("/s/c.inc"), rf"\\{share}\Ubuntu\home\u\live.i")
        assert named == Path("/home/u/live.i")
        # Another distribution's file is not this one's of the same name.
        other = staged_reference_target(Path("/s/c.inc"), rf"\\{share}\Debian\home\u\live.i")
        assert other != Path("/home/u/live.i")


def test_the_codec_of_a_copy_is_utf_8_only_where_a_path_on_it_needs_it(tmp_path: Path):
    """The same cp1252 file staged under an ASCII folder keeps every byte the
    server did not write; under one that is not, it is recorded as UTF-8."""
    project = tmp_path / "proj"
    _write(project / "parts" / "c.i", _value("i", "1k"))
    source = _write(project / "parts" / "s.inc", "* 25 °C\n.include c.i\n", "cp1252")
    deck = _deck(project, ".include parts/s.inc\n", ["i"])

    for folder, dialect, codec in (
        ("ascii", "ngspice", "cp1252"),
        ("wé", "ngspice", "utf-8"),
        ("wé", "ltspice", "cp1252"),
    ):
        staged = stage_deck(deck, tmp_path / folder / dialect, None, origin=deck, dialect=dialect)
        held = next(item for item in staged.includes if item.source == source.resolve())
        assert held.codec == codec, (folder, dialect)
        title, _card = held.staged_path.read_bytes().splitlines()
        assert title == "* 25 °C".encode(codec)
        targets = staged_card_reference_targets(
            lex_for_edit(held.text, deck=False).read, held.staged_path, depth=1
        )
        assert [target.name for target in targets] == ["c.i"]


# --------------------------------------------------------------------------
# One place decides
# --------------------------------------------------------------------------


def test_one_function_writes_the_path_a_staged_card_names():
    """The path is chosen by ``_write_card_path``; a case's copy only renames
    the last part of what it wrote. A relative path is made in one place."""
    writers: set[str] = set()
    relative = 0
    for name, nodes in scopes(modules()["lib/deck_staging.py"]):
        for node in nodes:
            called = node.func if isinstance(node, ast.Call) else None
            if isinstance(called, ast.Name) and called.id == "_replace_reference":
                writers.add(name)
            if isinstance(node, ast.Attribute) and node.attr == "relpath":
                relative += 1
    assert writers == {"_write_card_path", "rewrite_staged_reference_cards"}
    assert relative == 1


def test_the_ngspice_rule_is_not_the_other_simulators(tmp_path: Path):
    """How QSPICE and Xyce look a relative name up is not known, so for them
    it is still read from the card's folder alone."""
    deck = _two_files(tmp_path)
    card_file = deck.parent / "parts" / "s.inc"
    undecided = locate_reference(card_file, "c.i", LibraryReader(None), head=".include", deck=deck)
    assert undecided.path == deck.parent / "parts" / "c.i"


# --------------------------------------------------------------------------
# The spellings of an include card that ngspice reads
# --------------------------------------------------------------------------

#: Heads beyond ``.include``, ``.inc`` and ``.lib``: ngspice goes by how the
#: name starts, so ``.incfoo`` reads a file as ``.incl`` does.
SPELLINGS = (".incl", ".INCPSLT", ".incfoo")


def _spelled(work_dir: Path, head: str, *, nested: bool, name: str = "f.i") -> Path:
    """A deck whose card ``head`` names ``f.i`` beside it, 1k; every folder the
    server may be started in holds another ``f.i``."""
    project = work_dir / "proj"
    holder = project / "parts" if nested else project
    _write(holder / name, _value("i", BESIDE_THE_CARD))
    if nested:
        _write(holder / "s.inc", f"* s\n{head} {name}\n")
    _write(work_dir / "elsewhere" / name, _value("i", UNRELATED))
    return _deck(project, ".include parts/s.inc\n" if nested else f"{head} {name}\n", ["i"])


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["kiltpsa", "hsa"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("head", SPELLINGS)
async def test_every_spelling_ngspice_reads_is_an_include_card(
    head: str, nested: bool, mode: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The run reads the file the user named and the record names it, though
    the folder the server was started in holds another of that name."""
    deck = _spelled(work_dir, head, nested=nested)
    file = deck.parent / ("parts" if nested else "") / "f.i"
    monkeypatch.chdir(work_dir / "elsewhere")
    state = _session(work_dir, mode)

    receipt = await _run(state, deck)

    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}
    staged = _stage(deck, ngbehavior=mode)
    assert file.resolve() in {entry.path for entry in staged.manifest}
    # The hierarchy refuses .incpslt in hsa, and is asked in the default mode.
    assert set(_read_by(deck).values()) == {"read"}
    file.unlink()
    with pytest.raises(DeckStagingError, match=re.escape(f"{head.casefold()} f.i on line 2")):
        _stage(deck)


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("head", [".library", ".libfile"])
async def test_every_spelling_of_a_library_card_selects_its_section(head: str, work_dir: Path):
    """ngspice reads any head that starts ``.lib`` as ``.lib``: the section
    named, and only that one."""
    project = work_dir / "proj"
    library = _section("i", BESIDE_THE_CARD) + _section("i", UNRELATED).replace("ff", "tt")
    _write(project / "c.lib", library)
    deck = _deck(project, f"{head} c.lib ff\n", ["i"])
    state = _session(work_dir, "hsa")

    receipt = await _run(state, deck)

    assert await _currents(state, receipt, ["i"]) == {"i": [pytest.approx(1.0)]}
    recorded = {e.section for e in _stage(deck).manifest if e.path.name == "c.lib"}
    assert "ff" in recorded
    profile = SemanticProfile("ngspice", "hsa")
    rows = [instance.row() for instance in load_hierarchy(str(deck), None, profile).instances]
    assert [row["value"]["value"] for row in rows if row["reference"] == "Ri"] == [1000]


@needs_ngspice
@pytest.mark.asyncio
async def test_a_copy_of_a_deck_with_these_spellings_is_varied(work_dir: Path):
    """The readers of a staged copy, which are not told the simulator, find the
    file each card names."""
    project = work_dir / "proj"
    _write(project / "a.i", _value("i", BESIDE_THE_CARD))
    _write(project / "b.i", _value("k", BESIDE_THE_CARD))
    deck = _deck(project, ".incl a.i\n.incpslt b.i\n", ["i", "k"])
    state = _session(work_dir)

    receipt = await _run(
        state,
        deck,
        variations=[
            {"kind": "assign", "assign": {"i": ["500", "250"]}},
        ],
    )

    assert await _currents(state, receipt, ["i", "k"]) == {
        "i": [pytest.approx(2.0), pytest.approx(4.0)],
        "k": [pytest.approx(1.0), pytest.approx(1.0)],
    }
    staged = _stage(deck)
    named = staged_reference_targets(staged.text, staged.staged_deck, depth=0, family="ngspice")
    assert [path.name for path in named] == ["a.i", "b.i"]


@pytest.mark.parametrize("dialect", ["ltspice", "qspice", "xyce", None])
def test_these_spellings_stay_as_written_for_every_other_simulator(
    dialect: str | None, tmp_path: Path
):
    """No recording shows another simulator reading them, so the card names no
    file: nothing is copied, recorded or refused, present or missing."""
    deck = _spelled(tmp_path, ".incl", nested=False)
    _write(deck, deck.read_text(encoding="utf-8").replace("f.i", "f.i\n.incpslt gone.i"))

    staged = _stage(deck, dialect)

    assert [entry.path for entry in staged.manifest] == [deck.resolve()]
    assert staged.text == deck.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("mode", "says"), [("hsa", True), ("lt", True), ("ps", True), ("kiltpsa", False)]
)
def test_a_file_named_by_incpslt_is_said_to_be_unchecked_where_its_mode_differs(
    mode: str, says: bool, tmp_path: Path
):
    """ngspice-47 reads the file with ``ps`` and ``lt`` set. The hierarchy,
    which gives values, refuses it instead."""
    deck = _spelled(tmp_path, ".incpslt", nested=True)

    staged = _stage(deck, ngbehavior=mode)

    found = [o for o in staged.observations if o["code"] == "include_mode_not_checked"]
    assert [o["evidence"]["reference"] for o in found] == ["f.i"] * says
    if says:
        assert "the content of f.i was not checked" in found[0]["detail"].casefold()
    if mode == "hsa":
        with pytest.raises(NetlistError, match=r"unsupported \.incpslt at .*s\.inc:2"):
            load_hierarchy(str(deck), None, SemanticProfile("ngspice", mode))


@needs_ngspice
def test_incpslt_reads_its_file_in_another_mode_from_ngspice_47_on(tmp_path: Path):
    """A resistor's ``m`` in hsa: 1 mA doubled by its own m of 2 and the call's
    3 is 6 mA, and 3 mA in the ``lt`` and ``ps`` modes, where the call's
    replaces it. The version decides which."""
    body = "* s\n.subckt s a b\nR1 a b 1k m=2\n.ends\n"
    _write(tmp_path / "s.inc", body)
    deck = _write(
        tmp_path / "d.cir",
        "* d\n.incpslt s.inc\nVi i 0 1\nX1 i 0 s m=3\n"
        ".control\nop\nlet drawn=abs(i(vi))*1000\nprint drawn\nversion -s\n.endc\n.end\n",
    )
    said = subprocess.run(
        [str(shutil.which("ngspice")), "-n", "-b", "-D", "ngbehavior=hsa", str(deck)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=LIVENESS_S,
        check=False,
    )
    drawn = re.search(r"drawn = (\S+)", said.stdout)
    version = re.search(r"ngspice-(\d+)", said.stdout + said.stderr)
    assert drawn is not None and version is not None, said
    if 42 < int(version[1]) < 47:
        pytest.skip(f"which way ngspice-{version[1]} reads .incpslt is not measured")
    assert float(drawn[1]) == pytest.approx(3.0 if int(version[1]) >= 47 else 6.0)


@pytest.mark.asyncio
async def test_a_library_card_in_an_incpslt_file_does_not_stop_the_run_in_hsa(work_dir: Path):
    """hsa refuses a ``.lib`` with no section, and ngspice-47 reads this one in
    its ``lt`` mode, which does not. The same card outside the file is still
    refused, whichever of the two is met first."""
    project = work_dir / "proj"
    _write(project / "c.lib", _value("i", BESIDE_THE_CARD))
    _write(project / "m.inc", "* m\n.lib c.lib\n")

    def blocked(cards: str) -> list[str]:
        deck = _deck(project, cards, ["i"])
        found = _preflight(work_dir, deck, work_dir / "stage", "hsa")
        return [f["rule_id"] for f in found if f["severity"] == "error"]

    assert blocked(".incpslt m.inc\n") == []
    assert blocked(".include m.inc\n") == ["lib-without-section-ngspice"]
    assert blocked(".incpslt m.inc\n.include m.inc\n") == ["lib-without-section-ngspice"]
    # A card refused in either mode is one finding, however often it is met.
    _write(project / "sec.lib", _section("i", BESIDE_THE_CARD))
    _write(project / "k.inc", "* k\n.include sec.lib\n")
    assert blocked(".incpslt k.inc\n.include k.inc\n") == ["lib-without-section-ngspice"]


@pytest.mark.parametrize("head", [".include", ".incl", ".incpslt", ".INCPSLT2"])
def test_a_micro_sign_in_the_name_of_a_file_is_not_folded(head: str, tmp_path: Path):
    project = tmp_path / "proj"
    _write(project / "10\N{MICRO SIGN}.inc", _value("i", BESIDE_THE_CARD))
    deck = _deck(project, f"{head} 10\N{MICRO SIGN}.inc\n", ["i"])

    staged = _stage(deck)

    (named,) = staged_reference_targets(staged.text, staged.staged_deck, depth=0, family="ngspice")
    assert named.is_file()
    # The head that changes the mode the file is read in stays.
    assert (".INCPSLT2" in staged.text) is (head == ".INCPSLT2")


@pytest.mark.parametrize("dialect", ["ltspice", "qspice", "xyce"])
@pytest.mark.parametrize("head", [".incpslt", ".libsave", ".incl"])
def test_only_ngspice_has_a_path_on_a_card_no_other_simulator_reads_a_file_for(
    head: str, dialect: str, tmp_path: Path
):
    """A staged copy keeps ``.incpslt`` as written for every simulator, so its
    text does not say who reads it: a reader of ngspice's copies says so, and
    one that does not finds the cards every simulator reads."""
    project = tmp_path / "proj"
    named = _write(project / "f", _value("i", BESIDE_THE_CARD))
    deck = _deck(project, f"{head} 10\N{MICRO SIGN}.i\n{head} {named}\n", [])

    staged = stage_deck(deck, tmp_path / "stage", [project], origin=deck, dialect=dialect)

    # What follows such a head is no path to these, so its micro sign is folded.
    assert f"{head} 10u.i\n{head} {named}\n" in staged.text
    assert [entry.path for entry in staged.manifest] == [deck]
    for family in (dialect, None):
        assert (
            staged_reference_targets(staged.text, staged.staged_deck, depth=0, family=family) == []
        )
    of_ngspice = staged_reference_targets(
        staged.text, staged.staged_deck, depth=0, family="ngspice"
    )
    assert named in of_ngspice


def _read_in_two_modes(work_dir: Path) -> tuple[Path, Path]:
    """Two decks that differ only in the card that names one file, which
    ngspice-47 reads in two modes in hsa: the resistor's own ``m`` is
    multiplied by the call's in one (6 mA) and replaced by it in the other."""
    _write(work_dir / "s.inc", "* s\n.subckt s a b\nR1 a b 1k m=2\n.ends\n")
    plain, other = (
        _write(
            work_dir / f"{name}.cir",
            f"* {name}\n{head} s.inc\nVi i 0 1\nX1 i 0 s m=3\n.op\n.end\n",
        )
        for name, head in (("a", ".include"), ("b", ".incpslt"))
    )
    return plain, other


@needs_ngspice
@pytest.mark.asyncio
@pytest.mark.parametrize("checks", [None, ["compare"]])
@pytest.mark.parametrize("swapped", [False, True])
async def test_two_decks_ngspice_may_read_in_two_modes_are_not_called_equivalent(
    swapped: bool, checks: list[str] | None, work_dir: Path
):
    plain, other = _read_in_two_modes(work_dir)
    tested, reference = (plain, other) if swapped else (other, plain)
    state = _session(work_dir, "hsa")
    asked: dict[str, Any] = {
        "path": str(tested),
        "compare": {"reference": str(reference)},
        **({"checks": checks} if checks else {}),
    }

    def check(reply: dict[str, Any]) -> None:
        comparison = reply["comparison"]
        assert comparison["equivalent"] is None
        (said,) = comparison["not_compared"]
        side = "reference" if swapped else "netlist under test"
        assert said.startswith(f"In the {side}, the content of s.inc was not checked")
        assert "ngspice-42 in the run's mode 'hsa'" in said
        assert f"So {work_dir / 's.inc'} was not compared as ngspice reads it." in said

    reply = await dispatched(state, "verify_circuit", **asked)
    check(reply)
    assert reply["outcome"] == "partial"
    assert any("so 'equivalent' is null" in warning for warning in reply["warnings"])
    check(await asyncio.to_thread(lambda: SyncApi(state).verify_circuit(**asked)))

    # In a mode with both flags the file is read in one way, so it is compared.
    comparison = (await dispatched(_session(work_dir), "verify_circuit", **asked))["comparison"]
    assert comparison["equivalent"] is True
    assert "not_compared" not in comparison


@needs_ngspice
@pytest.mark.asyncio
async def test_a_file_named_twice_is_not_compared_when_either_card_changes_its_mode(
    work_dir: Path,
):
    plain, _other = _read_in_two_modes(work_dir)
    both = _write(
        work_dir / "c.cir", plain.read_text("utf-8").replace("s.inc\n", "s.inc\n.incpslt s.inc\n")
    )

    reply = await dispatched(
        _session(work_dir, "hsa"),
        "verify_circuit",
        path=str(both),
        checks=["compare"],
        compare={"reference": str(plain)},
    )

    assert reply["comparison"]["equivalent"] is None
    assert len(reply["comparison"]["not_compared"]) == 1


def test_a_section_opened_by_another_spelling_is_one_in_the_copy(tmp_path: Path):
    project = tmp_path / "proj"
    text = _section("i", BESIDE_THE_CARD).replace(".lib ff", ".library ff")
    library = _write(project / "c.lib", text)
    deck = _deck(project, ".library c.lib ff\n", ["i"])

    staged = _stage(deck, ngbehavior="hsa")

    (path,) = staged_reference_targets(staged.text, staged.staged_deck, depth=0)
    cards = lex_for_edit(path.read_text(encoding="utf-8"), deck=False).read
    assert "ff" in card_sections(cards, path, 1)
    assert library.read_text(encoding="utf-8") == text


def test_the_comparison_says_an_incl_file_was_not_compared(tmp_path: Path):
    plain = tmp_path / "a.cir"
    _write(plain, "* a\nR1 a 0 1k\n.end\n")
    with_file = _write(tmp_path / "b.cir", "* b\n.incl f.i\nR1 a 0 1k\n.end\n")

    assert read_deck(with_file, "ngspice").includes is True
    assert read_deck(with_file, "ltspice").includes is False
    assert read_deck(plain, "ngspice").includes is False
