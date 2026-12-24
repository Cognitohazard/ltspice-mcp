"""A finding says what the file the user wrote says.

A run and ``verify_circuit`` lint a staged copy of a deck, in which each path
names another staged copy (``deck_staging.stage_deck``). What they report of
that copy goes through ``run_preflight.Preflight.as_written``: no field of a
finding holds a path of the server's own folder, a path is spelled as the card
of the user's file spells it, and the card a finding's advice gives can be
written in that file as it stands.

The expected cards and paths are written out from the decks below. The answer
of ngspice on a deck changed as the advice says is worked out by hand: the
section ``ff`` sets ``rv`` to 3k and the section ``tt`` to 1k, across 3 V.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import wsl
from ltspice_mcp.lib.deck_staging import unquote
from ltspice_mcp.lib.lint_rules import RULES_BY_ID
from ltspice_mcp.lib.run_preflight import Preflight, preflight_deck
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.state import SessionState
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    FakeSim,
    SyncApi,
    dispatched,
    fake_simulator,
    terminal_experiment,
)

needs_ngspice = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")

#: Every path the server writes in a session's working folder is under this.
STORE = ".ltspice-mcp"

SECTIONS = ".lib tt\n.param rv=1k\n.endl tt\n.lib ff\n.param rv=3k\n.endl ff\n"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _deck(folder: Path, card: str) -> Path:
    """A deck whose resistor takes its value from the library ``card`` names."""
    _write(folder / "corners.lib", SECTIONS)
    _write(folder / "my models" / "corner set.lib", SECTIONS)
    return _write(folder / "d.cir", f"* corners\n{card}\nV1 a 0 3\nR1 a 0 {{rv}}\n.op\n.end\n")


def _session(
    config: ServerConfig, monkeypatch: pytest.MonkeyPatch, simulator: str, mode: str = "kiltpsa"
) -> SessionState:
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", mode)
    program = {"ngspice": NGspiceSimulator, "ltspice": type("LTspice", (FakeSim,), {})}[simulator]
    return SessionState.create(
        dataclasses.replace(config, simulator=simulator), available={simulator: program}
    )


def _request(deck: Path, **extra: Any) -> dict[str, Any]:
    return {
        "request_id": "places",
        "circuits": [{"path": str(deck)}],
        "execution": {"wait_s": LIVENESS_S},
        **extra,
    }


def _of_run(receipt: dict[str, Any], rule: str) -> dict[str, Any]:
    """The run's one finding of ``rule``, its place in full."""
    (found,) = (
        {
            **finding,
            "at": {**({"file": entry["file"]} if "file" in entry else {}), **finding["at"]},
        }
        for entry in receipt["lint"]
        for finding in entry["findings"]
        if finding["rule_id"] == rule
    )
    return found


def _said(finding: dict[str, Any]) -> tuple[Any, ...]:
    return finding["at"], finding["subject"], finding["evidence"]


async def _findings(state: SessionState, deck: Path, rule: str) -> list[dict[str, Any]]:
    """The finding of ``rule`` on ``deck`` as ``verify_circuit``, a run and the
    Python API's ``verify_circuit`` and run give it."""

    def through_the_api() -> tuple[Any, Any]:
        api = SyncApi(state)
        return (
            api.verify_circuit(path=str(deck)),
            api.run_experiments(**_request(deck, request_id="places-api")),
        )

    verified = await dispatched(state, "verify_circuit", path=str(deck))
    receipt = await terminal_experiment(state, _request(deck))
    api_verified, api_receipt = await asyncio.to_thread(through_the_api)
    spelled = rule.replace("-", "_")
    return [
        *(
            finding
            for reply in (verified, api_verified)
            for finding in reply["findings"]
            if finding["rule_id"] == spelled
        ),
        _of_run(receipt, rule),
        _of_run(api_receipt, rule),
    ]


@pytest.mark.parametrize(
    ("simulator", "mode", "card", "rule", "subject", "advised"),
    [
        (
            "ngspice",
            "kiltpsa",
            ".lib corners.lib",
            "lib-sections-dropped-ngspice",
            "corners.lib",
            "Name the section: .lib corners.lib ff (sections: ff, tt)",
        ),
        (
            "ngspice",
            "kiltpsa",
            '.include "my models/corner set.lib"',
            "lib-sections-dropped-ngspice",
            "my models/corner set.lib",
            'Read one section with .lib "my models/corner set.lib" ff (sections: ff, tt)',
        ),
        (
            "ngspice",
            "hsa",
            '.lib "my models/corner set.lib"',
            "lib-without-section-ngspice",
            "my models/corner set.lib",
            'Name the section to read: .lib "my models/corner set.lib" ff (sections: ff, tt), '
            "once no folder or file on the full path",
        ),
        (
            "ltspice",
            "",
            ".lib corners.lib",
            "lib-section-ltspice",
            "corners.lib",
            None,
        ),
    ],
    ids=["dropped-lib", "dropped-include", "no-section", "ltspice"],
)
async def test_a_library_finding_names_the_path_the_deck_spells(
    simulator: str,
    mode: str,
    card: str,
    rule: str,
    subject: str,
    advised: str | None,
    config: ServerConfig,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_simulator(monkeypatch)
    state = _session(config, monkeypatch, simulator, mode)
    deck = _deck(work_dir, card)

    findings = await _findings(state, deck, rule)

    assert len(findings) == 4, findings
    for finding in findings:
        assert finding["at"] == {"file": str(deck), "line": 2}
        assert finding["subject"] == subject
        assert finding["evidence"]["directive"] == card
        assert advised is None or advised in finding["evidence"]["reason"]
        # The deck names its library by a relative path, and so does every
        # text of the finding.
        assert str(work_dir) not in " ".join(map(str, finding["evidence"].values())), finding
        assert _said(finding) == _said(findings[0])


async def _advice(state: SessionState, deck: Path) -> tuple[str, str]:
    """The card the finding of a library gives, and the whole text it is in."""
    data = await dispatched(state, "verify_circuit", path=str(deck), checks=["preflight"])
    (reason,) = (
        finding["evidence"]["reason"]
        for finding in data["findings"]
        if finding["rule_id"].startswith("lib_")
    )
    advised = re.search(r"(?::|with) (\.lib [^()]+ ff) \(sections: ff, tt\)", reason)
    assert advised is not None, reason
    return advised[1], reason


async def _current(state: SessionState, deck: Path) -> float:
    """The current through the 3 V source, from a run of ``deck``."""
    receipt = await terminal_experiment(state, _request(deck))
    assert receipt["status"] == "completed", receipt
    assert "lint" not in receipt
    read = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": receipt["job_id"]}],
        recipes=[{"key": "i", "metric": "value", "expr": "I(V1)"}],
    )
    (value,) = read["results"]["i"]["values"]
    return abs(value["value"]["value"])


@needs_ngspice
@pytest.mark.parametrize(
    ("mode", "card"),
    [
        ("kiltpsa", ".lib corners.lib"),
        ("hsa", ".include corners.lib"),
        ("hsa", '.lib "my models/corner set.lib"'),
    ],
)
async def test_the_card_the_advice_gives_runs(
    mode: str, card: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The advised card, copied from the finding into the deck, in the mode
    the advice names, reads the section: 3 V across its 3 kOhm. Where the
    advice says that no name may hold a space, they are renamed first."""
    deck = _deck(work_dir, card)
    advised, reason = await _advice(_session(config, monkeypatch, "ngspice", mode), deck)
    assert ('ngbehavior = "hsa"' in reason) == (mode == "kiltpsa"), reason
    spaced = "my models" in card
    assert ("has a space in its name" in reason) == spaced, reason
    if spaced:
        (work_dir / "my_models").mkdir()
        (work_dir / "my models" / "corner set.lib").rename(
            work_dir / "my_models" / "corner_set.lib"
        )
        advised = advised.replace("my models/corner set", "my_models/corner_set")

    deck.write_text(deck.read_text(encoding="utf-8").replace(card, advised), encoding="utf-8")

    fixed = _session(config, monkeypatch, "ngspice", "hsa")
    assert await _current(fixed, deck) == pytest.approx(1e-3)


@needs_ngspice
async def test_the_mode_the_advice_names_is_read_once_the_server_restarts(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The setting is written where the advice says. The running server still
    blocks the advised card; one started again on that file runs it."""
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "kiltpsa")
    settings = config.config_path
    assert settings is not None

    def started() -> SessionState:
        loaded = ServerConfig.load(
            settings,
            overrides={
                "working_dir": work_dir,
                "allowed_paths": [work_dir],
                "simulator": "ngspice",
                "write_config": False,
            },
        )
        return SessionState.create(loaded, detect_simulators(loaded))

    server = started()
    deck = _deck(work_dir, ".lib corners.lib")
    advised, reason = await _advice(server, deck)
    said = re.search(
        r"set (\[simulator\]) (ngbehavior = \"hsa\") in ltspice-mcp\.toml and restart the server",
        reason,
    )
    assert said is not None, reason
    deck.write_text(
        deck.read_text(encoding="utf-8").replace(".lib corners.lib", advised), encoding="utf-8"
    )
    settings.write_text(f"{said[1]}\n{said[2]}\n", encoding="utf-8")

    blocked = await terminal_experiment(server, _request(deck, request_id="running"))
    assert [f["code"] for f in blocked["failures"]] == ["lint_blocked"]
    assert await _current(started(), deck) == pytest.approx(1e-3)


@needs_ngspice
async def test_the_temperature_sweep_advised_on_ngspice_runs(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """``temp-as-param``'s advice for ngspice, copied into the deck. A 1 kOhm
    resistor with tc1 = 0.01 is 1 kOhm at the nominal 27 C and 2 kOhm at
    127 C, so 1 V drives 1 mA and 0.5 mA."""
    state = _session(config, monkeypatch, "ngspice")
    deck = _write(
        work_dir / "t.cir", "* t\n.param temp=27\nV1 a 0 1\nR1 a 0 1k tc1=0.01\n.op\n.end\n"
    )
    blocked = await terminal_experiment(state, _request(deck, request_id="blocked"))
    advice = blocked["hint"]
    card = re.search(
        r"ngspice has no \.step .*?write '(\.temp \{(\w+)\})' with '(\.param [^']+)'", advice
    )
    assert card is not None, advice
    deck.write_text(
        deck.read_text(encoding="utf-8").replace(".param temp=27", f"{card[3]}\n{card[1]}"),
        encoding="utf-8",
    )

    swept = await terminal_experiment(
        state,
        _request(deck, variations=[{"kind": "assign", "assign": {card[2]: [27, 127]}}]),
    )

    assert swept["status"] == "completed", swept
    read = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": swept["job_id"]}],
        recipes=[{"key": "i", "metric": "value", "expr": "I(V1)"}],
    )
    currents = [abs(row["value"]["value"]) for row in read["results"]["i"]["values"]]
    assert currents == pytest.approx([1e-3, 0.5e-3])


@needs_ngspice
@pytest.mark.parametrize("card", [".lib corners.lib", ".include ../corners.lib"])
async def test_the_card_advised_for_an_included_file_runs_in_the_deck(
    card: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice does not look for the library in the included file's folder, so
    the advised card is for the deck, and takes the place of the one in the
    included file."""
    deck = _deck(work_dir, ".include parts/setup.inc")
    if "../" not in card:
        (work_dir / "corners.lib").replace(_write(work_dir / "parts" / "corners.lib", ""))
    included = _write(work_dir / "parts" / "setup.inc", f"* setup\n{card}\n")
    state = _session(config, monkeypatch, "ngspice", "hsa")
    advised, reason = await _advice(state, deck)
    assert "written in the deck in place of this card" in reason
    assert "in the folder it was started in, then in the deck's" in reason

    included.write_text("* setup\n", encoding="utf-8")
    text = deck.read_text(encoding="utf-8")
    deck.write_text(text.replace("V1 a", f"{advised}\nV1 a"), encoding="utf-8")

    assert await _current(state, deck) == pytest.approx(1e-3)


async def test_a_deck_in_a_folder_with_a_space_is_told_that_the_folder_must_change(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The library's own name holds no space; the folder its copy is in does."""
    state = _session(config, monkeypatch, "ngspice", "hsa")
    deck = _deck(work_dir / "my work", ".lib corners.lib")

    advised, reason = await _advice(state, deck)

    assert advised == ".lib corners.lib ff"
    assert "the deck or the server's working folder has a space in its name" in reason


@needs_ngspice
def test_what_ngspice_42_reads_on_a_card_that_names_a_section(
    work_dir: Path,
):
    """What the advice rests on, measured on the build it names: a path with
    a space is not read, nor one relative to an included file."""
    build = subprocess.run(
        ["ngspice", "-v"], capture_output=True, text=True, timeout=60, check=False
    ).stdout
    if "ngspice-42" not in build:
        pytest.skip("the advice speaks for ngspice-42")
    deck = _deck(work_dir, "CARD")
    text = deck.read_text(encoding="utf-8")
    _write(work_dir / "parts" / "own.lib", SECTIONS)
    _write(work_dir / "parts" / "setup.inc", "* setup\n.lib own.lib ff\n")
    answers = []
    for card in (
        ".lib corners.lib ff",
        '.lib "my models/corner set.lib" ff',
        ".include parts/setup.inc",
    ):
        deck.write_text(text.replace("CARD", card), encoding="utf-8")
        run = subprocess.run(
            ["ngspice", "-n", "-D", "ngbehavior=hsa", "-b", deck.name],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        answers.append(re.findall(r"Could not find library file (\S+)", run.stdout + run.stderr))
    assert answers == [[], ["my"], ["own.lib"]]


@needs_ngspice
def test_where_ngspice_42_looks_for_the_library_of_an_included_file(work_dir: Path):
    """The order the advice gives, by the value read with one more folder
    holding the library each time: 3 V across 1, 2 and 3 kOhm."""
    build = subprocess.run(
        ["ngspice", "-v"], capture_output=True, text=True, timeout=60, check=False
    ).stdout
    if "ngspice-42" not in build:
        pytest.skip("the advice speaks for ngspice-42")
    started_in, folder = work_dir / "started", work_dir / "deck"
    started_in.mkdir()
    included = _write(folder / "parts" / "setup.inc", "* setup\n.lib own.lib ff\n")
    deck = _write(
        folder / "d.cir",
        f"* t\n.include {included.as_posix()}\nV1 a 0 3\nR1 a 0 {{rv}}\n"
        ".op\n.print op i(v1)\n.end\n",
    )
    read = []
    for place, value in ((folder / "parts", "1k"), (folder, "2k"), (started_in, "3k")):
        _write(place / "own.lib", f".lib ff\n.param rv={value}\n.endl ff\n")
        run = subprocess.run(
            ["ngspice", "-n", "-D", "ngbehavior=hsa", "-b", str(deck)],
            cwd=started_in,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        text = run.stdout + run.stderr
        if "Could not find library file own.lib" in text:
            read.append(None)
        else:
            row = re.search(r"^0\s+(\S+)", text, re.MULTILINE)
            assert row is not None, text
            read.append(abs(float(row[1])))
    assert read == [None, pytest.approx(1.5e-3), pytest.approx(1e-3)]


async def test_a_card_of_an_included_file_is_said_as_that_file_spells_it(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The library card is in an include of another folder, which reaches the
    library by a path up its own tree."""
    fake_simulator(monkeypatch)
    state = _session(config, monkeypatch, "ngspice")
    card = f".lib {work_dir.as_posix()}/corners.lib"
    deck = _deck(work_dir, ".include parts/setup.inc")
    included = _write(work_dir / "parts" / "setup.inc", f"* setup\n\n{card}\n")

    for finding in await _findings(state, deck, "lib-sections-dropped-ngspice"):
        assert finding["at"] == {"file": str(included), "line": 3}
        assert finding["subject"] == f"{work_dir.as_posix()}/corners.lib"
        assert finding["evidence"]["directive"] == card
        library = work_dir / "corners.lib"
        assert (
            f'Name the section: .lib "{library}" ff (sections: ff, tt)'
            in finding["evidence"]["reason"]
        )
        assert STORE not in json.dumps(finding), finding


async def test_a_finding_of_one_card_quotes_the_others_it_names_as_written(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Staging spells a micro sign ``u``; a finding that lists two cards of
    the deck, at the place of one, has both as the deck has them. A guard:
    a finding quoted so before its paths were translated too."""
    fake_simulator(monkeypatch)
    state = _session(config, monkeypatch, "ltspice")
    analyses = [".tran 10\u00b5", ".dc V1 0 1 100\u00b5"]
    deck = _write(
        work_dir / "d.cir", "\n".join(["* two", "V1 a 0 1", "R1 a 0 1k", *analyses, ".end", ""])
    )

    for finding in await _findings(state, deck, "analysis-count-ltspice"):
        assert finding["evidence"]["directives"] == analyses


async def test_a_live_include_with_a_folder_is_named_as_the_deck_names_it(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """An include read in place, whose file is not there: the staged card
    names it by its full path, and the finding as the deck does."""
    fake_simulator(monkeypatch)
    state = _session(config, monkeypatch, "ngspice")
    deck = _deck(work_dir, ".include parts/absent.inc")

    receipt = await terminal_experiment(state, _request(deck, allow_live_includes=True))

    finding = _of_run(receipt, "include-not-read")
    assert finding["subject"] == "parts/absent.inc"
    assert finding["at"] == {"file": str(deck), "line": 2}
    assert finding["evidence"]["directive"] == ".include parts/absent.inc"


async def test_a_circuit_check_quotes_the_data_file_as_the_deck_names_it(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A source that drives a node nothing else is on, from a data file, whose
    path staging rewrites on the card the dangling-node finding quotes."""
    fake_simulator(monkeypatch)
    state = _session(config, monkeypatch, "ltspice")
    _write(work_dir / "data" / "wave.txt", "0 0\n1m 1\n")
    source = "V2 loose 0 PWL file=data/wave.txt"
    deck = _write(work_dir / "d.cir", f"* data\nV1 a 0 1\nR1 a 0 1k\n{source}\n.tran 1m\n.end\n")

    receipt = await terminal_experiment(state, _request(deck))
    verified = await dispatched(state, "verify_circuit", path=str(deck))

    (of_run,) = (f for f in receipt["circuit_checks"]["findings"] if "loose" in json.dumps(f))
    (of_check,) = (f for f in verified["findings"] if f["rule_id"] == "dangling_node")
    assert of_run["rule_id"] == "dangling_node"
    assert of_run["evidence"]["card"] == of_check["evidence"]["card"] == source
    assert STORE not in json.dumps(receipt["circuit_checks"])


def _staged(state: SessionState, deck: Path, stage: Path, **options: Any) -> Preflight:
    found = preflight_deck(
        state,
        deck,
        origin=deck,
        staging_root=stage,
        simulator=NGspiceSimulator,
        reader=Producer("ngspice", None, None),
        ngbehavior="kiltpsa",
        **options,
    )
    assert found.staged is not None, found.refusal
    return found


@pytest.mark.parametrize("quoted", [str, repr], ids=["plain", "repr"])
def test_a_text_naming_a_staged_copy_names_the_users_file_however_it_quotes_it(
    quoted: Callable[[str], str],
    config: ServerConfig,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """``repr`` doubles the backslashes of a path, which on Windows every path
    has. Elsewhere a folder's name may hold one, so every platform reads
    this."""
    state = _session(config, monkeypatch, "ngspice")
    deck = _deck(work_dir / "with\\backslash", ".include corners.lib")
    found = _staged(state, deck, work_dir / "staged\\copies")
    assert found.staged is not None
    (library,) = found.staged.includes
    assert "\\" in str(library.staged_path)

    said = found.as_written(
        found.staged.staged_deck, 3, f"no section in {quoted(str(library.staged_path))} here"
    )

    assert said == f"no section in {quoted(str(library.source))} here"


def test_a_text_naming_a_staged_data_file_names_it_as_the_card_does(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """And one naming the place a data file is read live from keeps that
    place: the card gives the path of no copy."""
    state = _session(config, monkeypatch, "ngspice")
    live = _write(work_dir / "live.txt", "0 0\n1 1\n")
    _write(work_dir / "data" / "copied.txt", "0 0\n1 1\n")
    deck = _write(
        work_dir / "d.cir",
        '* data\n.model c filesource(file="data/copied.txt")\n'
        f'.model l filesource(file="{live.as_posix()}")\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n',
    )
    # A simulator started through WSL reads a live file by its Windows path.
    monkeypatch.setattr(wsl, "to_windows_path", lambda path: f"W:/drive/{Path(path).name}")
    found = _staged(state, deck, work_dir / "staged", windows_paths=True)
    assert found.staged is not None
    staged = found.staged.staged_deck
    copied, *read_live = found.staged.rewrites[staged]
    # A path that names its drive is one a Windows program reads as written,
    # so on Windows the card of the live file is left alone.
    assert len(read_live) == (0 if live.drive else 1)
    place = "W:/drive/live.txt" if read_live else live.as_posix()
    assert all(place in rewrite.staged for rewrite in read_live)

    assert (
        found.as_written(staged, 2, f"reads {unquote(copied.staged)} first")
        == "reads data/copied.txt first"
    )
    assert found.as_written(staged, 3, f"reads {place} first") == f"reads {place} first"


#: The rules the recorded decks below give a finding of, on either simulator.
#: A floor: fewer means the survey no longer reaches what it is meant to.
SURVEYED_RULES = 20


async def test_no_finding_of_any_rule_names_a_staged_copy(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every deck recorded under ``inputs/deck``, linted as a run on ngspice
    and on LTspice lints it, whatever rule its findings are of."""
    decks = work_dir / "deck"
    shutil.copytree(FIXTURES_DIR / "ltspice_recorded" / "inputs" / "deck", decks)
    stage = work_dir / "staged-copies"
    seen: set[str] = set()
    leaked: list[str] = []
    for simulator, family in ((NGspiceSimulator, "ngspice"), (LTspice, "ltspice")):
        state = _session(config, monkeypatch, family)
        for number, deck in enumerate(sorted(decks.glob("*.cir"))):
            found = preflight_deck(
                state,
                deck,
                origin=deck,
                staging_root=stage / family / str(number),
                simulator=simulator,
                reader=Producer(family, None, None),
                ngbehavior="kiltpsa" if family == "ngspice" else None,
                allow_live_includes=True,
            )
            for finding in found.findings:
                seen.add(finding["rule_id"])
                if "staged-copies" in json.dumps(finding):
                    leaked.append(f"{family} {deck.name}: {finding}")
    assert not leaked, "\n".join(leaked)
    assert seen <= RULES_BY_ID.keys()
    assert len(seen) >= SURVEYED_RULES, sorted(seen)
