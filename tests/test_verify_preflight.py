"""``verify_circuit``'s ``preflight`` check: whether a run with no
``execution`` and default options starts a circuit, answered by the function
the run itself asks (``lib/run_preflight.preflight_deck``).

The session runs ngspice in ``kiltpsa`` mode, spicelib's default. Nothing is
simulated: every deck here is refused before a simulator starts, or the run's
submission is the suite's stand-in (``fake_simulator``), so no ngspice binary
is needed. Where a test compares the check with a run, the run's answer is
read from the run's own reply.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.lint_rules import finding_rule_id
from ltspice_mcp.state import SessionState
from tests import _fake_netlister as fake_netlister
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    fake_simulator,
    terminal_experiment,
)

pytestmark = pytest.mark.asyncio

RECORDED_DECKS = FIXTURES_DIR / "ltspice_recorded" / "inputs" / "deck"

#: Decks a run with defaults does not start, or starts with a warning, each
#: named for what it lacks.
MISSING_MODEL = "* missing model\nV1 in 0 1\nR1 in out 1k\nD1 out 0 NOSUCH\n.op\n.end\n"
MISSING_INCLUDE = "* missing include\n.include missing.inc\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n"
BARE_LIBRARY_NAME = "* bare library name\n.lib LTC.lib\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n"
SECTIONED_LIB = (
    "* corner select\n.lib models.lib tt\nV1 a 0 1\nR1 a b 1k\nD1 b 0 dmod\n.op\n.end\n"
)
SECTIONED_LIBRARY = ".lib tt\n.model dmod d is=1e-14\n.endl tt\n"
SAVE_MEAS = (
    "* meas reads an unsaved node\n"
    "V1 in 0 PULSE(0 1 0 1n 1n 1m 2m)\n"
    "R1 in out 1k\n"
    "C1 out 0 1u\n"
    ".tran 1m\n"
    ".save V(out)\n"
    ".meas tran vmax MAX V(in)\n"
    ".end\n"
)
DIVIDER = "* divider\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
#: An element short of its nodes: the syntax check reports it, and so does
#: the lint rule of the same id at the same line.
SHORT_ELEMENT = "* short element\nV1 in 0 1\nR1 in\nR2 in 0 1k\n.op\n.end\n"

#: The decks recorded under inputs/deck that a run on ngspice in kiltpsa does
#: not start, for which verify_circuit once answered complete.
SURVEY_DECKS = (
    "default_models.cir",
    "lib_path_space_unquoted.cir",
    "lib_section.cir",
    "lib_whole_sectioned_rtt.cir",
    "lib_whole_sectioned_rff.cir",
    "lib_whole_sectioned_rout.cir",
    "param_temp.cir",
)


def _ngspice_session(work_dir: Path) -> SessionState:
    """A session whose default simulator is ngspice, run in spicelib's
    default ``kiltpsa`` mode, sandboxed to ``work_dir``."""
    config = ServerConfig(
        simulator="ngspice",
        working_dir=work_dir,
        allowed_paths=[work_dir],
        log_level="DEBUG",
        config_path=work_dir.parent / f"{work_dir.name}.ltspice-mcp.toml",
        write_config=False,
    )
    assert NGspiceSimulator._compatibility_mode == "kiltpsa"
    return SessionState.create(config, available={"ngspice": NGspiceSimulator})


@pytest.fixture
def ngspice_state(work_dir: Path) -> SessionState:
    return _ngspice_session(work_dir)


def _deck(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_bytes(text.encode("utf-8"))
    return path


async def _verify(state: SessionState, path: Path, **extra: Any) -> dict[str, Any]:
    return await dispatched(state, "verify_circuit", path=str(path), **extra)


def _errors(data: dict[str, Any]) -> list[tuple[str, int | None]]:
    return sorted(
        (f["rule_id"], f["at"].get("line"))
        for f in data.get("findings", [])
        if f["severity"] == "error"
    )


async def _run_answer(state: SessionState, path: Path, request_id: str) -> set[str]:
    """What a run with no ``execution`` and default options refuses ``path``
    with, read from the run's own reply: the failure code of a staging
    refusal, else the blocking lint rules, in verify_circuit's spelling.
    Empty when the run starts the circuit."""
    receipt = await terminal_experiment(
        state,
        {
            "request_id": request_id,
            "circuits": [{"path": str(path)}],
            "execution": {"wait_s": LIVENESS_S},
        },
    )
    codes = {failure["code"] for failure in receipt.get("failures") or ()}
    if codes == {"lint_blocked"}:
        return {
            finding_rule_id(finding["rule_id"])
            for entry in receipt.get("lint") or ()
            for finding in entry.get("findings") or ()
            if finding["severity"] == "error"
        }
    return codes


# ---------------------------------------------------------------------------
# Each deck a run does not start, by its expected finding
# ---------------------------------------------------------------------------


async def test_a_missing_model_is_an_error_at_its_card(ngspice_state: SessionState, work_dir: Path):
    deck = _deck(work_dir, "nosuch.cir", MISSING_MODEL)
    data = await _verify(ngspice_state, deck)
    assert "preflight" in data["checks_run"], data
    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "model_missing"]
    assert finding["severity"] == "error"
    assert finding["at"] == {"file": str(deck), "line": 4}
    assert finding["subject"] == "D1"
    assert data["outcome"] == "partial"


async def test_a_missing_include_is_a_staging_refusal_and_no_rule_runs(
    ngspice_state: SessionState, work_dir: Path
):
    deck = _deck(work_dir, "noinc.cir", MISSING_INCLUDE)
    data = await _verify(ngspice_state, deck)
    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "include_unstaged"]
    assert finding["severity"] == "error"
    assert finding["at"] == {"file": str(deck), "line": 2}
    assert finding["subject"] == "missing.inc"
    assert "missing.inc" in finding["evidence"]["detail"]
    assert "preflight: staging refused line 2, so no lint rule ran." in data["observations"]
    assert data["outcome"] == "partial"


async def test_a_bare_library_name_is_refused_as_a_run_refuses_it(
    ngspice_state: SessionState, work_dir: Path
):
    deck = _deck(work_dir, "ltc.cir", BARE_LIBRARY_NAME)
    data = await _verify(ngspice_state, deck)
    assert _errors(data) == [("include_unstaged", 2)]


async def test_a_sectioned_lib_gives_both_rules_a_run_blocks_on(
    ngspice_state: SessionState, work_dir: Path
):
    _deck(work_dir, "models.lib", SECTIONED_LIBRARY)
    deck = _deck(work_dir, "corner.cir", SECTIONED_LIB)
    data = await _verify(ngspice_state, deck)
    assert _errors(data) == [("lib_section_ngspice", 2), ("model_missing", 5)]


async def test_a_meas_of_an_unsaved_node_is_an_error_and_the_batch_meas_a_warning(
    ngspice_state: SessionState, work_dir: Path
):
    deck = _deck(work_dir, "meas.cir", SAVE_MEAS)
    data = await _verify(ngspice_state, deck)
    by_rule = {f["rule_id"]: f for f in data.get("findings", [])}
    assert by_rule["save_meas_coverage"]["severity"] == "error"
    assert by_rule["save_meas_coverage"]["at"]["line"] == 7
    assert by_rule["meas_ngspice_batch"]["severity"] == "warning"
    assert by_rule["meas_ngspice_batch"]["at"]["line"] == 7


async def test_a_deck_a_run_starts_is_clean_and_says_only_that(
    ngspice_state: SessionState, work_dir: Path
):
    deck = _deck(work_dir, "divider.cir", DIVIDER)
    data = await _verify(ngspice_state, deck)
    assert data["checks_run"] == ["syntax", "quality", "preflight"]
    assert "findings" not in data, data["findings"]
    assert data["outcome"] == "complete"
    assert data["hint"].startswith("No finding in the checks that ran.")
    assert "Not run:" not in data["hint"]


async def test_no_simulator_is_a_skipped_row(state_no_sim: SessionState, work_dir: Path):
    deck = _deck(work_dir, "nosuch.cir", MISSING_MODEL)
    data = await _verify(state_no_sim, deck)
    assert "preflight" not in data["checks_run"]
    assert {
        "check": "preflight",
        "reason": "no simulator is detected; a run is refused here",
    } in data["checks_skipped"]


async def test_a_sheet_without_ltspice_is_refused_as_a_run_refuses_it(
    ngspice_state: SessionState, work_dir: Path
):
    """No LTspice exports the sheet, so a run fails it with
    asc_export_unavailable; the check reports that at the sheet."""
    sheet = work_dir / "sheet_directive.asc"
    shutil.copy(RECORDED_DECKS / "libname" / "sheet_directive.asc", sheet)
    data = await _verify(ngspice_state, sheet)
    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "asc_export_unavailable"]
    assert finding["severity"] == "error"
    assert finding["at"] == {"file": str(sheet)}
    assert data["outcome"] == "partial"
    assert {"check": "preflight", "reason": "no export to read: LTspice not detected"} in data[
        "checks_skipped"
    ]
    assert await _run_answer(ngspice_state, sheet, "sheet-no-ltspice") == {
        "asc_export_unavailable"
    }


async def test_a_sheet_s_export_is_linted_and_placed_on_the_sheet(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The netlist the export check wrote, adapted as a run adapts it, is
    staged and linted; a finding is placed at the sheet with its export line,
    and a run of the same sheet blocks on the same rule."""
    fake_simulator(monkeypatch)
    sheet = work_dir / "sheet_directive.asc"
    shutil.copy(RECORDED_DECKS / "libname" / "sheet_directive.asc", sheet)
    fake_netlister.install_fixed_exporter(ngspice_state, MISSING_MODEL)
    data = await _verify(ngspice_state, sheet)
    assert "preflight" in data["checks_run"], data
    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "model_missing"]
    assert finding["at"] == {"file": str(sheet)}
    assert finding["evidence"]["export_line"] == 4
    assert await _run_answer(ngspice_state, sheet, "sheet-export") == {"model_missing"}


async def test_a_finding_the_syntax_check_reports_is_not_repeated(
    ngspice_state: SessionState, work_dir: Path
):
    """The syntax check and the preflight's lint both read a card with too few
    nodes; the reply reports it once. A guard rather than a regression test:
    it passes before the preflight exists, and fails if the preflight's
    findings are added without the filter that leaves out a repeat."""
    deck = _deck(work_dir, "short.cir", SHORT_ELEMENT)
    data = await _verify(ngspice_state, deck)
    arity = [f for f in data.get("findings", []) if f["rule_id"] == "element_arity"]
    assert len(arity) == 1, arity


#: Decks whose one fact the lint and another check report under two ids: the
#: deck, and the id the other check reports it under.
ALIASED_FACTS = (
    ("* twice\nV1 a 0 1\nC1 a 0 1u Rser=1 Rser=2\n.op\n.end\n", "duplicate_parameter"),
    ("* same name\nV1 x 0 1\nR1 x 0 1k\nR1 x 0 2k\n.op\n.end\n", "shared_reference"),
)


@pytest.mark.parametrize(
    ("text", "reported_as"), ALIASED_FACTS, ids=["parameter_twice", "reference_twice"]
)
async def test_a_fact_another_check_reports_under_another_id_is_not_repeated(
    ngspice_state: SessionState, work_dir: Path, text: str, reported_as: str
):
    """A parameter given twice and a reference used twice are each reported by
    the syntax or quality check and by a lint rule spelled differently; the
    reply reports each fact once, under the other check's id."""
    deck = _deck(work_dir, "aliased.cir", text)
    data = await _verify(ngspice_state, deck)
    assert "preflight" in data["checks_run"], data
    rules = [f["rule_id"] for f in data.get("findings", [])]
    assert reported_as in rules, rules
    assert not {"duplicate_param", "repeated_reference"} & set(rules), rules


#: A deck one folder down that reads a sectioned library by a relative path,
#: which a run rewrites to the staged copy's path.
RELATIVE_SECTIONED_LIB = (
    "* relative library\n.lib ../lib/models.lib tt\nV1 a 0 1\nR1 a b 1k\n"
    "D1 b 0 dmod\n.op\n.end\n"
)
#: The card as the user's deck writes it.
RELATIVE_LIB_CARD = ".lib ../lib/models.lib tt"


def _quoted(findings: list[dict[str, Any]]) -> list[str]:
    """Every text a finding's evidence quotes."""
    texts: list[str] = []
    for finding in findings:
        for value in (finding.get("evidence") or {}).values():
            texts.extend(v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))
    return texts


async def test_a_card_staging_rewrites_is_quoted_as_the_user_wrote_it(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Staging rewrites a library card's relative path to its staged copy; the
    run's lint finding and the check's quote the card as the user's deck
    writes it, at that deck's line."""
    fake_simulator(monkeypatch)
    (work_dir / "lib").mkdir()
    (work_dir / "lib" / "models.lib").write_text(SECTIONED_LIBRARY, encoding="utf-8")
    (work_dir / "sub").mkdir()
    deck = _deck(work_dir / "sub", "relative.cir", RELATIVE_SECTIONED_LIB)
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "lint-quote",
            "circuits": [{"path": str(deck)}],
            "lint": "warn",
            "execution": {"wait_s": LIVENESS_S},
        },
    )
    (entry,) = receipt["lint"]
    run_findings = [f for f in entry["findings"] if f["rule_id"] == "lib-section-ngspice"]
    assert [f["at"]["line"] for f in run_findings] == [2], entry
    assert RELATIVE_LIB_CARD in _quoted(run_findings), run_findings
    data = await _verify(ngspice_state, deck)
    check_findings = [
        f for f in data.get("findings", []) if f["rule_id"] == "lib_section_ngspice"
    ]
    assert [f["at"] for f in check_findings] == [{"file": str(deck), "line": 2}], data
    assert RELATIVE_LIB_CARD in _quoted(check_findings), check_findings
    for text in [*_quoted(run_findings), *_quoted(check_findings)]:
        assert ".ltspice-mcp" not in text, text


async def test_the_coverage_is_said_in_full_once_and_short_after(
    ngspice_state: SessionState, work_dir: Path
):
    """What a preflight reply rests on, the simulator and its mode, is in every
    reply whose preflight ran: in full the first time, then short."""
    deck = _deck(work_dir, "divider.cir", DIVIDER)
    first = await _verify(ngspice_state, deck)
    assert "preflight read each deck as a run on ngspice (mode kiltpsa)" in first["hint"]
    second = await _verify(ngspice_state, deck)
    assert "preflight read each deck" not in second["hint"]
    assert "preflight: as a run on ngspice (kiltpsa) with defaults." in second["hint"]


async def test_a_run_s_lint_findings_name_the_user_s_file(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The run's lint findings, like the check's, are at the file the caller
    wrote and quote the card as it is written there."""
    fake_simulator(monkeypatch)
    deck = _deck(work_dir, "nosuch.cir", MISSING_MODEL)
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "lint-place",
            "circuits": [{"path": str(deck)}],
            "lint": "warn",
            "execution": {"wait_s": LIVENESS_S},
        },
    )
    (entry,) = receipt["lint"]
    findings = entry["findings"]
    files = {entry.get("file")} | {f.get("at", {}).get("file") for f in findings}
    assert files - {None} == {str(deck)}, receipt["lint"]


# ---------------------------------------------------------------------------
# One answer with the run
# ---------------------------------------------------------------------------


def _side_by_side_decks() -> list[str]:
    libname = sorted(
        str(path.relative_to(RECORDED_DECKS)) for path in (RECORDED_DECKS / "libname").glob("*.cir")
    )
    return [*SURVEY_DECKS, *libname]


@pytest.mark.parametrize("name", _side_by_side_decks())
async def test_the_check_and_the_run_refuse_a_recorded_deck_alike(
    name: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """For each recorded deck a run refuses before a simulator starts, the
    check's errors are the run's: its failure code, or its blocking lint rules,
    read from the run's own reply."""
    fake_simulator(monkeypatch)
    shutil.copytree(RECORDED_DECKS, work_dir / "deck")
    state = _ngspice_session(work_dir)
    deck = work_dir / "deck" / name
    refused = await _run_answer(state, deck, "side-by-side")
    assert refused, f"a run starts {name}"
    data = await _verify(state, deck)
    assert {rule for rule, _line in _errors(data)} == refused


@pytest.mark.parametrize(
    "text",
    [MISSING_MODEL, MISSING_INCLUDE, BARE_LIBRARY_NAME, SECTIONED_LIB, SAVE_MEAS],
    ids=["model", "include", "libname", "section", "meas"],
)
async def test_the_check_and_the_run_refuse_a_hard_case_alike(
    text: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_simulator(monkeypatch)
    _deck(work_dir, "models.lib", SECTIONED_LIBRARY)
    state = _ngspice_session(work_dir)
    deck = _deck(work_dir, "hard.cir", text)
    refused = await _run_answer(state, deck, "hard-case")
    data = await _verify(state, deck)
    assert {rule for rule, _line in _errors(data)} == refused

