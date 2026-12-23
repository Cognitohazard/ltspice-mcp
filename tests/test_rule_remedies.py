"""A rule's remedy is said once per reply, in the hint, and a running job's
findings come with the call that cancels it.

A lint or sheet rule whose explanation is the same for every finding has a
remedy: the text is not in any finding, and the reply's hint says it once,
after the rule's id, as the session pointer ``remedy:<rule id>``
(``lib/pointers.py``). On MCP a remedy the session was sent in full is left
out of a later reply that shortens, and the one sentence that says notes were
shortened names the reference call that gives it again; ``jobs(action=
"status")`` and the Python API's automatic entry send every remedy in full.

A run of a circuit whose circuit checks found something goes on; its receipt,
while the job is not in a final status, names the cancel call, ready to send,
with the receipt's own token. No ``jobs`` reply repeats it.

The expected texts are the rules' texts as the linter wrote them into each
finding before they moved, written out here.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store, now
from ltspice_mcp.lib.experiment_types import Completeness, ExperimentJob, SourceRecord
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.pointers import POINTERS
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.receipts import render_receipt_snapshot, snapshot_receipt
from tests._asc_ops import build_sheet, sha_of
from tests._fake_netlister import install_fixed_exporter
from tests.call_check import _arguments, calls_named, calls_refused
from tests.conftest import (
    LIVENESS_S,
    FakeSim,
    SyncApi,
    dispatched,
    fake_simulator,
)
from tests.test_run_checks import _LDO_OPEN_STAND_IN, _sheet

#: Each rule's text, as every finding of it carried it in ``evidence.reason``.
_TEXT = {
    "suffix-mega-milli": "SPICE interprets M as milli; write mega as Meg.",
    "meas-trig-degrees": (
        "On the default settings of LTspice 26 and XVII, sin, cos, tan, asin, acos, "
        "atan and atan2 take and give degrees inside a .meas and radians inside a "
        "B source: atan2(1,1) is 45 in a .meas and 0.785398 in a B source, and "
        "cos(pi) is 0.998497 against -1. The .meas unit is the per-user setting "
        "'Use radian measure in waveform expressions' (RadianMeasure), so the deck "
        "does not decide it. Compute the expression in a B source and measure its "
        "node (B1 x 0 V=V(out)*cos(2*pi*f*time), then .meas tran r INTEG V(x)), or "
        "combine the measured values after the run. A deck written for degrees runs "
        'with run_experiments\' suppress: ["meas-trig-degrees"], and its .meas is '
        "right only where that setting is left at its default (off), on the machine "
        "that runs it."
    ),
    "meas-ngspice-batch": (
        "ngspice batch mode with a raw output skips top-level .meas: "
        "the deck runs but such a measurement is not evaluated, and "
        "reading the run relays ngspice's notice of the skip. Measure "
        "the waveform with analyze_results (signal_stats or value), or "
        "inside a .control block."
    ),
    "lib-section-ngspice": (
        'Set [simulator] ngbehavior = "hsa" in the server config (or '
        "LTSPICE_MCP_NGBEHAVIOR=hsa) and restart the server; ngspice "
        "then loads the section."
    ),
    "unresolved_symbol": (
        "Put a readable .asy file of the symbol beside the sheet, or add the folder that "
        "holds one to [schematic] symbol_paths (LTSPICE_MCP_SYMBOL_PATHS), which the server "
        'reads when it starts; inspect(queries=[{"kind": "symbols", "path": <the sheet\'s path>}]) '
        "lists the symbol names this sheet resolves."
    ),
    "duplicate_wire": "Remove all but one of the copies; one copy draws the same connection.",
}


def _said(rule: str) -> str:
    """A rule's remedy as a hint says it."""
    return f"{rule}: {_TEXT[rule]}"


def _tokens(value: Any) -> int:
    """Characters of compact JSON divided by 4."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))) // 4


def _lint_findings(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return [f for entry in reply.get("lint", []) for f in entry.get("findings", [])]


def _ltspice_state(config: ServerConfig) -> SessionState:
    return SessionState.create(config, available={"ltspice": type("LTspice", (FakeSim,), {})})


def _ngspice_state(config: ServerConfig) -> SessionState:
    return SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )


async def _run(state: SessionState, deck: Path, request_id: str, **extra: Any) -> dict[str, Any]:
    extra.setdefault("execution", {"wait_s": LIVENESS_S})
    return await dispatched(
        state,
        "run_experiments",
        request_id=request_id,
        circuits=[{"path": str(deck), "id": deck.stem}],
        **extra,
    )


async def _api_receipt(
    state: SessionState, deck: Path, request_id: str, **extra: Any
) -> dict[str, Any]:
    """The Python API's receipt of a job run on the test's loop: the API runs
    each call on a loop of its own, which would end a job it started, so it
    reads this one back by its request id."""
    extra.setdefault("execution", {"wait_s": LIVENESS_S})
    await _run(state, deck, request_id, **extra)
    circuits = [{"path": str(deck), "id": deck.stem}]
    return await asyncio.to_thread(
        lambda: SyncApi(state).run_experiments(request_id=request_id, circuits=circuits, **extra)
    )


#: Two rules with one text for every finding (suffix-mega-milli twice,
#: meas-trig-degrees), and one whose reason is the finding's own
#: (meas-name-ltspice).
_THREE_RULES = (
    "* three rules\n"
    "V1 in 0 SIN(0 1 1k)\n"
    "R1 in out 1M\n"
    "R2 out 0 2M\n"
    ".meas tran p PARAM atan2(1,1)\n"
    ".meas tran pi MAX V(out)\n"
    ".tran 2m\n"
    ".end\n"
)


def _order_of_first_findings(findings: list[dict[str, Any]], rules: set[str]) -> list[str]:
    return [rule for rule in dict.fromkeys(f["rule_id"] for f in findings) if rule in rules]


# ---------------------------------------------------------------------------
# A run's receipt
# ---------------------------------------------------------------------------


async def test_a_run_says_each_rules_remedy_once_in_its_hint_and_not_in_its_findings(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Two findings of suffix-mega-milli and one of meas-trig-degrees: each
    rule's text stands once in the hint, after the routes, in the order of its
    first finding, and no finding of either carries it. meas-name-ltspice's
    reason is the finding's own, so it stays in the finding and the hint does
    not name the rule. The Python API's receipt says the same."""
    fake_simulator(monkeypatch)
    state = _ltspice_state(config)
    deck = work_dir / "three.cir"
    deck.write_text(_THREE_RULES, encoding="utf-8")
    receipt = await _run(state, deck, "three-rules", lint="warn")
    api_receipt = await _api_receipt(_ltspice_state(config), deck, "three-rules-api", lint="warn")
    for reply in (receipt, api_receipt):
        findings = _lint_findings(reply)
        by_rule = {rule: [f for f in findings if f["rule_id"] == rule] for rule in _TEXT}
        assert len(by_rule["suffix-mega-milli"]) == 2
        assert len(by_rule["meas-trig-degrees"]) == 1
        for rule in ("suffix-mega-milli", "meas-trig-degrees"):
            for finding in by_rule[rule]:
                assert "reason" not in finding["evidence"], finding
            assert reply["hint"].count(_said(rule)) == 1, reply["hint"]
        assert by_rule["meas-trig-degrees"][0]["evidence"]["functions"] == ["atan2"]
        assert by_rule["suffix-mega-milli"][0]["evidence"]["tokens"] == ["1M"]
        (named,) = [f for f in findings if f["rule_id"] == "meas-name-ltspice"]
        assert named["evidence"]["reason"]
        assert "meas-name-ltspice:" not in reply["hint"]
        order = _order_of_first_findings(findings, {"suffix-mega-milli", "meas-trig-degrees"})
        places = [reply["hint"].index(_said(rule)) for rule in order]
        assert places == sorted(places)


_EIGHTY_FOUR = (
    "* 84 measures\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 1u\n"
    + "".join(f".meas tran m{i} MAX V(out) FROM={i}u TO={i + 1}u\n" for i in range(84))
    + ".tran 1u 1m\n.end\n"
)


#: What the 84 findings take, their place named as "deck.cir": about 9,400
#: tokens while each carried the rule's text, 5,600 of them the text.
TOKENS_OF_FINDINGS = 3874


def test_eighty_four_measures_linted_for_ngspice_carry_the_text_in_no_finding(tmp_path: Path):
    """84 top-level ``.meas`` linted for ngspice: no finding carries the
    rule's text, which a hint says once in at most 71 tokens."""
    findings = lint_deck(_EIGHTY_FOUR, tmp_path / "deck.cir", "ngspice", "NGspiceSimulator")
    assert len(findings) == 84
    assert {f["rule_id"] for f in findings} == {"meas-ngspice-batch"}
    assert all("reason" not in f["evidence"] for f in findings)
    # Each finding's place names the deck's path, whose length depends on
    # the machine: it is measured as "deck.cir".
    placed = [{**f, "at": {**f["at"], "file": "deck.cir"}} for f in findings]
    assert _tokens(placed) <= TOKENS_OF_FINDINGS
    assert _tokens(placed) // len(placed) <= TOKENS_OF_FINDINGS // 84
    assert _tokens(_said("meas-ngspice-batch")) <= 72


async def test_a_second_receipt_of_the_session_leaves_the_remedy_out_and_names_the_reference(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice: the first receipt says meas-ngspice-batch's text in full; the
    second, of another job in the same session, leaves it out, and its hint
    names the reference call that gives it again. The Python API's second
    answer has it in full."""
    fake_simulator(monkeypatch)
    state = _ngspice_state(config)
    deck = work_dir / "many.cir"
    deck.write_text(_EIGHTY_FOUR, encoding="utf-8")
    first = await _run(state, deck, "many-1")
    second = await _run(state, deck, "many-2")
    assert first["hint"].count(_said("meas-ngspice-batch")) == 1
    assert _said("meas-ngspice-batch") not in second["hint"]
    reference = 'inspect(queries=[{"kind": "reference", "query": <the rule\'s id>}])'
    assert reference in second["hint"]
    assert all("reason" not in f["evidence"] for f in _lint_findings(second))

    api_state = _ngspice_state(config)
    for request_id in ("many-api-1", "many-api-2"):
        reply = await _api_receipt(api_state, deck, request_id)
        assert reply["hint"].count(_said("meas-ngspice-batch")) == 1


async def test_a_status_sends_every_remedy_in_full_and_a_wait_leaves_it_out(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_simulator(monkeypatch)
    state = _ltspice_state(config)
    deck = work_dir / "three.cir"
    deck.write_text(_THREE_RULES, encoding="utf-8")
    receipt = await _run(state, deck, "status-full", lint="warn")
    assert _said("suffix-mega-milli") in receipt["hint"]
    wait = await dispatched(
        state, "jobs", action="wait", job_id=receipt["job_id"], wait_s=LIVENESS_S
    )
    assert _said("suffix-mega-milli") not in wait.get("hint", "")
    status = await dispatched(state, "jobs", action="status", job_id=receipt["job_id"])
    assert status["hint"].count(_said("suffix-mega-milli")) == 1
    assert status["hint"].count(_said("meas-trig-degrees")) == 1


async def test_a_wait_and_a_status_of_a_running_job_keep_the_wait_and_say_the_remedies(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A job held running by the stand-in simulator: its status says to wait
    and then the remedies of the findings it carries, in full; a wait of the
    same session says to wait and leaves out what was said; the Python API's
    wait has them in full."""
    held: list = []
    fake_simulator(monkeypatch, delay_s=None, held=held)
    state = _ltspice_state(config)
    deck = work_dir / "three.cir"
    deck.write_text(_THREE_RULES, encoding="utf-8")
    receipt = await _run(state, deck, "running", lint="warn", execution={"wait_s": 0})
    job_id = receipt["job_id"]
    assert receipt["status"] not in {"completed", "failed", "cancelled"}
    try:
        wait_call = f'jobs(action="wait", job_id="{job_id}")'
        status = await dispatched(state, "jobs", action="status", job_id=job_id)
        assert status["hint"].startswith(f"Job {job_id} is still")
        assert wait_call in status["hint"]
        assert status["hint"].index(wait_call) < status["hint"].index(_said("suffix-mega-milli"))
        assert status["hint"].count(_said("meas-trig-degrees")) == 1
        wait = await dispatched(state, "jobs", action="wait", job_id=job_id, wait_s=0)
        assert wait_call in wait["hint"]
        assert _said("suffix-mega-milli") not in wait["hint"]
        api_wait = await asyncio.to_thread(
            lambda: SyncApi(state).jobs(action="wait", job_id=job_id, wait_s=0)
        )
        assert api_wait["hint"].count(_said("suffix-mega-milli")) == 1
    finally:
        await _cancel(state, receipt)


async def test_a_record_written_before_this_change_keeps_its_reason_text_and_the_hint_says_it(
    config: ServerConfig, work_dir: Path
):
    """A job record of linter version 15 holds the text in its findings; it is
    sent as stored, and the hint says the remedy as for a new record, so the
    reply holds the text twice."""
    deck = work_dir / "old.cir"
    deck.write_text("* old\nR1 a 0 1M\n.op\n.end\n", encoding="utf-8")
    stored = {
        "rule_id": "suffix-mega-milli",
        "severity": "warning",
        "ok": False,
        "evidence": {"tokens": ["1M"], "reason": _TEXT["suffix-mega-milli"]},
        "at": {"file": str(deck), "line": 2},
        "subject": "1M",
    }
    job = ExperimentJob(
        job_id="exp_old",
        request_id="request-old",
        fingerprint="fingerprint",
        canonicalizer_version=1,
        control_token="control-token",
        store_path=Store(work_dir).job_record("exp_old"),
        cases=[],
        sources=[
            SourceRecord(
                circuit="old",
                path=deck.resolve(),
                sha256="a" * 64,
                staged_deck=deck,
                simulator="ltspice",
                linter_version="15",
                lint_findings=[stored],
            )
        ],
        simulator="ltspice",
        completeness=Completeness(declared=1, expanded=0),
        status="completed",
        owner_pid=0,
        completed_at=now(),
    )
    experiment_store.save_job(job)
    experiment_store.register_circuits(job, work_dir)
    state = _ltspice_state(config)
    status = await dispatched(state, "jobs", action="status", job_id="exp_old")
    (finding,) = _lint_findings(status)
    assert finding["evidence"]["reason"] == _TEXT["suffix-mega-milli"]
    assert status["hint"].count(_said("suffix-mega-milli")) == 1


@pytest.mark.parametrize(
    ("mode", "cause"),
    [
        (
            "kiltpsa",
            "this compatibility mode treats a sectioned .lib as plain includes and drops "
            "the section, so ngspice cannot find the file.",
        ),
        (
            "s3",
            "this compatibility mode (s3) does not read .lib at all, so the section's "
            "names are undefined.",
        ),
    ],
)
async def test_lib_section_ngspice_keeps_its_modes_cause_and_says_its_setting_once(
    config: ServerConfig,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    cause: str,
):
    """The cause depends on the mode, so it stays in the finding; the setting
    that makes ngspice load the section is the rule's remedy, in the hint."""
    fake_simulator(monkeypatch)
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", mode)
    (work_dir / "models.lib").write_text(".lib tt\n.param rv=1k\n.endl tt\n", encoding="utf-8")
    deck = work_dir / "sect.cir"
    deck.write_text('* s\n.lib "models.lib" tt\nR1 a 0 {rv}\n.op\n.end\n', encoding="utf-8")
    receipt = await _run(_ngspice_state(config), deck, f"sect-{mode}", lint="warn")
    api_receipt = await _api_receipt(
        _ngspice_state(config), deck, f"sect-api-{mode}", lint="warn"
    )
    for reply in (receipt, api_receipt):
        (finding,) = [f for f in _lint_findings(reply) if f["rule_id"] == "lib-section-ngspice"]
        assert finding["evidence"]["reason"] == cause
        assert finding["evidence"]["ngbehavior"] == mode
        assert reply["hint"].count(_said("lib-section-ngspice")) == 1


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
async def test_ngspice_skipping_a_top_level_meas_gets_the_rules_remedy_and_no_route(
    work_dir: Path,
):
    """ngspice in batch mode skips a top-level ``.meas``: the receipt names no
    route to the measurements recipe, and its hint says meas-ngspice-batch's
    remedy, which is the way on."""
    from ltspice_mcp.lib.simulator import detect_simulators
    from tests.conftest import terminal_experiment

    (work_dir / "deck.cir").write_text(
        "V1 in 0 1\n.meas tran peak MAX V(in)\n.tran 1u 1m\n.end\n", encoding="utf-8"
    )
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    state = SessionState.create(config, detect_simulators(config))
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "meas-ngspice-batch-remedy",
            "circuits": [{"path": "deck.cir", "id": "dut"}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert '"metric": "measurements"' not in receipt["hint"]
    assert receipt["hint"].count(_said("meas-ngspice-batch")) == 1


# ---------------------------------------------------------------------------
# verify_circuit and edit_schematic
# ---------------------------------------------------------------------------


async def test_verify_circuit_and_a_run_say_one_remedy_for_a_meas_in_degrees(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """``verify_circuit``'s ``meas_trig_degrees`` finding is lint rule
    meas-trig-degrees': it carries no text, and the hint says the rule's
    remedy, the same text a run's hint says, at the tool and the Python API."""
    fake_simulator(monkeypatch)
    state = _ltspice_state(config)
    deck = work_dir / "trig.cir"
    deck.write_text(
        "* trig\nV1 out 0 SIN(0 1 1k)\n.meas tran p PARAM atan2(1,1)\n.tran 2m\n.end\n",
        encoding="utf-8",
    )
    checked = await dispatched(state, "verify_circuit", path=str(deck), checks=["syntax"])
    api_checked = await asyncio.to_thread(
        SyncApi(state).verify_circuit, path=str(deck), checks=["syntax"]
    )
    # A session says a remedy once, so the run is a session of its own.
    run = await _run(_ltspice_state(config), deck, "trig-run", lint="warn")
    for reply in (checked, api_checked):
        (finding,) = [f for f in reply["findings"] if f["rule_id"] == "meas_trig_degrees"]
        assert "reason" not in finding["evidence"]
        assert finding["evidence"]["functions"] == ["atan2"]
        assert reply["hint"].count(_said("meas-trig-degrees")) == 1
    assert run["hint"].count(_said("meas-trig-degrees")) == 1


def _unresolved_sheet(folder: Path) -> Path:
    sheet = folder / "lost.asc"
    sheet.write_text(
        "Version 4\nSHEET 1 880 680\nSYMBOL nosuchsym 400 400 R0\nSYMATTR InstName X9\n",
        encoding="utf-8",
    )
    return sheet


async def test_verify_circuit_says_a_sheet_rules_remedy_once_per_session(
    state_no_sim: SessionState, work_dir: Path
):
    """A part whose symbol is not found: the first check says the remedy of
    unresolved_symbol, whose call names the sheet by a placeholder; a second
    check in the session leaves it out; the Python API has it every time."""
    sheet = _unresolved_sheet(work_dir)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(sheet))
    second = await dispatched(state_no_sim, "verify_circuit", path=str(sheet))
    assert [f["rule_id"] for f in first["findings"]] == ["unresolved_symbol"]
    assert first["hint"].count(_said("unresolved_symbol")) == 1
    assert _said("unresolved_symbol") not in second["hint"]
    api = SyncApi(state_no_sim)
    for _ in range(2):
        reply = await asyncio.to_thread(api.verify_circuit, path=str(sheet))
        assert reply["hint"].count(_said("unresolved_symbol")) == 1


def test_the_unresolved_symbol_remedy_holds_no_path_and_its_call_validates():
    """The call writes the sheet as a placeholder, so the text is one for
    every sheet and platform; filled with a Windows path and a non-ASCII name
    it is written with JSON escapes and validates."""
    said = POINTERS["remedy:unresolved_symbol"].text()
    assert said == _said("unresolved_symbol")
    (call,) = calls_named(said)
    assert POINTERS["remedy:unresolved_symbol"].calls() == (call,)
    assert calls_refused(call) == []
    filled = call.replace("<the sheet's path>", json.dumps("D:\\Jürgen\\proj\\a.asc"))
    assert "\\\\" in filled
    assert calls_refused(filled) == []
    assert _arguments(filled[len("inspect(") : -1]).arguments == {
        "queries": [{"kind": "symbols", "path": "D:\\Jürgen\\proj\\a.asc"}]
    }


async def test_edit_schematic_says_a_sheet_rules_remedy_once_per_session(
    asc_state: SessionState, work_dir: Path
):
    """A sheet with a wire drawn twice: an edit that lists what the sheet
    already had says duplicate_wire's remedy; the next edit of the session
    leaves it out; the Python API has it every time."""
    await build_sheet(asc_state, "twice")
    path = work_dir / "twice.asc"
    path.write_text(path.read_text() + "WIRE 100 100 200 100\nWIRE 200 100 100 100\n")

    async def edit(x: int) -> dict[str, Any]:
        return await dispatched(
            asc_state,
            "edit_schematic",
            path=str(path),
            expected_sha256=sha_of(path),
            ops=[{"op": "add_directive", "instruction": f".param p{x}=1", "x": x, "y": 600}],
            return_views=["preexisting"],
        )

    first = await edit(0)
    rows = first["views"]["preexisting"]["items"]
    assert "duplicate_wire" in {row.get("kind") for row in rows}
    assert first["hint"].count(_said("duplicate_wire")) == 1
    second = await edit(200)
    assert _said("duplicate_wire") not in second.get("hint", "")
    api = SyncApi(asc_state)
    for x in (400, 600):
        reply = await asyncio.to_thread(
            api.edit_schematic,
            path=str(path),
            expected_sha256=sha_of(path),
            ops=[{"op": "add_directive", "instruction": f".param p{x}=1", "x": x, "y": 600}],
            return_views=["preexisting"],
        )
        assert reply["hint"].count(_said("duplicate_wire")) == 1


# ---------------------------------------------------------------------------
# The reference index has a rule family
# ---------------------------------------------------------------------------


async def test_the_reference_gives_a_rules_remedy_by_its_id(state_no_sim: SessionState):
    """``inspect(kind="reference")`` finds each rule by its id, under the tool
    that reports it, with its remedy in full in its summary, and its call is
    the check, never a suppress."""
    for rule, tool in (
        ("meas-ngspice-batch", "run_experiments"),
        ("unresolved_symbol", "verify_circuit"),
    ):
        reply = await dispatched(
            state_no_sim, "inspect", queries=[{"kind": "reference", "query": rule}]
        )
        (result,) = reply["results"]
        entry = result["data"]["matches"][0]
        assert (entry["tool"], entry["family"], entry["name"]) == (tool, "rule", rule)
        assert entry["summary"].endswith(_TEXT[rule])
        assert "suppress" not in entry["call"]


@pytest.mark.parametrize(
    "query",
    ["save signals", "meas", "lib section", "include", "step sweep", "temperature sweep", "wire"],
)
def test_a_question_in_words_finds_the_tools_and_no_rule(query: str):
    """A rule is found by its id alone: words it shares with a question do not
    put it among the tools' entries."""
    from ltspice_mcp.tools.reference_index import search_branches

    matches, _ = search_branches(query, limit=5)
    assert matches
    assert [entry.name for entry in matches if entry.family == "rule"] == []


#: The rules of the checks that read a deck rather than a sheet, which have no
#: table of their own: what ``verify_circuit`` and a run's circuit checks report
#: beside the lint and sheet rules.
DECK_CHECK_RULES = (
    "byte_order_mark",
    "dangling_node",
    "directive_syntax",
    "floating_net",
    "subcircuit_not_read",
    "undefined_reference",
    "value_suffix_micro_sign",
)


def test_every_rule_has_one_reference_entry():
    from ltspice_mcp.lib import lint_rules, sheet_findings
    from ltspice_mcp.tools.reference_index import build_index

    named = [entry.name for entry in build_index() if entry.family == "rule"]
    assert sorted(named) == sorted(
        [*lint_rules.RULES_BY_ID, *sheet_findings.RULES, *DECK_CHECK_RULES]
    )


# ---------------------------------------------------------------------------
# The cancel call beside a running job's circuit-check findings
# ---------------------------------------------------------------------------


@pytest.fixture
def ldo_open_held(config: ServerConfig, project_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """A session whose stand-in simulator holds every run until released,
    and ldo_open.asc, a sheet with an open pin."""
    held: list = []
    fake_simulator(monkeypatch, delay_s=None, held=held)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )
    install_fixed_exporter(state, _LDO_OPEN_STAND_IN)
    return state, _sheet(project_dir), held


async def _cancel(state: SessionState, receipt: dict[str, Any]) -> None:
    """Cancel a job held running, so the test leaves none behind."""
    await dispatched(
        state,
        "jobs",
        action="cancel",
        job_id=receipt["job_id"],
        control_token=receipt["control_token"],
    )


def _cancel_call(job_id: str, token: str) -> str:
    return f'jobs(action="cancel", job_id="{job_id}", control_token="{token}")'


async def test_a_running_jobs_receipt_with_findings_names_the_cancel_call_that_cancels_it(
    ldo_open_held,
):
    """The run goes on with the open pin; its receipt names the cancel call
    once, with its own token, and the call as written cancels the job. A
    wait and a status of the job do not repeat it, and a replay does."""
    state, sheet, _held = ldo_open_held
    circuits = [{"path": str(sheet), "id": "ldo_open"}]
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id="open-pin",
        circuits=circuits,
        execution={"wait_s": 0},
    )
    try:
        assert receipt["status"] not in {"completed", "failed", "cancelled"}
        assert receipt["circuit_checks"]["findings"]
        call = _cancel_call(receipt["job_id"], receipt["control_token"])
        assert receipt["hint"].count(call) == 1
        assert receipt["hint"].count('action="cancel"') == 1
        assert calls_refused(call) == []

        replay = await dispatched(
            state,
            "run_experiments",
            request_id="open-pin",
            circuits=circuits,
            execution={"wait_s": 0},
        )
        assert replay["hint"].count(call) == 1
        for action in ("wait", "status"):
            extra = {"wait_s": 0} if action == "wait" else {}
            reply = await dispatched(state, "jobs", action=action, job_id=receipt["job_id"], **extra)
            assert 'action="cancel"' not in reply["hint"]

        (written,) = [c for c in calls_named(receipt["hint"]) if 'action="cancel"' in c]
        cancelled = await dispatched(
            state, "jobs", **_arguments(written[len("jobs(") : -1]).arguments
        )
        assert not cancelled.get("error"), cancelled
        status = await dispatched(state, "jobs", action="status", job_id=receipt["job_id"])
        assert status["status"] == "cancelled"
    finally:
        now_status = await dispatched(state, "jobs", action="status", job_id=receipt["job_id"])
        if now_status["status"] != "cancelled":
            await _cancel(state, receipt)


async def test_a_finished_jobs_receipt_with_findings_names_no_cancel_call(
    config: ServerConfig, project_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_simulator(monkeypatch)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )
    install_fixed_exporter(state, _LDO_OPEN_STAND_IN)
    sheet = _sheet(project_dir)
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id="open-pin-done",
        circuits=[{"path": str(sheet), "id": "ldo_open"}],
        execution={"wait_s": LIVENESS_S},
    )
    assert receipt["status"] == "completed"
    assert receipt["circuit_checks"]["findings"]
    assert 'action="cancel"' not in receipt["hint"]
    # A job of a resume keeps its token once it has ended, for the next
    # resume: its receipt carries the token and still names no cancel call.
    snapshot = snapshot_receipt(state.all_jobs[receipt["job_id"]], state, control_token="tok")
    lineage = {"root_job_id": "exp_root", "parent_job_id": "exp_root", "attempt_index": 1}
    resumed = render_receipt_snapshot(dataclasses.replace(snapshot, lineage=lineage))
    assert resumed["control_token"] == "tok"
    assert 'action="cancel"' not in resumed["hint"]


async def test_a_running_jobs_receipt_without_findings_names_no_cancel_call(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    held: list = []
    fake_simulator(monkeypatch, delay_s=None, held=held)
    state = _ltspice_state(config)
    deck = work_dir / "clean.cir"
    deck.write_text("* clean\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n", encoding="utf-8")
    receipt = await _run(state, deck, "clean-running", execution={"wait_s": 0})
    try:
        assert receipt["status"] not in {"completed", "failed", "cancelled"}
        assert not receipt.get("circuit_checks", {}).get("findings")
        assert 'action="cancel"' not in receipt["hint"]
    finally:
        await _cancel(state, receipt)


async def test_the_python_api_receipt_of_a_running_job_names_the_same_cancel_call(
    ldo_open_held,
):
    state, sheet, _held = ldo_open_held
    receipt = await asyncio.to_thread(
        SyncApi(state).run_experiments,
        wait=False,
        request_id="open-pin-api",
        circuits=[{"path": str(sheet), "id": "ldo_open"}],
    )
    try:
        assert receipt["circuit_checks"]["findings"]
        call = _cancel_call(receipt["job_id"], receipt["control_token"])
        assert receipt["hint"].count(call) == 1
        assert "api.jobs(" not in receipt["hint"]
    finally:
        await _cancel(state, receipt)


async def test_a_receipt_whose_build_failed_names_the_cancel_call_with_its_token(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The last-resort receipt holds the job's token, and its cancel call
    names it, as the receipt's own field does."""
    from ltspice_mcp.tools import experiments as experiments_mod

    fake_simulator(monkeypatch)

    def exploding(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("payload exploded")

    monkeypatch.setattr(experiments_mod, "render_receipt_snapshot", exploding)
    deck = work_dir / "boom.cir"
    deck.write_text("* boom\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n", encoding="utf-8")
    reply = await dispatched(
        state_with_sim,
        "run_experiments",
        request_id="boom",
        circuits=[{"path": str(deck), "id": "boom"}],
    )
    assert reply["error"]["commit_state"] == "committed"
    assert reply["hint"].count(_cancel_call(reply["job_id"], reply["control_token"])) == 1


def test_a_detached_jobs_note_leaves_out_the_cancel_call_its_hint_already_names(tmp_path: Path):
    """The Python API's note on a job a detached process owns names the call
    that stops it, unless the receipt's hint already names that call for the
    job's findings: the reply names it once."""
    from ltspice_mcp.api._methods import _note_detached_owner
    from ltspice_mcp.lib.continuation import cancel_call

    def noted(hint: str) -> dict[str, Any]:
        receipt = {
            "job_id": "exp_d",
            "status": "running",
            "control_token": "tok",
            "hint": hint,
            "observations": [],
        }
        return _note_detached_owner(receipt, owner_pid=7, log_file=tmp_path / "owner.log")

    with_findings = noted(f"Running. The run goes on; {cancel_call('exp_d', 'tok')} stops it.")
    without = noted("Running.")
    for reply in (with_findings, without):
        (note,) = reply["observations"]
        text = f"{reply['hint']} {note['detail']}"
        assert text.count('action="cancel"') == 1, text
