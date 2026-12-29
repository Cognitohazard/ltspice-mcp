"""Tests for verify_circuit — the non-mutating AUTHOR gate over any circuit file.

Covers check-subset selection and netlist-vs-.asc applicability, both compare
modes (equivalence via the connectivity graph, structural_diff via the shipped
diff internals) over identical / reordered / value-changed / topology-changed
pairs, the ID-28 safe_path include gate (an escaping in-deck include denied and
never read, proved with a canary outside the roots), the render policy (SVG,
PNG-present, and PNG forced-absent), the sidecar export (in-place .net + diff
against the prior), .sp dispatch, findings at+subject completeness, and the
quality checks firing on label-island and text-overlap fixtures while staying
silent on a clean sheet.

Every response in this module is validated against verify_circuit's own declared
output_schema *closed* — additionalProperties:false injected into every object
that declares properties — so a key the handler emits but the schema never
declared fails here. The plain schema cannot catch that: JSON Schema admits
undeclared keys by default, which is how ``comparison`` came to spread sixteen
undeclared keys past both the suite and the session-wide conformance hook.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import typing
from pathlib import Path
from types import NoneType
from typing import Any, get_args

import jsonschema
import pytest
from pydantic import ValidationError
from spicelib.simulators.xyce_simulator import XyceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import compact_validation_error
from ltspice_mcp.lib import circuit_checks, raster
from ltspice_mcp.lib.circuit_checks import SheetCheck
from ltspice_mcp.lib.lint_rules import MEAS_ANGLE_REASON, UNNAMED_EXPORT_WRITER, lint_deck
from ltspice_mcp.lib.schematic_scene import Scene
from ltspice_mcp.lib.sheet_findings import Finding, SheetView
from ltspice_mcp.lib.store import RENDER_RETENTION_S, Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import verify as vc
from ltspice_mcp.tools._base import CompareSpec, RenderPolicy
from ltspice_mcp.tools.schematic_edit import EditSchematicInput
from ltspice_mcp.tools.verify import (
    STRUCTURAL_DELTA_PROPS,
    VerifyCircuitInput,
    evaluate_verify_circuit,
    handle_verify_circuit,
)
from tests import _fake_netlister as fake_netlister
from tests.conftest import FIXTURES_DIR, SyncApi, dispatch, needs_raster


class FakeSim:
    """Stub LTspice class; the real exporter is monkeypatched per test."""

    spice_exe: typing.ClassVar[list[str]] = ["/fake/LTspice.exe"]


def _model_of(input_model: type[Any], field: str) -> type:
    """The model class behind an ``X | None`` field annotation."""
    annotation = input_model.model_fields[field].annotation
    return next(
        arg for arg in get_args(annotation) if isinstance(arg, type) and arg is not NoneType
    )


def _closed(node: Any) -> Any:
    """The schema with additionalProperties:false wherever it declares properties.

    An object with no ``properties`` (a finding's free-form ``evidence``) is left
    open, because it genuinely carries caller-defined keys.
    """
    if isinstance(node, dict):
        closed = {key: _closed(value) for key, value in node.items()}
        if isinstance(node.get("properties"), dict):
            closed["additionalProperties"] = False
        return closed
    if isinstance(node, list):
        return [_closed(item) for item in node]
    return node


_CLOSED_OUTPUT_SCHEMA = _closed(vc._OUTPUT_SCHEMA)


def _assert_schema(result) -> dict:
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(_CLOSED_OUTPUT_SCHEMA).validate(data)
    return data


#: Comparison controls this file writes as loose keywords, packed into the one
#: ``compare`` object the tool takes. What the argument models accept is
#: TestRenderAndCompareArguments below; here the comparison BEHAVIOUR is, so
#: the call sites stay readable.
_COMPARE_KEYS = {"reference": "reference", "compare_mode": "mode", "anchors": "anchors"}


async def _run(state: SessionState, **kw) -> dict:
    compare = {key: kw.pop(flat) for flat, key in _COMPARE_KEYS.items() if flat in kw}
    if compare:
        kw["compare"] = compare
    result = await handle_verify_circuit(VerifyCircuitInput.model_validate(kw), state)
    return _assert_schema(result)


def _with_ltspice(config: ServerConfig) -> SessionState:
    return SessionState.create(config, available={"ltspice": FakeSim})


# ---------------------------------------------------------------------------
# Test decks
# ---------------------------------------------------------------------------

_BASE = "* divider\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\n.end\n"
_REORDERED = "* divider\nR2 out 0 2k\nR1 in out 1k\nV1 in 0 5\n.end\n"
_VALUE_CHANGED = "* divider\nV1 in 0 5\nR1 in out 4k7\nR2 out 0 2k\n.end\n"
# Same component set and values, different wiring: R2 now sits across in-0
# instead of out-0. Isomorphism breaks (structural), but the component/value
# signatures are unchanged (a node-blind diff cannot see it).
_TOPOLOGY_CHANGED = "* divider\nV1 in 0 5\nR1 in out 1k\nR2 in 0 2k\n.end\n"

_RES_ASC = (
    "Version 4.1\nSHEET 1 880 680\nSYMBOL res 400 300 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
)


def _write(work_dir: Path, name: str, text: str) -> Path:
    p = work_dir / name
    p.write_text(text, encoding="utf-8", newline="\n")
    return p


# ---------------------------------------------------------------------------
# Check-subset selection + applicability
# ---------------------------------------------------------------------------


async def test_netlist_default_runs_the_text_deck_checks(state_no_sim, work_dir):
    deck = _write(work_dir, "d.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck))
    assert data["kind"] == "netlist"
    assert data["checks_run"] == ["syntax", "quality"]
    skipped = {s["check"]: s["reason"] for s in data["checks_skipped"]}
    for check in ("symbols", "export", "layout"):
        assert "not applicable to a netlist file" in skipped[check]
    assert "no reference supplied" in skipped["compare"]


async def test_netlist_rejects_asc_only_check(state_no_sim, work_dir):
    deck = _write(work_dir, "d.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck), checks=["symbols"])
    assert "checks_run" not in data
    reasons = {s["check"]: s["reason"] for s in data["checks_skipped"]}
    assert "not applicable to a netlist file" in reasons["symbols"]


async def test_asc_default_without_ltspice(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "s.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc))
    assert data["kind"] == "asc"
    assert set(data["checks_run"]) == {"symbols", "layout", "quality"}
    reasons = {s["check"]: s["reason"] for s in data["checks_skipped"]}
    assert "LTspice not detected" in reasons["export"]


async def test_asc_rejects_syntax_check(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "s.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["syntax"])
    reasons = {s["check"]: s["reason"] for s in data["checks_skipped"]}
    assert "not applicable to a .asc file" in reasons["syntax"]
    assert "checks_run" not in data


#: A reference the comparison would read, so a skipped compare is skipped for
#: want of LTspice and not for want of a reference.
_REFERENCE = {"reference": "* ref\nR1 a 0 1k\n.end\n"}

#: (file kind, arguments besides the path, the outcome, the checks asked for
#: that did not run). The first group asks for a check this session cannot
#: run: the outcome is ``failed`` when nothing the caller asked for came back,
#: and ``partial`` when something did, and the hint names each such check with
#: its reason. Comparing a sheet asks for the export it reads, so both are
#: named. The second group leaves out only checks the caller did not ask for,
#: so the outcome stays ``complete``.
_REQUESTED_CHECK_CASES = [
    pytest.param("asc", {"checks": ["export"]}, "failed", ["export"], id="asc-export-alone"),
    pytest.param(
        "asc",
        {"checks": ["layout", "export"]},
        "partial",
        ["export"],
        id="asc-export-beside-layout",
    ),
    pytest.param(
        "asc",
        {"checks": ["export"], "render": {"format": "svg"}},
        "partial",
        ["export"],
        id="asc-export-beside-a-render",
    ),
    pytest.param(
        "asc",
        {"compare": _REFERENCE},
        "partial",
        ["export", "compare"],
        id="asc-compare-by-reference",
    ),
    pytest.param(
        "asc",
        {"checks": ["compare"], "compare": _REFERENCE},
        "failed",
        ["export", "compare"],
        id="asc-compare-alone",
    ),
    pytest.param(
        "netlist", {"checks": ["symbols"]}, "failed", ["symbols"], id="netlist-sheet-check-alone"
    ),
    pytest.param(
        "netlist",
        {"checks": ["syntax", "export"]},
        "partial",
        ["export"],
        id="netlist-sheet-check-beside",
    ),
    pytest.param(
        "netlist",
        {"checks": ["compare"]},
        "failed",
        ["compare"],
        id="netlist-compare-no-reference",
    ),
    pytest.param("asc", {}, "complete", [], id="asc-default-list"),
    pytest.param("netlist", {}, "complete", [], id="netlist-default-list"),
    pytest.param(
        "asc",
        {"checks": ["layout"], "compare": _REFERENCE},
        "complete",
        [],
        id="asc-compare-left-out-of-checks",
    ),
    pytest.param(
        "asc",
        {"render": {"mode": "only", "format": "svg"}, "compare": _REFERENCE},
        "complete",
        [],
        id="asc-render-only",
    ),
]


def _requested_check_path(work_dir: Path, kind: str) -> Path:
    """A file every check that runs on finds clean, so only a check that did
    not run can move the outcome off ``complete``."""
    if kind == "asc":
        return _write(work_dir, "clean.asc", _CLEAN_ASC)
    return _write(work_dir, "clean.cir", _BASE)


def _assert_requested_check_outcome(data: dict, expected: str, not_run: list[str]) -> None:
    assert "findings" not in data, data
    assert "failures" not in data, data
    assert data["outcome"] == expected, data
    reasons = {row["check"]: row["reason"] for row in data.get("checks_skipped", ())}
    for check in not_run:
        assert f"{check} ({reasons[check]})" in data["hint"], data["hint"]
    if not not_run:
        assert data["hint"].startswith("No finding in the checks that ran."), data["hint"]


class TestARequestedCheckThatDidNotRunIsAShortfall:
    """Design principle "Every check reports what's not covered" (``docs/DESIGN.md``): a verdict that reads
    as complete while it covered only part of the circuit is worse than no
    verdict. A check asked for by name in ``checks``, or the comparison asked
    for by supplying ``compare``, that could not run keeps the outcome off
    ``complete``; a check left out because it was not asked for, does not apply
    under the default list, or gave way to ``render.mode='only'`` does not.

    Through both doors that answer it: the server's dispatch, and the Python
    API, which returns the evaluation's own payload. The session has no LTspice,
    so ``export`` cannot run, and neither can a compare of a sheet."""

    @pytest.mark.parametrize(("kind", "arguments", "expected", "not_run"), _REQUESTED_CHECK_CASES)
    async def test_through_the_server(
        self, state_no_sim, work_dir, asc_symbols, kind, arguments, expected, not_run
    ):
        path = _requested_check_path(work_dir, kind)
        result = await dispatch(state_no_sim, "verify_circuit", {"path": str(path), **arguments})
        data = _assert_schema(result)
        # Nothing the caller sent was refused: each check says why it did not
        # run, so the call itself is not an error.
        assert not result.is_error
        _assert_requested_check_outcome(data, expected, not_run)

    @pytest.mark.parametrize(("kind", "arguments", "expected", "not_run"), _REQUESTED_CHECK_CASES)
    def test_through_the_python_api(
        self, state_no_sim, work_dir, asc_symbols, kind, arguments, expected, not_run
    ):
        path = _requested_check_path(work_dir, kind)
        data = SyncApi(state_no_sim).verify_circuit(path=str(path), **arguments)
        _assert_requested_check_outcome(data, expected, not_run)


@pytest.mark.parametrize("suffix", [".sp", ".spice"])
async def test_netlist_suffix_dispatch(state_no_sim, work_dir, suffix):
    """``.spice`` is the extension xschem and the sky130 testbenches write."""
    deck = _write(work_dir, f"d{suffix}", _BASE)
    data = await _run(state_no_sim, path=str(deck))
    assert data["kind"] == "netlist"
    assert "syntax" in data["checks_run"]
    assert data["outcome"] == "complete"


async def test_a_path_through_a_parent_segment_inside_the_sandbox_is_checked(
    state_no_sim, work_dir
):
    deck = _write(work_dir, "d.cir", _BASE)
    (work_dir / "sub").mkdir()
    data = await _run(state_no_sim, path="sub/../d.cir")
    assert data["kind"] == "netlist"
    assert Path(data["path"]) == deck.resolve()
    assert data["outcome"] == "complete"


async def test_unsupported_kind_is_error(state_no_sim, work_dir):
    bad = _write(work_dir, "notes.txt", "hello")
    result = await handle_verify_circuit(VerifyCircuitInput(path=str(bad)), state_no_sim)
    data = _assert_schema(result)
    assert result.is_error is True
    assert data["outcome"] == "failed"


async def test_path_denied_is_error(state_no_sim):
    result = await handle_verify_circuit(VerifyCircuitInput(path="/etc/passwd"), state_no_sim)
    data = _assert_schema(result)
    assert result.is_error is True
    assert data["findings"][0]["rule_id"] == "path_denied"


# ---------------------------------------------------------------------------
# syntax findings
# ---------------------------------------------------------------------------


async def test_syntax_finding_shape(state_no_sim, work_dir):
    # R with only one node is an element-arity fault the validator catches.
    deck = _write(work_dir, "bad.cir", "* bad\nR1 a 1k\n.end\n")
    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])
    assert data["outcome"] == "partial"
    assert data["findings"], "a one-node resistor should yield an arity finding"
    for f in data["findings"]:
        assert f["at"]["file"] == str(deck)
        assert f["subject"]
        assert f["severity"] == "error"


@pytest.mark.parametrize("codec", ["utf-8", "cp1252"])
async def test_micro_signs_are_one_observation_per_file_when_no_misreading_reader_is_known(
    state_no_sim, work_dir, codec
):
    """A µ is micro to a reader that decodes the file in the encoding it was
    written in, which LTspice 24 and later do for the UTF-8 they write. With no
    LTspice XVII known to the session, a deck full of them is one fact about the
    file, with the count and lines, and the outcome stays complete."""
    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nR1 in out 1k\nC1 out 0 23µ\nC2 out 0 4.7µF\n.end\n".encode(codec))

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "observation"
    assert finding["at"] == {"file": str(deck), "line": 3}
    assert finding["subject"] == "rc.net"
    evidence = finding["evidence"]
    assert evidence["count"] == 2
    assert evidence["lines"] == [3, 4]
    assert evidence["tokens"] == ["23µ", "4.7µF"]
    assert evidence["encoding"] == codec
    assert "'u' is micro in every encoding" in evidence["reason"]
    assert data["outcome"] == "complete"


class FakeXVII(FakeSim):
    """An LTspice XVII install: the executable name is the build's identity.

    The program does not exist, so its name is all that can show the build. At
    a path LTspice XVII installs to, it exists on some machines, and then its
    version resource shows the build and is part of the evidence a reply names.
    """

    spice_exe: typing.ClassVar[list[str]] = ["C:\\fake\\LTC\\LTspiceXVII\\XVIIx64.exe"]


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig"])
async def test_micro_sign_is_a_warning_per_value_when_the_sessions_ltspice_is_xvii(
    config, work_dir, codec
):
    """LTspice XVII decodes a UTF-8 deck as cp1252, so a µ reaches it as two
    other characters and the value runs without its scale (deck/micro_utf8,
    deck/micro_utf8_bom)."""
    state = SessionState.create(config, available={"ltspice": FakeXVII})
    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nR1 in out 1k\nC1 out 0 23µ\n.end\n".encode(codec))

    data = await _run(state, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "warning"
    assert finding["at"] == {"file": str(deck), "line": 3}
    assert finding["subject"] == "23µ"
    assert finding["evidence"]["ascii_spelling"] == "23u"
    assert finding["evidence"]["suffix"] == "U+00B5"
    assert finding["evidence"]["reader"] == FakeXVII.spice_exe[0]
    assert finding["evidence"]["card"] == "C1 out 0 23µ"
    (read,) = finding["evidence"]["read_otherwise"]
    assert (read["build"], read["build_reads"], read["build_number"]) == (
        "LTspice XVII",
        "23Âµ",
        23.0,
    )
    assert data["outcome"] == "partial"


async def test_a_utf16_micro_sign_read_by_xvii_stays_an_observation(config, work_dir):
    """LTspice XVII reads a µ stored as UTF-16, with a mark or without, as
    micro (deck/micro_utf16le_bom, deck/micro_utf16le): nothing is misread."""
    state = SessionState.create(config, available={"ltspice": FakeXVII})
    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nR1 in out 1k\nC1 out 0 23µ\n.end\n".encode("utf-16"))

    data = await _run(state, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "observation"
    assert "Every recorded LTspice build reads them as micro" in finding["evidence"]["reason"]
    assert data["outcome"] == "complete"


async def test_a_cp1252_micro_sign_read_by_xvii_stays_an_observation(config, work_dir):
    """In cp1252 a µ is the one byte XVII reads as micro: nothing is misread."""
    state = SessionState.create(config, available={"ltspice": FakeXVII})
    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nC1 out 0 23µ\n.end\n".encode("cp1252"))

    data = await _run(state, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "observation"
    assert data["outcome"] == "complete"


async def test_an_xvii_export_stored_as_utf8_warns(state_no_sim, work_dir):
    """An export that opens with its sheet's path and names no generator is
    how XVII writes one, so XVII is the reader it was written for."""
    deck = work_dir / "rc.net"
    deck.write_bytes("* C:\\work\\rc.asc\r\nC1 out 0 23µ\r\n.end\r\n".encode())

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "warning"
    assert finding["evidence"]["reader"] == UNNAMED_EXPORT_WRITER


async def test_a_build_an_xvii_run_reported_is_a_known_reader(config, work_dir):
    """An executable not named like XVII is still known to be one once a run on
    it reported that build in its own output, as capabilities reports it."""
    from ltspice_mcp.lib.experiment_types import Completeness, ExperimentCase, ExperimentJob
    from ltspice_mcp.lib.simulator_build import SimulatorExecutable, executable_path
    from ltspice_mcp.lib.store import Store

    class Renamed(FakeSim):
        spice_exe: typing.ClassVar[list[str]] = [str(work_dir / "tools" / "ltspice.exe")]

    # Recorded as the server records it, in the platform's own spelling.
    program = executable_path(Renamed)
    assert program is not None
    state = SessionState.create(config, available={"ltspice": Renamed})
    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nC1 out 0 23µ\n.end\n".encode())
    state.add_experiment_job(
        ExperimentJob(
            job_id="exp_xvii_0001",
            request_id="xvii",
            fingerprint="f" * 64,
            canonicalizer_version=1,
            control_token="token",
            store_path=Store(work_dir).job_record("exp_xvii_0001"),
            cases=[
                ExperimentCase(
                    case_id="case_0000",
                    run_index=0,
                    circuit="rc",
                    circuit_path=deck,
                    staged_deck=deck,
                    deck_sha256="deck-sha",
                    simulator_version="Linear Technology Corporation LTspice XVII",
                )
            ],
            sources=[],
            simulator="Renamed",
            completeness=Completeness(declared=1, expanded=1),
            simulator_executable=SimulatorExecutable(
                path=program, sha256=None, bytes=None, modified=None
            ),
        ),
        already_persisted=True,
    )

    data = await _run(state, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "warning"
    assert finding["evidence"]["reader"] == (
        f"Linear Technology Corporation LTspice XVII ({program})"
    )


async def test_micro_sign_warnings_past_the_reply_target_are_cut_like_every_finding(
    config, work_dir
):
    """60 values spelled with µ are over the reply target: the reply holds the
    findings that fit and an entry counting the rest."""
    state = SessionState.create(config, available={"ltspice": FakeXVII})
    cards = "".join(f"C{i} n{i} 0 {i + 1}µ\n" for i in range(60))
    deck = work_dir / "many.net"
    deck.write_bytes(f"* many\n{cards}.end\n".encode())

    data = await _run(state, path=str(deck), checks=["syntax"])

    shown = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert 1 <= len(shown) == data["cut"]["/findings"]["returned"] < 60
    omitted = data["findings_omitted"]["value_suffix_micro_sign"]
    assert (omitted["omitted"], omitted["total"]) == (60 - len(shown), 60)
    # The hint counts what the check found, not the cut list it shows.
    assert "60 warning(s): value_suffix_micro_sign" in data["hint"]


async def test_syntax_flags_greek_mu_like_the_micro_sign(state_no_sim, work_dir):
    deck = work_dir / "rc.cir"
    deck.write_bytes("* rc\n.param tau=10μs\n.end\n".encode())

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["evidence"]["tokens"] == ["10μs"]
    assert finding["evidence"]["lines"] == [2]


async def test_syntax_blocks_a_mis_decoded_micro_suffix(state_no_sim, work_dir):
    # UTF-8 on purpose: written in the platform default, cp1252 on Windows,
    # 'Âµ' becomes C2 B5 and reads back as a genuine UTF-8 micro sign.
    deck = work_dir / "rc.cir"
    deck.write_bytes("* rc\nR1 in out 1k\nC1 out 0 23Âµ\n.end\n".encode())

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_mojibake"]
    assert finding["severity"] == "error"
    assert finding["evidence"]["reads_as"] == "23"
    assert finding["evidence"]["likely_intended"] == "23u"


async def test_syntax_warns_on_a_symbol_after_a_number(state_no_sim, work_dir):
    """'10Ω' runs as 10, which is what it says; only a mis-decoded character
    is an error, because that is where a scale can have been lost."""
    deck = work_dir / "rc.cir"
    deck.write_bytes("* rc\nV1 in 0 1\nR1 in 0 10Ω\n.temp 25°C\n.end\n".encode())

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    assert [(f["rule_id"], f["severity"]) for f in data["findings"]] == [
        ("value_suffix_nonascii", "warning"),
        ("value_suffix_nonascii", "warning"),
    ]


async def test_syntax_reports_each_arity_issue_at_its_own_severity(state_no_sim, work_dir):
    """A spaced expression runs; the validator calls it a warning, and so does
    the syntax check, beside a one-node resistor that stays an error."""
    deck = _write(work_dir, "b.cir", "* b\nV1 a 0 1\nB1 c 0 V = V(a) + 1\nR1 c 1k\n.end\n")

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    assert sorted(
        (f["subject"].split()[0], f["severity"])
        for f in data["findings"]
        if f["rule_id"] == "element_arity"
    ) == [("B1", "warning"), ("R1", "error")]


_SIMULATOR_SPECIFIC = (
    "* rules that depend on the simulator\n"
    "V1 in 0 AC 1\n"
    "C1 in out C=1n\n"
    "R1 out 0 1k\n"
    ".tran 0 1m\n"
    ".meas ac g FIND vdb(out) AT=1k\n"
    ".meas tran p PARAM atan2(1,1)\n"
    ".end\n"
)


async def test_syntax_checks_against_an_ngspice_default(config, work_dir):
    """An ngspice session is told about ngspice faults (a zero .tran step) and
    not about LTspice ones (vdb() in .meas, C= as the value, trig in .meas)."""
    from spicelib.simulators.ngspice_simulator import NGspiceSimulator

    state = SessionState.create(config, available={"ngspice": NGspiceSimulator})
    deck = _write(work_dir, "sim.cir", _SIMULATOR_SPECIFIC)

    data = await _run(state, path=str(deck), checks=["syntax"])

    assert [f["subject"] for f in data["findings"]] == [".tran 0 1m"]


async def test_syntax_checks_against_an_ltspice_default(state_no_sim, work_dir):
    deck = _write(work_dir, "sim.cir", _SIMULATOR_SPECIFIC)

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    assert sorted(f["subject"] for f in data["findings"]) == [
        ".meas ac g FIND vdb(out) AT=1k",
        "C1 in out C=1n",
        "p",
    ]


#: An AC deck to measure, between its title and its ``.end``.
_AC_CIRCUIT = "V1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1n\n.ac dec 10 1 1meg\n"
_REFUSED = ".meas ac g FIND vdb(out) AT 1k\n"

#: Where a directive the checks refuse can sit, and the line its card starts
#: on when the simulator reads it: one line, continued on a ``+`` line past a
#: comment (joined, as both LTspice builds join ``deck/continuation``), as the
#: title or after ``.end`` (neither read: ``deck/title_*``, ``deck/after_end``).
_REFUSED_DIRECTIVE_PLACES = [
    pytest.param("* t\n" + _AC_CIRCUIT + _REFUSED + ".end\n", [6], id="one-line"),
    pytest.param(
        "* t\n" + _AC_CIRCUIT + ".meas ac g\n+ FIND vdb(out) AT 1k\n.end\n",
        [6],
        id="continued-function",
    ),
    pytest.param(
        "* t\n" + _AC_CIRCUIT + ".meas ac\n* the name\n+ k FIND mag(V(out)) AT 1k\n.end\n",
        [6],
        id="continued-name",
    ),
    pytest.param(_REFUSED + _AC_CIRCUIT + ".end\n", [], id="title"),
    pytest.param("* t\n" + _AC_CIRCUIT + ".end\n" + _REFUSED, [], id="after-end"),
]


@pytest.mark.parametrize(("text", "lines"), _REFUSED_DIRECTIVE_PLACES)
async def test_syntax_and_the_linter_refuse_the_same_directive_cards(
    state_no_sim, work_dir, text: str, lines: list[int]
):
    deck = _write(work_dir, "meas.cir", text)
    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])
    verified = [
        f["at"]["line"] for f in data.get("findings", []) if f["rule_id"] == "directive_syntax"
    ]
    linted = [
        f["at"]["line"]
        for f in lint_deck(text, deck, "ltspice", "LTspice")
        if f["rule_id"] in {"meas-function-ltspice", "meas-name-ltspice"}
    ]
    assert verified == linted == lines


async def test_syntax_reads_a_continued_tran_as_one_card(config, work_dir):
    """ngspice refuses a zero ``.tran`` step wherever the card puts it."""
    from spicelib.simulators.ngspice_simulator import NGspiceSimulator

    state = SessionState.create(config, available={"ngspice": NGspiceSimulator})
    deck = _write(work_dir, "tran.cir", "* t\nV1 a 0 1\nR1 a 0 1k\n.tran\n+ 0 1m\n.end\n")

    data = await _run(state, path=str(deck), checks=["syntax"])

    assert [(f["rule_id"], f["at"]["line"]) for f in data["findings"]] == [("directive_syntax", 4)]


_TRIG_MEAS = (
    "* phase of the fundamental\n"
    "V1 out 0 SIN(0 1 1k)\n"
    ".meas tran a INTEG V(out)*cos(2*pi*1k*time)\n"
    ".meas tran p PARAM atan2(a,1)*180/pi\n"
    ".meas tran peak MAX V(out)\n"
    ".tran 2m\n"
    ".end\n"
)


async def test_syntax_flags_trig_in_a_measurement_on_ltspice(state_no_sim, work_dir):
    """LTspice reads a trig function's angle in a .meas in degrees, where a B
    source reads it in radians; the check says so in the linter's words."""
    deck = _write(work_dir, "trig.cir", _TRIG_MEAS)

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    found = [f for f in data.get("findings", []) if f["rule_id"] == "meas_trig_degrees"]
    assert [(f["subject"], f["at"]["line"], f["evidence"]["functions"]) for f in found] == [
        ("a", 3, ["cos"]),
        ("p", 4, ["atan2"]),
    ]
    assert {f["severity"] for f in found} == {"error"}
    # The linter's text is the rule's remedy, said once in the hint.
    assert all("reason" not in f["evidence"] for f in found)
    assert data["hint"].count(f"meas-trig-degrees: {MEAS_ANGLE_REASON}") == 1
    # verify_circuit has no suppress: the remedy names run_experiments' own.
    assert 'run_experiments\' suppress: ["meas-trig-degrees"]' in MEAS_ANGLE_REASON
    assert "left at its default (off)" in MEAS_ANGLE_REASON


def _export_writing_a_micro_sign(_cls, asc_path, timeout=0):
    """LTspice 24 and later's export: UTF-8, a value's micro suffix as C2 B5."""
    net = Path(asc_path).with_suffix(".net")
    net.write_bytes(
        "* rc.asc\n* Generated by LTspice 24.1.9 for Windows.\nC1 out 0 23µ\n.end\n".encode()
    )
    return net


async def test_an_exports_own_micro_signs_are_not_reported(
    config, work_dir, asc_symbols, monkeypatch
):
    """Both builds write a part's u suffix as a micro sign in the export
    whatever the sheet spells, and the build that wrote it reads it as micro,
    so the sheet's every export check reported a fact the sheet could not
    change. With no reader that misreads it, nothing is reported, and the
    schematic is left exactly as it was."""
    monkeypatch.setattr(vc, "_create_netlist", _export_writing_a_micro_sign)
    state = _with_ltspice(config)
    asc = work_dir / "rc.asc"
    asc.write_bytes(_RES_ASC.replace("Value 1k", "Value 23u").encode("utf-8"))
    before = asc.read_bytes()

    data = await _run(state, path=str(asc), checks=["export"])

    assert data["export"]["netlist"]
    assert [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"] == []
    assert data["outcome"] == "complete"
    assert asc.read_bytes() == before


async def test_an_exports_micro_signs_warn_when_the_sessions_xvii_misreads_them(
    config, work_dir, asc_symbols, monkeypatch
):
    """The session's LTspice XVII decodes the UTF-8 export as cp1252, so each
    micro sign there runs without its scale: a warning per value."""
    monkeypatch.setattr(vc, "_create_netlist", _export_writing_a_micro_sign)
    state = SessionState.create(config, available={"ltspice": FakeXVII})
    asc = work_dir / "rc.asc"
    asc.write_bytes(_RES_ASC.replace("Value 1k", "Value 23u").encode("utf-8"))

    data = await _run(state, path=str(asc), checks=["export"])

    (finding,) = [f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"]
    assert finding["severity"] == "warning"
    assert finding["at"] == {"file": data["export"]["netlist"], "line": 3}
    assert finding["evidence"]["reader"] == FakeXVII.spice_exe[0]
    assert finding["evidence"]["generated_by"] == "LTspice 24.1.9 for Windows"


async def test_managed_export_leaves_the_schematics_folder_untouched(exporting_state, project_dir):
    """The managed export mode's contract: nothing is written beside the caller's file.

    The staged copy is exported inside the store, but the copy is taken under
    the schematic's cross-process lock, and that lock used to live in a
    ``.ltspice-mcp/locks/`` directory created beside the schematic.
    """
    sheet = _write(project_dir, "amp.asc", fake_netlister.amp_asc())

    data = await _run(exporting_state, path=str(sheet), checks=["export"], export_to="managed")

    assert data["export"]["ok"] is True
    assert data["export"]["destination"] == "managed"
    assert sorted(p.name for p in project_dir.iterdir()) == ["amp.asc"]


async def test_an_exports_relative_include_resolves_beside_the_schematic(
    exporting_state, work_dir, project_dir, tmp_path_factory, monkeypatch
):
    """With the store outside the sandbox, a managed export is still compared whole.

    The export sits in the store's scratch; its ``.include models.inc`` names the
    file beside the schematic, which is inside the sandbox. Resolved against the
    scratch copy instead, the include is refused as a path outside the allowed
    roots and the comparison reports the author's own library as denied.
    """
    monkeypatch.setenv("LTSPICE_MCP_STORE_DIR", str(tmp_path_factory.mktemp("stores")))
    _write(project_dir, "models.inc", ".param rload=10k\n")
    sheet = _write(
        project_dir,
        "amp.asc",
        _RES_ASC.replace("Value 1k", "Value {rload}") + "TEXT 0 0 Left 2 !.include models.inc\n",
    )
    reference = _write(
        project_dir, "ref.net", "* ref\n.include models.inc\nR1 a b {rload}\n.end\n"
    )
    assert not exporting_state.store.root.is_relative_to(work_dir)

    data = await _run(
        exporting_state,
        path=str(sheet),
        checks=["export", "compare"],
        reference=str(reference),
        export_to="managed",
    )

    assert "failures" not in data
    assert [f for f in data.get("findings", []) if f["rule_id"] == "path_denied"] == []
    assert data["comparison"]["equivalent"] is True
    assert sorted(p.name for p in project_dir.iterdir()) == ["amp.asc", "models.inc", "ref.net"]


async def test_lexer_warnings_reach_the_observations(state_no_sim, work_dir):
    """The lexer already reports what it had to guess about — an unclosed
    .SUBCKT, a mismatched .ENDS, a stray continuation. The syntax check lexes
    the deck and then read only its cards, so those notes were computed and
    dropped: the caller was told the deck is clean when the lexer had said the
    subcircuit never closes."""
    deck = _write(
        work_dir,
        "unclosed.cir",
        "* unclosed\n.subckt AMP a b\nR1 a b 1k\nV1 a 0 1\n.end\n",
    )

    data = await _run(state_no_sim, path=str(deck))

    assert any("unclosed .SUBCKT" in note for note in data["observations"]), data["observations"]


async def test_layout_and_quality_hold_the_rules_an_edit_reports_too(
    state_no_sim, work_dir, asc_symbols
):
    """A wire drawn twice and a label on nothing are layout facts; a label
    inside a part and directives stacked on one anchor are quality facts."""
    asc = _write(
        work_dir,
        "untidy.asc",
        "Version 4\nSHEET 1 880 680\n"
        "WIRE 400 0 464 0\nWIRE 464 0 400 0\n"
        "FLAG 700 700 loose\nFLAG 100 300 inside\n"
        "SYMBOL res 100 300 R0\nSYMATTR InstName R1\n"
        "TEXT 16 16 Left 2 !.op\nTEXT 16 16 Left 2 ;again\n",
    )

    layout = await _run(state_no_sim, path=str(asc), checks=["layout"])
    quality = await _run(state_no_sim, path=str(asc), checks=["quality"])

    assert {f["rule_id"] for f in layout["findings"]} == {
        "floating_pin",
        "dangling_label",
        "duplicate_wire",
    }
    assert {f["rule_id"] for f in quality["findings"]} == {
        "label_over_component",
        "stacked_directive",
    }
    assert {f["severity"] for f in layout["findings"] + quality["findings"]} == {"observation"}
    by_rule = {f["rule_id"]: f for f in layout["findings"] + quality["findings"]}
    assert (
        by_rule["duplicate_wire"]["evidence"]["detail"] == "Duplicate wire (2×): (400,0)->(464,0)"
    )
    assert by_rule["label_over_component"]["subject"] == "R1"
    assert by_rule["label_over_component"]["at"]["x"] == 100
    # Each reply lists the rules its check ran and no others, zero included.
    assert layout["rules_run"] == {
        "labels_on_one_point": 0,
        "joined_at_crossing": 0,
        "pin_inside_wire": 0,
        "unjoined_crossing": 0,
        "diagonal_wire": 0,
        "floating_pin": 2,
        "a_device_open_pins": 0,
        "dangling_wire_end": 0,
        "dangling_label": 2,
        "duplicate_wire": 1,
        "symbol_overlap": 0,
        "wire_through_symbol": 0,
        "attribute_text_overlap": 0,
        "sheet_text_overlap": 0,
    }
    assert quality["rules_run"] == {
        "shared_reference": 0,
        "duplicate_parameter": 0,
        "subcircuit_value_slot": 0,
        "label_over_component": 1,
        "text_in_symbol_body": 0,
        "stacked_directive": 1,
        "label_island": 0,
    }


#: A resistor placed R180, its value drawn leftward across the wire beside it
#: and its two pins on nothing; ``{value}`` is replaced with the value.
ACROSS_WIRE_SHEET = (
    "Version 4\nSHEET 1 880 680\n"
    "SYMBOL res 200 200 R180\nSYMATTR InstName R1\nSYMATTR Value {value}\n"
    "WIRE 100 120 100 220\n"
)


async def test_layout_reports_attribute_text_drawn_across_a_wire(
    state_no_sim, work_dir, asc_symbols
):
    """On a part placed R180, LTspice draws a Left window's text leftward from
    its point, here across the wire beside the part: the drawing the layout
    scan used to leave out."""
    asc = _write(work_dir, "crowded.asc", ACROSS_WIRE_SHEET.replace("{value}", "{Rload*2}"))
    layout = await _run(state_no_sim, path=str(asc), checks=["layout"])
    (found,) = [f for f in layout["findings"] if f["rule_id"] == "attribute_text_overlap"]
    assert found["subject"] == "R1"
    assert found["evidence"]["detail"] == (
        "R1's text '{Rload*2}' at (168,168) is drawn across wire (100,120)->(100,220)"
    )
    assert layout["rules_run"]["attribute_text_overlap"] == 1


async def test_layout_reports_attribute_text_under_a_ground_flag(
    state_no_sim, work_dir, asc_symbols
):
    """A ground flag dropped on a part's value hides it as a wire does; the
    layout scan compared the text with wires, parts and text, not grounds."""
    sheet = (
        "Version 4\nSHEET 1 880 680\n"
        "SYMBOL res 200 200 R180\nSYMATTR InstName R1\nSYMATTR Value {Rload*2}\n"
        "FLAG 140 168 0\n"
    )
    asc = _write(work_dir, "grounded.asc", sheet)
    layout = await _run(state_no_sim, path=str(asc), checks=["layout"])
    (found,) = [f for f in layout["findings"] if f["rule_id"] == "attribute_text_overlap"]
    assert found["subject"] == "R1"
    assert found["evidence"]["detail"] == (
        "R1's text '{Rload*2}' at (168,168) is drawn across the ground at (140,168)"
    )


async def test_layout_reads_value2_and_spiceline_text_and_says_what_it_does_not_read(
    state_no_sim, work_dir, asc_symbols
):
    """A Value2 and a SpiceLine shown through windows are drawn by both builds
    (``draw/value2``, ``draw/attribute_windows``), so each is checked: here
    each crosses a wire, which the scan used to pass by. The layout check and
    the render each say what text they do not read."""
    sheet = (
        "Version 4\nSHEET 1 880 680\n"
        "SYMBOL res 200 200 R0\nWINDOW 123 36 76 Left 2\nWINDOW 39 36 132 Left 2\n"
        "SYMATTR InstName R1\nSYMATTR Value 1k\nSYMATTR Value2 tc=1\n"
        "SYMATTR SpiceLine tc=0.01\n"
        "WIRE 256 256 256 296\nWIRE 276 320 276 360\n"
    )
    asc = _write(work_dir, "windows.asc", sheet)
    data = await _run(
        state_no_sim,
        path=str(asc),
        checks=["layout"],
        render={"mode": "with_checks", "format": "svg"},
    )
    assert [
        f["evidence"]["detail"]
        for f in data["findings"]
        if f["rule_id"] == "attribute_text_overlap"
    ] == [
        "R1's text 'tc=0.01' at (236,332) is drawn across wire (276,320)->(276,360)",
        "R1's text 'tc=1' at (236,276) is drawn across wire (256,256)->(256,296)",
    ]
    assert vc.LAYOUT_COVERAGE in data["observations"]
    assert vc.RENDER_COVERAGE in data["observations"]
    # The render draws both texts.
    svg = Path(data["render"]["path"]).read_text(encoding="utf-8")  # noqa: ASYNC240
    assert ">tc=1<" in svg
    assert ">tc=0.01<" in svg


async def test_layout_reports_comments_drawn_over_each_other(state_no_sim, work_dir):
    """A comment drawn across another: before this rule, sheet text was
    compared only with part text, so the overlap was checked by eye."""
    sheet = (
        "Version 4\nSHEET 1 880 680\n"
        "TEXT 100 100 Left 2 ;the loop's crossover target\n"
        "TEXT 160 100 Left 2 ;phase margin at least 45 degrees\n"
    )
    asc = _write(work_dir, "notes.asc", sheet)
    layout = await _run(state_no_sim, path=str(asc), checks=["layout"])
    (found,) = [f for f in layout["findings"] if f["rule_id"] == "sheet_text_overlap"]
    assert found["evidence"]["detail"].startswith("The text ")
    assert layout["rules_run"]["sheet_text_overlap"] == 1


async def test_quality_reports_a_part_giving_a_parameter_twice(
    state_no_sim, work_dir, asc_symbols
):
    """LTspice writes Value, Value2, SpiceLine and SpiceLine2 onto one line
    (recorded: export-attributes), so a key in two of them is given twice."""
    asc = _write(
        work_dir, "twice.asc", _RES_ASC + "SYMATTR Value2 tol=1\nSYMATTR SpiceLine TOL=5 pwr=0.1\n"
    )

    quality = await _run(state_no_sim, path=str(asc), checks=["quality"])

    (twice,) = [f for f in quality["findings"] if f["rule_id"] == "duplicate_parameter"]
    assert twice["subject"] == "R1"
    assert twice["severity"] == "observation"
    assert twice["evidence"]["detail"].startswith(
        "R1 gives tol 2 times: tol=1 in Value2; TOL=5 in SpiceLine."
    )
    assert quality["rules_run"]["duplicate_parameter"] == 1


async def test_the_complete_answer_holds_every_finding_and_a_reply_that_fits_sends_them(
    state_no_sim,
    work_dir,
    monkeypatch,
):
    asc = _write(work_dir, "crowded.asc", "Version 4.1\nSHEET 1 880 680\n")
    found = [
        Finding(
            rule="floating_pin",
            detail=f"floating pin {index}",
            refs=(f"R{index}.1",),
            points=((index * 16, 0),),
        )
        for index in range(32)
    ]

    def crowded_scene(path, _state, *, checks):
        assert list(checks) == ["layout"]
        return SheetCheck(Scene(source=path), SheetView(), found)

    monkeypatch.setattr(vc, "_analyze_scene", crowded_scene)
    args = VerifyCircuitInput(path=str(asc), checks=["layout"])
    neutral = await evaluate_verify_circuit(args, state_no_sim)
    full = [f for f in neutral.data["findings"] if f["rule_id"] == "floating_pin"]
    assert len(full) == 32
    assert "findings_omitted" not in neutral.data
    assert neutral.data["rules_run"]["floating_pin"] == 32

    mcp = await handle_verify_circuit(args, state_no_sim)
    data = _assert_schema(mcp)
    shown = [finding for finding in data["findings"] if finding["rule_id"] == "floating_pin"]
    # More than the 25 a rule a reply once listed, and the reply fits.
    assert shown == full
    assert data["rules_run"]["floating_pin"] == len(full)
    assert "findings_omitted" not in data


# ---------------------------------------------------------------------------
# compare — equivalence
# ---------------------------------------------------------------------------


async def test_equivalence_identical_text_reference(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck), reference=_BASE)
    assert "compare" in data["checks_run"]
    assert data["comparison"]["mode"] == "equivalence"
    assert data["comparison"]["equivalent"] is True
    assert data["outcome"] == "complete"


async def test_reference_outside_sandbox_names_the_text_alternative(state_no_sim, work_dir):
    """A reference outside the sandbox is a path_denied finding, and the finding
    names the alternative a caller can act on without widening the sandbox."""
    deck = _write(work_dir, "cand.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck), reference="/outside/ref.cir")
    finding = next(f for f in data.get("findings", []) if f["rule_id"] == "path_denied")
    assert "netlist text itself" in finding["evidence"]["detail"]


async def test_a_deck_the_lexer_has_to_guess_at_is_still_checked(state_no_sim, work_dir):
    """The lexer reads any text into cards and says what it guessed, so a deck
    with unclosed braces and quotes is checked, not refused as unreadable."""
    deck = _write(
        work_dir,
        "guessed.cir",
        '* t\nV1 in 0 5\nR1 in out {1k\n.model D1 D(IS="1e-14\n.op\n.end\n',
    )
    data = await _run(state_no_sim, path=str(deck), checks=["syntax", "quality"])
    assert data["checks_run"] == ["syntax", "quality"]
    assert data["outcome"] != "failed", data


async def test_a_card_no_rule_can_read_is_reported_and_misleads_no_other_rule(
    state_no_sim, work_dir
):
    """An unclosed brace or quote leaves a card no rule can split into parts.
    Every rule left it out without a word, so the deck read as one without it:
    'in' wired to V1 alone, I(R1) naming nothing, 'out' on C1 alone. The card is
    reported at its line, and the names and nodes on it count as connected."""
    deck = _write(
        work_dir,
        "unread.cir",
        "* t\nV1 in 0 5\nR1 in out {1k\nC1 out 0 1n\n"
        '.model D1 D(IS="1e-14\n.meas op vr FIND I(R1)\n.op\n.end\n',
    )

    data = await _run(state_no_sim, path=str(deck), checks=["syntax", "quality"])

    found = [(f["rule_id"], f["at"].get("line")) for f in data["findings"]]
    assert found == [("unreadable_card", 3), ("unreadable_card", 5)], found


# Each deck holds one part no rule can split into parts. Every quality pass
# counts the nodes on it as connected, those named inside its expression too,
# so none reports the deck as missing what that part may supply.
_UNREAD_PART_DECKS = {
    # 'in' is wired to V1 and, inside B1's expression, read by B1.
    "dangling_node": ("* t\nV1 in 0 5\nB1 out 0 V={V(in)*2\nR1 out 0 1k\n.op\n.end\n", 3),
    # 'd[0]' is a node name with brackets in it, wired to R1 too.
    "dangling_node, a bracketed name": ("* t\nV1 d[0] 0 1\nR1 d[0] 0 {1k\n.op\n.end\n", 3),
    # ...and read by B1 inside its expression.
    "dangling_node, a bracketed name in an expression": (
        "* t\nV1 d[0] 0 1\nB1 out 0 V={V(d[0])*2\nR1 out 0 1k\n.op\n.end\n",
        3,
    ),
    # 'sense' is named only inside B1's expression.
    "undefined_reference": (
        "* t\nV1 in 0 5\nB1 out 0 V={V(in)*V(sense)\nR1 out 0 1k\n"
        ".meas op v FIND V(sense)\n.op\n.end\n",
        3,
    ),
    # R1 may tie 'mid', which is otherwise between two capacitors, to ground.
    "floating_net": (
        "* t\nV1 in 0 5\nC1 in mid 1n\nC2 mid 0 1n\nR1 mid 0 {1k\n.op\n.end\n",
        5,
    ),
    # MYSUB may tie its port to ground: its header cannot be read...
    "floating_net through a subcircuit header": (
        "* t\nV1 in 0 5\nC1 in mid 1n\nC2 mid 0 1n\nX1 mid MYSUB\n"
        ".subckt MYSUB a params: r={1k\nR1 a 0 {r}\n.ends MYSUB\n.op\n.end\n",
        6,
    ),
    # ...or a part in its body cannot.
    "floating_net through a subcircuit body": (
        "* t\nV1 in 0 5\nC1 in mid 1n\nC2 mid 0 1n\nX1 mid MYSUB\n"
        ".subckt MYSUB a\nR1 a 0 {1k\n.ends MYSUB\n.op\n.end\n",
        7,
    ),
}


@pytest.mark.parametrize("case", sorted(_UNREAD_PART_DECKS))
async def test_a_part_no_rule_can_read_counts_as_connected(state_no_sim, work_dir, case):
    text, line = _UNREAD_PART_DECKS[case]
    deck = _write(work_dir, "unread_part.cir", text)

    data = await _run(state_no_sim, path=str(deck), checks=["syntax", "quality"])

    found = [(f["rule_id"], f["at"].get("line")) for f in data["findings"]]
    # A subcircuit whose body the deck checks could not read is named, at
    # the card that calls it, as one defined nowhere is.
    not_read = [("subcircuit_not_read", 5)] if "through a subcircuit" in case else []
    assert found == [("unreadable_card", line), *not_read], found


async def test_a_directive_no_rule_can_read_connects_nothing(state_no_sim, work_dir):
    # '.save mid V(in' names 'mid' but ties it to nothing: 'mid', between two
    # capacitors, still has no DC path to ground.
    deck = _write(
        work_dir,
        "unread_save.cir",
        "* t\nV1 in 0 5\nC1 in mid 1n\nC2 mid 0 1n\n.save mid V(in\n.op\n.end\n",
    )

    data = await _run(state_no_sim, path=str(deck), checks=["syntax", "quality"])

    found = sorted((f["rule_id"], f["at"].get("line")) for f in data["findings"])
    assert found == [("floating_net", 3), ("unreadable_card", 5)], found


async def test_a_recorded_measurement_with_an_unclosed_parenthesis_is_an_error(
    state_no_sim, work_dir
):
    """LTspice 26 refused this deck at line 7 and ran nothing, XVII ran it
    without that measurement (log/meas_bad_syntax). The directive check
    refuses it, as it does a .meas named for a constant, and as the linter's
    meas-unclosed-paren-ltspice rule does."""
    source = FIXTURES_DIR / "ltspice_recorded" / "inputs" / "log" / "meas_bad_syntax.cir"
    deck = _write(work_dir, "meas_bad_syntax.cir", source.read_text(encoding="utf-8"))

    data = await _run(state_no_sim, path=str(deck), checks=["syntax"])

    (finding,) = data["findings"]
    assert (finding["rule_id"], finding["severity"]) == ("directive_syntax", "error")
    assert finding["at"]["line"] == 7
    assert finding["subject"].startswith(".meas tran broken")
    detail = finding["evidence"]["detail"]
    assert "LTspice 26 refuses such a deck before the run" in detail
    assert "Add the ) that closes the ( it opens." in detail


async def test_a_refused_reference_is_filed_under_the_reference(state_no_sim, work_dir):
    # It was filed under the circuit, which was allowed and read.
    deck = _write(work_dir, "cand.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck), reference="/outside/ref.cir")
    (finding,) = [f for f in data["findings"] if f["rule_id"] == "path_denied"]
    assert finding["at"] == {"file": "/outside/ref.cir"}
    assert finding["subject"] == "/outside/ref.cir"


async def test_a_refused_include_is_placed_at_its_directive(
    state_no_sim, work_dir, tmp_path_factory
):
    """A refused include is placed at the line that names it, in the deck or in
    the included file that holds it, where it was placed at the deck alone."""
    outside = tmp_path_factory.mktemp("outside")
    lib = _write(outside, "part.lib", ".subckt PART 1 2\nR9 1 2 1\n.ends\n")
    nested = _write(work_dir, "nested.lib", f"* models\n\n.include {lib}\n")
    deck = _write(
        work_dir,
        "cand.cir",
        f"* c\nX1 in out PART\nR1 in out 1k\n.include {lib}\n.include {nested}\n.end\n",
    )

    data = await _run(state_no_sim, path=str(deck), checks=["compare"], reference=_BASE)

    denied = [f["at"] for f in data["findings"] if f["rule_id"] == "path_denied"]
    assert denied == [{"file": str(deck), "line": 4}, {"file": str(nested), "line": 3}]


async def test_equivalence_reordered(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _REORDERED)
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    assert data["comparison"]["equivalent"] is True


async def test_equivalence_value_changed(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _VALUE_CHANGED)
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    assert data["comparison"]["equivalent"] is False
    assert data["outcome"] == "partial"


async def test_equivalence_topology_changed(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _TOPOLOGY_CHANGED)
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    assert data["comparison"]["structurally_equivalent"] is False
    assert data["comparison"]["equivalent"] is False


_PARAM_DIVIDER = "* divider\n.param rv=1k\nV1 in 0 5\nR1 in out {rv}\nR2 out 0 2k\n.end\n"


async def test_equivalence_compares_the_directives_beside_the_wiring(state_no_sim, work_dir):
    """A changed .param changes the circuit its parts read, though every part's
    value is still ``{rv}``: the comparison is not equivalent, says the wiring
    matched and the directives did not, and lists the two directive lines."""
    deck = _write(work_dir, "cand.cir", _PARAM_DIVIDER)
    ref = _write(work_dir, "ref.cir", _PARAM_DIVIDER.replace("rv=1k", "rv=2k"))
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    comparison = data["comparison"]
    assert comparison["equivalent"] is False
    assert comparison["structurally_equivalent"] is True
    assert comparison["directives_equivalent"] is False
    assert comparison["directives_added"] == [".param rv=1k"]
    assert comparison["directives_removed"] == [".param rv=2k"]
    assert data["outcome"] == "partial"


async def test_an_equivalent_comparison_carries_only_its_verdict(state_no_sim, work_dir):
    """Beside ``equivalent: true`` every part matched, so no partial verdict and
    no difference list is sent."""
    deck = _write(work_dir, "cand.cir", _PARAM_DIVIDER)
    data = await _run(state_no_sim, path=str(deck), reference=_PARAM_DIVIDER)
    assert data["comparison"] == {"mode": "equivalence", "equivalent": True}


async def test_equivalence_reads_directives_as_structural_diff_does(state_no_sim, work_dir):
    """Spelling is not a difference (case, spacing, assignment order), and the
    lines LTspice's netlister adds to an export are left out, as in a structural
    diff; a real directive change is listed the same way by both modes."""
    deck = _write(
        work_dir,
        "cand.cir",
        "* divider\n.PARAM  b=2 a=1\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\n"
        ".TRAN 0 1m\n.lib C:\\LTspice\\lib\\cmp\\standard.res\n.backanno\n.end\n",
    )
    ref = "* divider\n.param a=1 b=2\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\n.tran 0 1m\n.end\n"
    data = await _run(state_no_sim, path=str(deck), reference=ref)
    assert data["comparison"]["equivalent"] is True

    changed = ref.replace(".tran 0 1m", ".tran 0 2m")
    by_mode = {
        mode: (await _run(state_no_sim, path=str(deck), reference=changed, compare_mode=mode))[
            "comparison"
        ]
        for mode in ("equivalence", "structural_diff")
    }
    for comparison in by_mode.values():
        assert comparison["equivalent"] is False
        assert comparison["directives_added"] == [".TRAN 0 1m"]
        assert comparison["directives_removed"] == [".tran 0 2m"]


async def test_equivalence_compares_a_subcircuit_wherever_it_is_defined(state_no_sim, work_dir):
    """A definition moved into an included file that defines nothing else is
    the same circuit: the include line brings that definition, which is
    compared, wiring and directives, wherever it is."""
    block = ".subckt DIV a b\n.param half=1k\nR1 a mid {half}\nR2 mid b {half}\n.ends DIV\n"
    _write(work_dir, "div.lib", block)
    deck = _write(work_dir, "cand.cir", "* top\nV1 in 0 5\nX1 in 0 DIV\n.include div.lib\n.end\n")
    ref = _write(work_dir, "ref.cir", f"* top\nV1 in 0 5\nX1 in 0 DIV\n{block}.end\n")
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    assert data["comparison"]["equivalent"] is True
    # The same definition with another .param in its body is another circuit.
    _write(work_dir, "div.lib", block.replace("half=1k", "half=2k"))
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    comparison = data["comparison"]
    assert comparison["equivalent"] is False
    assert comparison["directives_added"] == [".param half=2k (in .subckt DIV)"]
    assert comparison["directives_removed"] == [".param half=1k (in .subckt DIV)"]


async def test_an_include_that_brings_more_than_definitions_is_compared_by_its_line(
    state_no_sim, work_dir
):
    """A file that also holds a model is more than the definitions it brings,
    so its include line stays a directive of the deck."""
    block = ".subckt DIV a b\nR1 a b 1k\n.ends DIV\n"
    _write(work_dir, "div.lib", block + ".model D1 D(Is=1e-14)\n")
    deck = _write(work_dir, "cand.cir", "* top\nV1 in 0 5\nX1 in 0 DIV\n.include div.lib\n.end\n")
    ref = _write(work_dir, "ref.cir", f"* top\nV1 in 0 5\nX1 in 0 DIV\n{block}.end\n")
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    assert data["comparison"]["directives_added"] == [".include div.lib"]


#: A deck calling subcircuit AMP, whose body holds BODY; TOP goes at the top level.
_AMP = (
    "* amp\n.subckt AMP in out{params}\n{body}R1 in out {{g*1k}}\n.ends AMP\n"
    "{top}V1 a 0 1\nX1 a b AMP\nR2 b 0 1k\n.op\n.end\n"
)


def _amp(body: str = ".param g=2\n", top: str = "", params: str = "") -> str:
    return _AMP.format(body=body, top=top, params=params)


@pytest.mark.parametrize(
    ("candidate", "added", "removed"),
    [
        (_amp(".param g=3\n"), [".param g=3 (in .subckt AMP)"], [".param g=2 (in .subckt AMP)"]),
        (_amp("", top=".param g=2\n"), [".param g=2"], [".param g=2 (in .subckt AMP)"]),
        (
            _amp(".param g=2\n.meas op vb FIND V(out)\n"),
            [".meas op vb FIND V(out) (in .subckt AMP)"],
            [],
        ),
    ],
    ids=["param_value", "param_moved_to_the_top", "meas_added"],
)
async def test_equivalence_compares_each_subcircuit_s_own_directives(
    state_no_sim, work_dir, candidate: str, added: list[str], removed: list[str]
):
    """Two circuits whose subcircuit defines its parameter otherwise differ,
    though the wiring and the value text ``{g*1k}`` are the same."""
    ref = _write(work_dir, "ref.cir", _amp())
    deck = _write(work_dir, "cand.cir", candidate)
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["structurally_equivalent"] is True
    assert comparison["equivalent"] is False
    assert comparison.get("directives_added", []) == added
    assert comparison.get("directives_removed", []) == removed


@pytest.mark.parametrize(
    ("reference", "candidate", "files", "equivalence_says", "structural_diff_says"),
    [
        (_amp(), _amp(".param g=3\n"), {}, False, False),
        (_amp(), _amp("", top=".param g=2\n"), {}, False, False),
        (
            "* t\nV1 in 0 5\nX1 in 0 DIV\n.subckt DIV a b\nR1 a b 1k\n.ends DIV\n.end\n",
            "* t\nV1 in 0 5\nX1 in 0 DIV\n.include div.lib\n.end\n",
            {"div.lib": ".subckt DIV a b\nR1 a b 1k\n.ends DIV\n"},
            True,
            False,
        ),
        (
            "* t\n.subckt SPARE a b\n.param k=1\nR9 a b {k}\n.ends SPARE\n"
            + _amp().split("\n", 1)[1],
            "* t\n.subckt SPARE a b\n.param k=5\nR9 a b {k}\n.ends SPARE\n"
            + _amp().split("\n", 1)[1],
            {},
            True,
            False,
        ),
    ],
    ids=[
        "both_tell_a_body_s_param_apart",
        "a_param_moved_from_a_body_to_the_top_differs_in_both",
        "a_definition_moved_into_an_include_differs_in_structural_diff_only",
        "an_uncalled_subcircuit_differs_in_structural_diff_only",
    ],
)
async def test_the_two_modes_compare_directives_where_each_reads_them(
    state_no_sim,
    work_dir,
    reference: str,
    candidate: str,
    files: dict[str, str],
    equivalence_says: bool,
    structural_diff_says: bool,
):
    """``structural_diff`` compares every directive card of the two files as
    written; ``equivalence`` compares the circuit its wiring resolves, scope by
    scope (``netlist_diff`` says why). Where they part is pinned here."""
    for name, text in files.items():
        _write(work_dir, name, text)
    ref = _write(work_dir, "ref.cir", reference)
    deck = _write(work_dir, "cand.cir", candidate)
    said = {}
    for mode in ("equivalence", "structural_diff"):
        data = await _run(state_no_sim, path=str(deck), reference=str(ref), compare_mode=mode)
        said[mode] = data["comparison"]["equivalent"]
    assert said == {"equivalence": equivalence_says, "structural_diff": structural_diff_says}


async def test_a_definition_each_side_names_otherwise_is_compared_through_its_instance(
    state_no_sim, work_dir
):
    """X1 calls AMP in one circuit and AMP2 in the other: the wiring is the
    same, so only the definitions' own directives tell them apart."""
    ref = _write(work_dir, "ref.cir", _amp())
    deck = _write(work_dir, "cand.cir", _amp(".param g=3\n").replace("AMP", "AMP2"))
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["equivalent"] is False
    assert comparison["directives_added"] == [".param g=3 (in .subckt AMP2 of X1)"]
    assert comparison["directives_removed"] == [".param g=2 (in .subckt AMP of X1)"]


async def test_an_instance_s_own_parameters_are_compared(state_no_sim, work_dir):
    amp = _amp("", params=" params: g=2")
    ref = _write(work_dir, "ref.cir", amp.replace("X1 a b AMP", "X1 a b AMP params: g=2"))
    deck = _write(work_dir, "cand.cir", amp.replace("X1 a b AMP", "X1 a b AMP params: g=3"))
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["equivalent"] is False
    assert comparison["param_mismatches"] == [
        {"ref": "X1", "key": "g", "reference_value": "2", "candidate_value": "3"}
    ]


@pytest.mark.parametrize(
    ("reference", "candidate", "mismatch"),
    [
        (("2", ""), ("2", " g=2"), None),
        (("2", ""), ("3", ""), ("2", "3")),
        (("2", " g=5"), ("3", " g=5"), None),
    ],
    ids=["a_default_given_or_left_out", "a_default_the_instance_runs", "a_default_both_override"],
)
async def test_a_header_default_is_compared_through_the_instances_that_run_it(
    state_no_sim,
    work_dir,
    reference: tuple[str, str],
    candidate: tuple[str, str],
    mismatch: tuple[str, str] | None,
):
    """An instance runs its definition with each parameter it gives, else the
    header default (recorded: deck/params_keyword), so a default reaches the
    circuit only where an instance leaves the parameter out."""

    def deck(default: str, given: str) -> str:
        return _amp("", params=f" params: g={default}").replace("X1 a b AMP", f"X1 a b AMP{given}")

    ref = _write(work_dir, "ref.cir", deck(*reference))
    cand = _write(work_dir, "cand.cir", deck(*candidate))
    comparison = (await _run(state_no_sim, path=str(cand), reference=str(ref)))["comparison"]
    rows = [
        (row["reference_value"], row["candidate_value"])
        for row in comparison.get("param_mismatches", [])
    ]
    assert rows == ([] if mismatch is None else [mismatch])
    assert comparison["equivalent"] is (mismatch is None)
    assert "directives_added" not in comparison and "directives_removed" not in comparison


async def test_a_default_model_in_a_body_is_compared_against_the_top_level_s(
    state_no_sim, work_dir
):
    """Inside AMP, the candidate's own parameterless NMOS stands in for the
    reference's top-level NMOS with kp: a difference, not export boilerplate."""
    model = ".model NMOS NMOS(kp=1m)\n"
    ref = _write(work_dir, "ref.cir", _amp(top=model))
    deck = _write(work_dir, "cand.cir", _amp(".param g=2\n.model NMOS NMOS\n", top=model))
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["directives_added"] == [".model NMOS NMOS (in .subckt AMP)"]


async def test_a_subcircuit_the_circuit_does_not_call_is_not_compared(state_no_sim, work_dir):
    """A library's other definitions are no part of the circuit."""
    unused = ".subckt SPARE a b\n.param k=1\nR9 a b {k}\n.ends SPARE\n"
    body = _amp().split("\n", 1)[1]  # the deck below its title line
    ref = _write(work_dir, "ref.cir", "* spare\n" + unused + body)
    deck = _write(work_dir, "cand.cir", "* spare\n" + unused.replace("k=1", "k=5") + body)
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["equivalent"] is True


async def test_a_nested_subcircuit_s_directives_are_compared(state_no_sim, work_dir):
    inner = ".subckt INNER a b\n.param r={r0}\nR1 a b {r}\n.ends INNER\n"
    outer = ".subckt OUTER a b\nXI a b INNER\n.ends OUTER\n"
    top = "V1 in 0 1\nX1 in 0 OUTER\n.param r0=1k\n.op\n.end\n"
    ref = _write(work_dir, "ref.cir", "* n\n" + inner + outer + top)
    deck = _write(work_dir, "cand.cir", "* n\n" + inner.replace("{r0}", "{2*r0}") + outer + top)
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["directives_added"] == [".param r={2*r0} (in .subckt INNER)"]


# ---------------------------------------------------------------------------
# compare — structural_diff
# ---------------------------------------------------------------------------


async def test_structural_identical(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _BASE)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["mode"] == "structural_diff"
    assert data["comparison"]["equivalent"] is True
    assert data["outcome"] == "complete"


async def test_structural_reordered(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _REORDERED)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["equivalent"] is True


async def test_structural_value_changed(state_no_sim, work_dir):
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _VALUE_CHANGED)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["equivalent"] is False
    changed = {c["reference"] for c in data["comparison"]["components_changed"]}
    assert "R1" in changed


async def test_structural_topology_change_is_node_blind(state_no_sim, work_dir):
    """A pure re-wire (same components/values) reads as equivalent under a
    node-blind structural diff — the mode difference from equivalence, on purpose."""
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _TOPOLOGY_CHANGED)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["equivalent"] is True


# ---------------------------------------------------------------------------
# Schema conformance: every emitted key is a declared key
# ---------------------------------------------------------------------------

# Differs from _BASE in all four ways at once so both comparison modes populate
# every list they can: R1's value changed, R2 rewired (isomorphism break), C1
# absent, L1 extra.
_MULTI_DIFF = "* divider\nV1 in 0 5\nR1 in out 4k7\nR2 in 0 2k\nL1 out 0 1u\n.end\n"
_MULTI_BASE = "* divider\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 1n\n.end\n"


def _declared_comparison_keys() -> set[str]:
    return set(vc.COMPARISON_SCHEMA["properties"])


async def test_equivalence_comparison_declares_every_key_it_emits(state_no_sim, work_dir):
    """The equivalence payload is ``{"mode": ...} | GraphComparison.as_dict()``;
    every one of those keys must be declared, not just the verdict booleans."""
    deck = _write(work_dir, "cand.cir", _MULTI_BASE)
    ref = _write(work_dir, "ref.cir", _MULTI_DIFF)
    data = await _run(state_no_sim, path=str(deck), reference=str(ref))
    comparison = data["comparison"]
    undeclared = set(comparison) - _declared_comparison_keys()
    assert not undeclared, f"equivalence emits undeclared comparison keys: {sorted(undeclared)}"
    # The difference detail a caller acts on actually arrived, so this is a real
    # payload and not a degenerate all-empty one that would pass vacuously.
    assert {c["ref"] for c in comparison["added"]} == {"C1"}
    assert {c["ref"] for c in comparison["removed"]} == {"L1"}
    assert {v["ref"] for v in comparison["value_mismatches"]} == {"R1"}
    assert comparison["node_partition_mismatches"]


async def test_structural_comparison_declares_every_key_it_emits(state_no_sim, work_dir):
    """Same for the structural_diff payload, whose keys are disjoint from the
    equivalence ones — one flat schema has to cover both."""
    deck = _write(work_dir, "cand.cir", _MULTI_BASE)
    ref = _write(work_dir, "ref.cir", _MULTI_DIFF)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    comparison = data["comparison"]
    undeclared = set(comparison) - _declared_comparison_keys()
    assert not undeclared, (
        f"structural_diff emits undeclared comparison keys: {sorted(undeclared)}"
    )
    assert comparison["components_added"] == ["C1"]
    assert comparison["components_removed"] == ["L1"]
    assert {c["reference"] for c in comparison["components_changed"]} == {"R1"}


# ---------------------------------------------------------------------------
# Parse warnings have exactly one home: the top-level warnings channel
# ---------------------------------------------------------------------------


def _unreadable(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reference file that is there but that the system refuses to read, as
    a file without read permission or one another program holds locked is."""
    unreadable = _write(work_dir, "unreadable.cir", _BASE)
    read_bytes = Path.read_bytes

    def refuse(path: Path) -> bytes:
        if path == unreadable:
            raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", refuse)
    return unreadable


async def test_unparseable_reference_warns_at_top_level(state_no_sim, work_dir, monkeypatch):
    """A deck that could not be parsed is diffed as empty, so everything on the
    other side reads as added/removed. That caveat must reach the declared
    top-level channel — inside ``comparison`` it was invisible to the schema, and
    a structured-only client would have read the bogus delta as fact."""
    deck = _write(work_dir, "cand.cir", _BASE)
    missing = _unreadable(work_dir, monkeypatch)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(missing), compare_mode="structural_diff"
    )
    assert "warnings" not in data["comparison"], "parse warnings must not ride inside comparison"
    assert any("could not be parsed" in w for w in data["warnings"])
    assert any("unreadable.cir" in w for w in data["warnings"])
    # The delta is the bogus one the warning is about — the unparseable reference
    # read as empty, so this circuit's whole component set looks newly added.
    assert set(data["comparison"]["components_added"]) == {"V1", "R1", "R2"}
    # Presentation mirrors it: without this the hint reads "No problems found".
    assert "could not be parsed" in data["hint"]


async def test_unparseable_deck_reaches_no_verdict(state_no_sim, work_dir, monkeypatch):
    """A delta measured against a deck nothing could read is not evidence of a
    difference any more than of a match — the side it was measured against was
    fabricated. So the verdict is null, and the outcome stays off 'complete'."""
    deck = _write(work_dir, "cand.cir", _BASE)
    data = await _run(
        state_no_sim,
        path=str(deck),
        reference=str(_unreadable(work_dir, monkeypatch)),
        compare_mode="structural_diff",
    )
    assert data["comparison"]["equivalent"] is None
    assert data["outcome"] == "partial"
    assert "no verdict" in data["hint"]


def test_two_unparseable_decks_are_not_equivalent(work_dir):
    """The defect this closes: two unread decks both diff as EMPTY circuits, so
    the delta is empty — and an empty delta otherwise means 'these match'. That
    combination reported equivalent/complete for a comparison that compared
    nothing.

    Driven at ``compare_structural`` because the handler cannot currently reach
    the pairing: it gates on ``path.is_file()``, and ``extract_netlist_info``
    raises only on a missing file (malformed content surfaces as lexer warnings
    and ``<unparseable>`` values, never an exception), so the candidate side of a
    netlist comparison always parses. The rule is pinned here anyway — it should
    hold by construction, not by whichever inputs happen to be reachable today.
    """
    comparison, _findings, failure, warnings = vc.compare_structural(
        work_dir / "no_such_reference.cir", work_dir / "no_such_candidate.cir"
    )
    assert failure is None
    assert comparison is not None
    assert not any(comparison.get(key) for key in _DELTA_LISTS), (
        "precondition: the delta really is empty, the shape that read as a match"
    )
    assert comparison["equivalent"] is None
    assert len(warnings) == 3, "the caveat plus one message per unread deck"
    # The null verdict has to survive into the outcome, or the fix stops at the
    # payload and the call still reports success.
    ran = {"checks_run": ["compare"], "findings": [], "failures": [], "comparison": comparison}
    assert vc._outcome(ran, {"compare"}) == "partial"


async def test_unreadable_reference_contract_differs_by_mode_as_documented(
    state_no_sim, work_dir, monkeypatch
):
    """The two modes answer an unreadable reference differently, on purpose, and
    ``compare.mode``'s description promises exactly this. Equivalence cannot build
    a comparison at all — isomorphism is undefined without both graphs — so it
    reports a compare failure and no comparison. structural_diff diffs the missing
    side as empty, so the delta survives with a null verdict and a warning. Pinned
    because a documented asymmetry that drifts is worse than an undocumented one.
    """
    deck = _write(work_dir, "cand.cir", _BASE)
    missing = str(_unreadable(work_dir, monkeypatch))

    equiv = await _run(state_no_sim, path=str(deck), reference=missing)
    assert "comparison" not in equiv
    assert [f["stage"] for f in equiv["failures"]] == ["compare"]
    assert "compare" not in equiv["checks_run"]

    structural = await _run(
        state_no_sim, path=str(deck), reference=missing, compare_mode="structural_diff"
    )
    assert structural["comparison"]["equivalent"] is None
    assert "failures" not in structural
    assert structural["warnings"]
    assert "compare" in structural["checks_run"]

    # What the caller CAN rely on across both modes: not a clean result, and the
    # reason is somewhere in the response rather than inferred from silence.
    assert equiv["outcome"] == structural["outcome"] == "partial"


async def test_clean_comparison_emits_no_warnings(state_no_sim, work_dir):
    """The channel stays empty when nothing was assumed — so a populated
    ``warnings`` always means something, and is never decorative."""
    deck = _write(work_dir, "cand.cir", _BASE)
    ref = _write(work_dir, "ref.cir", _BASE)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert "warnings" not in data


# ---------------------------------------------------------------------------
# compare against LTspice exports: an .asc reference, continuation lines, and
# the exporter's own boilerplate
# ---------------------------------------------------------------------------

# The exported amp written by hand: the model on one line with its parameters
# reordered and comma-separated, the MOSFET's parameters reordered, different
# case and spacing, and none of the exporter's boilerplate.
_AMP_BY_HAND = (
    "* amp, by hand\n"
    "V1 V1_1 V1_2 5\n"
    "R1 R1_1 R1_2 10k\n"
    "M1 M1_1 M1_2 M1_3 M1_4 NMOS w=10u l=1u\n"
    ".MODEL MYN NMOS (KP=100u, VTO = 0.7)\n"
    ".param rload = 10k\n"
    ".tran 1m\n"
    ".end\n"
)


#: The delta's lists of what it found; not_compared says what it did not look at.
_DELTA_LISTS = tuple(key for key in STRUCTURAL_DELTA_PROPS if key != "not_compared")


def _empty_delta() -> dict[str, list]:
    return {key: [] for key in _DELTA_LISTS}


def _delta(comparison: dict) -> dict[str, list]:
    # An empty list of changes is left out of the reply, so it reads as empty here.
    return {key: comparison.get(key, []) for key in _DELTA_LISTS}


@pytest.fixture
def exporting_state(config, asc_symbols, monkeypatch) -> SessionState:
    """A session whose LTspice export is the fake netlister (real boilerplate)."""
    monkeypatch.setattr(vc, "_create_netlist", fake_netlister.create_netlist)
    return _with_ltspice(config)


async def _diff_exported(state: SessionState, sheet: Path, reference: Path, **kw) -> dict:
    """structural_diff of ``sheet``'s export against ``reference``."""
    return await _run(
        state,
        path=str(sheet),
        checks=["export", "compare"],
        reference=str(reference),
        compare_mode="structural_diff",
        **kw,
    )


async def test_unchanged_sheet_against_its_own_asc_reports_no_changes(exporting_state, work_dir):
    """A sheet compared with itself is the same circuit, so the delta is empty.

    The reference .asc used to be read through the schematic editor while the
    sheet under test was read from its LTspice export, so the two sides never
    had the same representation: every component carrying a SpiceLine read as
    changed, the multi-line TEXT block read as one directive removed and three
    added, and the exporter's .backanno / standard.mos / default-model lines read
    as added.
    """
    sheet = _write(work_dir, "amp.asc", fake_netlister.amp_asc())

    data = await _diff_exported(exporting_state, sheet, sheet, export_to="managed")

    assert "failures" not in data
    assert _delta(data["comparison"]) == _empty_delta()
    assert data["comparison"]["equivalent"] is True
    assert "warnings" not in data
    assert data["outcome"] == "complete"
    # Exporting the reference staged a copy; nothing was written beside it.
    assert not (work_dir / "amp.net").exists()


async def test_additive_edit_against_the_original_asc_reports_only_the_addition(
    exporting_state, work_dir
):
    original = _write(work_dir, "amp_orig.asc", fake_netlister.amp_asc())
    edited = _write(work_dir, "amp.asc", fake_netlister.amp_asc(fake_netlister.R2_PART))

    data = await _diff_exported(exporting_state, edited, original)

    assert _delta(data["comparison"]) == {**_empty_delta(), "components_added": ["R2"]}
    assert data["comparison"]["equivalent"] is False


async def test_equivalence_exports_an_asc_reference(exporting_state, work_dir):
    """The netlist graph lexes whatever it is handed as SPICE, so an .asc
    reference has to arrive as its export, not as the schematic text."""
    sheet = _write(work_dir, "amp.asc", fake_netlister.amp_asc())

    data = await _run(
        exporting_state,
        path=str(sheet),
        checks=["export", "compare"],
        reference=str(sheet),
        export_to="managed",
    )

    assert "failures" not in data
    assert data["comparison"]["mode"] == "equivalence"
    assert data["comparison"]["equivalent"] is True
    assert not (work_dir / "amp.net").exists()


#: A source and a resistor, with no MOSFET, so the fake export adds no
#: install-path library line.
_DIVIDER_ASC = (
    "Version 4.1\nSHEET 1 880 680\n"
    "SYMBOL voltage 64 128 R0\nSYMATTR InstName V1\nSYMATTR Value 5\n"
    "SYMBOL res 256 96 R0\nSYMATTR InstName R1\nSYMATTR Value 10k\n"
)


class TestComparingASheetRunsTheExportItReads:
    """A sheet is compared as its LTspice export, so ``checks=["compare"]`` on
    an ``.asc`` asks for that export too. It used to skip the export as not
    requested and then the comparison for want of its netlist, so the call
    compared nothing whatever the session could run. Through both doors that
    answer which checks a call asks for: the server's dispatch, and the Python
    API, which returns the evaluation's own payload.

    The sheet has no MOSFET, so its export names no LTspice library file. The
    fake LTspice owns no library folder, so on Windows, where the export's
    install path is absolute, the compare would refuse that include and the
    outcome would hang on the platform rather than on the checks."""

    @staticmethod
    def _sheet(work_dir: Path) -> Path:
        return _write(work_dir, "divider.asc", _DIVIDER_ASC)

    @staticmethod
    def _arguments(sheet: Path) -> dict[str, Any]:
        return {"path": str(sheet), "checks": ["compare"], "compare": {"reference": str(sheet)}}

    @staticmethod
    def _assert_compared(data: dict) -> None:
        assert data["checks_run"] == ["export", "compare"], data
        assert data["export"]["ok"] is True
        assert data["comparison"]["equivalent"] is True
        skipped = {row["check"] for row in data.get("checks_skipped", ())}
        assert not skipped & {"export", "compare"}, data
        assert data["outcome"] == "complete", (data.get("findings"), data.get("failures"))

    @staticmethod
    def _assert_named_what_it_lacked(data: dict) -> None:
        reasons = {row["check"]: row["reason"] for row in data["checks_skipped"]}
        assert reasons["export"] == "LTspice not detected"
        assert "compare" in reasons
        assert data["outcome"] == "failed"
        # The root cause, not only the comparison it stopped.
        assert "export (LTspice not detected)" in data["hint"], data["hint"]

    async def test_through_the_server(self, exporting_state, work_dir):
        sheet = self._sheet(work_dir)
        result = await dispatch(exporting_state, "verify_circuit", self._arguments(sheet))
        self._assert_compared(_assert_schema(result))

    def test_through_the_python_api(self, exporting_state, work_dir):
        sheet = self._sheet(work_dir)
        self._assert_compared(SyncApi(exporting_state).verify_circuit(**self._arguments(sheet)))

    async def test_without_ltspice_through_the_server(self, state_no_sim, work_dir, asc_symbols):
        sheet = self._sheet(work_dir)
        result = await dispatch(state_no_sim, "verify_circuit", self._arguments(sheet))
        self._assert_named_what_it_lacked(_assert_schema(result))

    def test_without_ltspice_through_the_python_api(self, state_no_sim, work_dir, asc_symbols):
        sheet = self._sheet(work_dir)
        data = SyncApi(state_no_sim).verify_circuit(**self._arguments(sheet))
        self._assert_named_what_it_lacked(data)

    async def test_a_netlist_compares_without_an_export(self, exporting_state, work_dir):
        """A netlist is compared as it stands, so asking for the comparison
        asks for no export, which does not apply to it."""
        deck = _write(work_dir, "d.cir", _BASE)
        result = await dispatch(
            exporting_state,
            "verify_circuit",
            {"path": str(deck), "checks": ["compare"], "compare": {"reference": _BASE}},
        )
        data = _assert_schema(result)
        assert data["checks_run"] == ["compare"]
        assert data["outcome"] == "complete"


async def test_hand_written_reference_matches_the_export(exporting_state, work_dir):
    """Continuation lines, spacing, case, parameter order and the exporter's
    boilerplate are spelling, not circuit: none of them is a difference."""
    sheet = _write(work_dir, "amp.asc", fake_netlister.amp_asc())
    ref = _write(work_dir, "amp_ref.cir", _AMP_BY_HAND)

    data = await _diff_exported(exporting_state, sheet, ref)

    assert _delta(data["comparison"]) == _empty_delta()
    assert data["comparison"]["equivalent"] is True


async def test_default_model_line_counts_when_the_reference_declares_that_model(
    exporting_state, work_dir
):
    """The exporter's parameterless ``.model NMOS NMOS`` is boilerplate only
    while the reference declares no model of that name. Here the reference
    defines NMOS itself, so the export's default replaces it — a real change.
    PMOS is still undeclared, so its default line stays out of the delta."""
    sheet = _write(work_dir, "amp.asc", fake_netlister.amp_asc())
    ref = _write(
        work_dir,
        "amp_ref.cir",
        _AMP_BY_HAND.replace(".end\n", ".model NMOS NMOS(KP=50u)\n.end\n"),
    )

    data = await _diff_exported(exporting_state, sheet, ref)

    comparison = data["comparison"]
    assert comparison["directives_added"] == [".model NMOS NMOS"]
    assert comparison["directives_removed"] == [".model NMOS NMOS(KP=50u)"]
    assert "components_changed" not in comparison


async def test_a_directive_is_compared_whole_across_continuation_lines(state_no_sim, work_dir):
    """A continuation line belongs to the card above it. Read line by line, the
    ``+`` line was dropped and the card was compared on its first line alone,
    so a change on the continuation line went unseen."""
    ref = _write(
        work_dir, "ref.cir", "* m\nR1 a 0 1k\n.model MYN NMOS(VTO=0.7\n+ KP=100u)\n.end\n"
    )
    deck = _write(
        work_dir, "cand.cir", "* m\nR1 a 0 1k\n.model MYN NMOS(VTO=0.7\n+ KP=200u)\n.end\n"
    )

    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )

    comparison = data["comparison"]
    assert comparison["directives_removed"] == [".model MYN NMOS(VTO=0.7 KP=100u)"]
    assert comparison["directives_added"] == [".model MYN NMOS(VTO=0.7 KP=200u)"]


async def test_instance_parameter_change_is_a_component_change(state_no_sim, work_dir):
    """An instance's parameters are part of what it is: a MOSFET widened from
    10u to 20u is changed, though its model name is the same."""
    ref = _write(work_dir, "ref.cir", "* m\nM1 d g 0 0 NMOS l=1u w=10u\n.end\n")
    deck = _write(work_dir, "cand.cir", "* m\nM1 d g 0 0 NMOS l=1u w=20u\n.end\n")

    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )

    assert data["comparison"]["components_changed"] == [
        {"reference": "M1", "before": "NMOS l=1u w=10u", "after": "NMOS l=1u w=20u"}
    ]


async def test_only_the_exporter_boilerplate_is_normalized(state_no_sim, work_dir):
    """``.backanno`` and the install's own ``standard.*`` library are dropped;
    a library the author added is a directive like any other."""
    ref = _write(work_dir, "ref.cir", "* m\nR1 a 0 1k\n.end\n")
    deck = _write(
        work_dir,
        "cand.cir",
        "* m\nR1 a 0 1k\n"
        ".lib C:\\Program Files\\ADI\\LTspice\\lib\\cmp\\standard.bjt\n"
        ".lib models/opamps.lib\n.backanno\n.end\n",
    )

    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )

    assert data["comparison"]["directives_added"] == [".lib models/opamps.lib"]
    assert "directives_removed" not in data["comparison"]


@pytest.mark.parametrize("mode", ["equivalence", "structural_diff"])
async def test_asc_reference_without_ltspice_fails_the_compare(
    state_no_sim, work_dir, asc_symbols, mode
):
    """With no exporter there is no netlist to compare against. The compare
    stage fails and says why, rather than diffing a schematic's attributes
    against a netlist's cards."""
    deck = _write(work_dir, "cand.cir", _AMP_BY_HAND)
    ref = _write(work_dir, "amp.asc", fake_netlister.amp_asc())

    data = await _run(state_no_sim, path=str(deck), reference=str(ref), compare_mode=mode)

    assert "comparison" not in data
    assert [f["stage"] for f in data["failures"]] == ["compare"]
    assert "LTspice" in data["failures"][0]["error"]
    assert data["outcome"] == "partial"


async def test_a_failure_does_not_hide_a_check_asked_for_that_did_not_run(
    state_no_sim, work_dir, asc_symbols
):
    """The hint leads with the failure, and still names the check asked for
    that was skipped, which is the other reason the outcome is partial."""
    deck = _write(work_dir, "cand.cir", _AMP_BY_HAND)
    ref = _write(work_dir, "amp.asc", fake_netlister.amp_asc())
    result = await dispatch(
        state_no_sim,
        "verify_circuit",
        {
            "path": str(deck),
            "checks": ["syntax", "export", "compare"],
            "compare": {"reference": str(ref)},
        },
    )
    data = _assert_schema(result)
    assert [f["stage"] for f in data["failures"]] == ["compare"]
    assert data["outcome"] == "partial"
    assert data["hint"].startswith("compare failed:"), data["hint"]
    assert "export (not applicable to a netlist file)" in data["hint"], data["hint"]


async def test_asc_text_reference_is_refused(exporting_state, work_dir):
    """Schematic text pasted as the reference has no path to export from, and
    lexed as SPICE it is nonsense; the compare fails and names the fix."""
    deck = _write(work_dir, "cand.cir", _AMP_BY_HAND)

    data = await _run(
        exporting_state,
        path=str(deck),
        reference=fake_netlister.amp_asc(),
        compare_mode="structural_diff",
    )

    assert "comparison" not in data
    assert [f["stage"] for f in data["failures"]] == ["compare"]
    assert ".asc" in data["failures"][0]["error"]


def test_structural_compare_refuses_a_schematic(work_dir):
    """The shared compare entry point takes netlists only; a schematic handed
    to it directly is a failure, never a diff of mismatched representations."""
    ref = _write(work_dir, "amp.asc", fake_netlister.amp_asc())
    deck = _write(work_dir, "cand.cir", _AMP_BY_HAND)

    comparison, _findings, failure, _warnings = vc.compare_structural(ref, deck)

    assert comparison is None
    assert failure is not None and "amp.asc" in failure["error"]


# ---------------------------------------------------------------------------
# ID-28: escaping include denied and never read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["absolute", "parent-relative"])
async def test_escaping_include_denied_no_read(state_no_sim, work_dir, spelling):
    """An include outside the single allowed root (work_dir) is denied and never
    read, whether it names the file outright or climbs to it through ``..``:
    a path is judged by where it lands, not by how it is spelled."""
    outside = work_dir.parent / "outside_roots"
    outside.mkdir(exist_ok=True)
    canary = outside / "canary.lib"
    canary.write_text(".subckt CANARY 1 2\nR9 1 2 1\n.ends\n")
    include = str(canary) if spelling == "absolute" else f"../{outside.name}/canary.lib"

    deck = _write(
        work_dir,
        "cand.cir",
        f"* c\nX1 in out CANARY\nR1 in out 1k\n.include {include}\n.end\n",
    )
    ref = _write(work_dir, "ref.cir", "* r\nR1 in out 1k\n.end\n")

    data = await _run(state_no_sim, path=str(deck), reference=str(ref), checks=["compare"])
    denied = [f for f in data.get("findings", []) if f["rule_id"] == "path_denied"]
    assert denied, "the escaping include must surface a path_denied finding"
    assert include in denied[0]["subject"]
    assert denied[0]["at"]["file"] == str(deck)
    # NO read: the CANARY subckt was never loaded, so it stays unresolved.
    unresolved = {u["name"].upper() for u in data["comparison"]["unresolved_subckts"]}
    assert "CANARY" in unresolved


@pytest.mark.parametrize("separator", ["/", "\\"], ids=["slash", "backslash"])
async def test_parent_relative_include_inside_the_roots_is_read(state_no_sim, work_dir, separator):
    """``.include ../models/x.lib`` from a deck in a subfolder names a file
    inside the sandbox; the run path stages it, so the compare must read it
    rather than report it as resolving outside the allowed roots."""
    models = work_dir / "models"
    models.mkdir()
    (models / "parts.lib").write_text(".subckt SHARED 1 2\nR9 1 2 1\n.ends\n")
    decks = work_dir / "decks"
    decks.mkdir()
    include = separator.join(["..", "models", "parts.lib"])
    body = f"* c\nX1 in out SHARED\nR1 in out 1k\n.include {include}\n.end\n"
    deck = _write(decks, "cand.cir", body)
    ref = _write(decks, "ref.cir", body)

    data = await _run(state_no_sim, path=str(deck), reference=str(ref), checks=["compare"])

    assert not [f for f in data.get("findings", []) if f["rule_id"] == "path_denied"], data.get(
        "findings"
    )
    assert "unresolved_subckts" not in data["comparison"]
    assert data["comparison"]["equivalent"] is True


async def test_simulator_library_include_is_read_though_the_sandbox_denies_it(
    config, work_dir, monkeypatch
):
    """The run path and the verify path agree on the simulator's own library.

    Staging accepts a reference into the detected install's library so a MOSFET
    sheet can run at all (LTspice's netlister appends that ``.lib`` itself). If
    only staging accepts it, verify_circuit reports the schematic's own library
    as an unusable include on the one request that asks whether the schematic
    still matches the circuit being simulated.
    """
    install = work_dir.parent / "fake_ltspice_install" / "lib" / "cmp"
    install.mkdir(parents=True, exist_ok=True)
    shipped = install / "standard.mos"
    shipped.write_text(".subckt SHIPPED 1 2\nR9 1 2 1\n.ends\n")
    # The detected install reports its own library dirs; that discovery is the
    # environment, the acceptance of what it reports is what is under test.
    monkeypatch.setattr(
        FakeSim,
        "get_default_library_paths",
        classmethod(lambda _cls: [str(install)]),
        raising=False,
    )
    state = _with_ltspice(config)

    body = f"* c\nX1 in out SHIPPED\nR1 in out 1k\n.lib {shipped}\n.end\n"
    deck = _write(work_dir, "cand.cir", body)
    ref = _write(work_dir, "ref.cir", body)

    data = await _run(state, path=str(deck), reference=str(ref), checks=["compare"])

    assert not [f for f in data.get("findings", []) if f["rule_id"] == "path_denied"]
    assert "unresolved_subckts" not in data["comparison"]
    assert data["comparison"]["equivalent"] is True


# ---------------------------------------------------------------------------
# netlist quality checks (connectivity)
# ---------------------------------------------------------------------------

# 'out' is wired to R1 and to nothing else.
_DANGLING_NODE_DECK = "* stub\nV1 in 0 5\nR1 in out 1k\n.op\n.end\n"
# The .meas names a node the deck never declares — the classic unlabelled-net
# export, where the directive silently measures nothing.
_UNDEFINED_REF_DECK = (
    "* probe\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\n"
    ".meas tran vx FIND V(vref) AT 1m\n.tran 1m\n.end\n"
)
# 'mid' has two terminals but both are capacitor plates, so it reaches ground
# through no DC-conductive element and its operating point is undefined.
_FLOATING_NET_DECK = "* ac coupled\nV1 in 0 5\nC1 in mid 1u\nC2 mid 0 1u\n.op\n.end\n"


async def test_netlist_quality_reports_a_node_with_one_terminal(state_no_sim, work_dir):
    deck = _write(work_dir, "dangling.cir", _DANGLING_NODE_DECK)
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    assert data["checks_run"] == ["quality"]
    dangling = [f for f in data.get("findings", []) if f["rule_id"] == "dangling_node"]
    assert len(dangling) == 1, data["findings"]
    assert "out" in dangling[0]["evidence"]["detail"]
    assert dangling[0]["at"]["file"] == str(deck)
    # Legal SPICE — a deliberately unterminated fragment is a fact the caller
    # weighs, not a fault, so it must not turn the call partial.
    assert dangling[0]["severity"] == "observation"
    assert data["outcome"] == "complete"


async def test_netlist_quality_reports_a_directive_naming_nothing(state_no_sim, work_dir):
    deck = _write(work_dir, "probe.cir", _UNDEFINED_REF_DECK)
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    missing = [f for f in data.get("findings", []) if f["rule_id"] == "undefined_reference"]
    assert len(missing) == 1, data["findings"]
    assert "vref" in missing[0]["evidence"]["detail"]
    assert missing[0]["severity"] == "warning"
    assert data["outcome"] == "partial"


async def test_netlist_quality_reports_a_net_with_no_dc_path_to_ground(state_no_sim, work_dir):
    deck = _write(work_dir, "floating.cir", _FLOATING_NET_DECK)
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    floating = [f for f in data.get("findings", []) if f["rule_id"] == "floating_net"]
    assert len(floating) == 1, data["findings"]
    assert "mid" in floating[0]["evidence"]["detail"]
    assert floating[0]["severity"] == "warning"
    assert data["outcome"] == "partial"


async def test_netlist_quality_reports_a_parameter_given_twice(state_no_sim, work_dir):
    """An instance that names a parameter twice is a fact a reference compare
    used to be the only way to see."""
    deck = _write(
        work_dir,
        "twice.cir",
        "V1 in 0 5\nA1 in 0 0 0 0 out 0 0 SCHMITT Vt=2 Vh=0.5 vt=4.15\nR1 out 0 1k\n.op\n.end\n",
    )
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    twice = [f for f in data.get("findings", []) if f["rule_id"] == "duplicate_parameter"]
    assert len(twice) == 1, data["findings"]
    assert "A1 gives vt 2 times: Vt=2, vt=4.15." in twice[0]["evidence"]["detail"]
    assert twice[0]["at"]["line"] == 2
    assert twice[0]["severity"] == "observation"


async def test_netlist_quality_reports_a_model_or_subcircuit_giving_a_parameter_twice(
    state_no_sim, work_dir
):
    deck = _write(
        work_dir,
        "model_twice.cir",
        "V1 d 0 1\nM1 d d 0 0 NM\nX1 d 0 amp\n"
        ".model NM NMOS(VTO=0.7 KP=100u vto=0.8)\n"
        ".subckt amp a b PARAMS: g=1 G=2\nR1 a b {g}\n.ends amp\n.op\n.end\n",
    )
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    details = [
        f["evidence"]["detail"]
        for f in data.get("findings", [])
        if f["rule_id"] == "duplicate_parameter"
    ]
    assert any("NM gives vto 2 times: VTO=0.7, vto=0.8." in d for d in details), details
    assert any("amp gives g 2 times: g=1, G=2." in d for d in details), details


async def test_netlist_quality_silent_on_a_clean_deck(state_no_sim, work_dir):
    deck = _write(work_dir, "clean.cir", _BASE)
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    assert data["checks_run"] == ["quality"]
    assert "findings" not in data
    assert data["outcome"] == "complete"


# ---------------------------------------------------------------------------
# quality checks (label-island / text-overlap / clean sheet)
# ---------------------------------------------------------------------------

_LABEL_ISLAND_ASC = "Version 4.1\nSHEET 1 880 680\nFLAG 100 100 sig\nFLAG 300 100 sig\n"
_CLEAN_ASC = (
    "Version 4.1\nSHEET 1 880 680\nFLAG 100 100 sig\nWIRE 100 100 300 100\nFLAG 300 100 sig\n"
)
_TEXT_OVERLAP_ASC = (
    "Version 4.1\nSHEET 1 880 680\n"
    "SYMBOL res 400 300 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
    "TEXT 400 300 Left 2 ;note\n"
)


async def test_quality_fires_on_label_island(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "island.asc", _LABEL_ISLAND_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["quality"])
    islands = [f for f in data.get("findings", []) if f["rule_id"] == "label_island"]
    assert len(islands) == 1
    assert islands[0]["subject"] == "sig"
    assert islands[0]["evidence"]["stub_count"] == 2
    assert islands[0]["at"]["file"] == str(asc)
    assert "x" in islands[0]["at"] and "y" in islands[0]["at"]


async def test_quality_silent_on_clean_sheet(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "clean.asc", _CLEAN_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["quality"])
    assert "findings" not in data
    assert data["outcome"] == "complete"


async def test_quality_fires_on_text_overlap(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "overlap.asc", _TEXT_OVERLAP_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["quality"])
    overlaps = [f for f in data.get("findings", []) if f["rule_id"] == "text_in_symbol_body"]
    assert overlaps, "text anchored inside a symbol body should fire"
    for f in overlaps:
        assert f["at"]["file"] == str(asc)
        assert f["subject"]


# Two bus taps on a labelled bus, as on the recorded export/bus_tap, which
# both LTspice builds export; tests/test_recorded_ltspice_schematics.py makes
# the same check of that sheet. The tap's field layout is the one KiCad's
# LTspice importer reads (docs/spicelib_bugs.md, Bug 26).
_BUS_TAP_ASC = (
    "Version 4\nSHEET 1 880 680\nWIRE 0 0 160 0\nFLAG 0 0 D[0:3]\n"
    "BUSTAP 80 0 80 16\nBUSTAP 120 0 120 16\nWIRE 100 100 300 100\n"
)
_PORT_AND_DATA_LABEL_ASC = (
    'Version 4\nSHEET 1 880 680\nWIRE 0 0 160 0\nFLAG 0 0 IN\nIOPIN 0 0 In\nDATAFLAG 80 0 ""\n'
)


async def test_a_record_the_drawing_does_not_read_is_reported(state_no_sim, work_dir, asc_symbols):
    """The drawing skips a record it does not model, so every check built on
    it runs without that record; the reply says which, how many and where."""
    asc = _write(work_dir, "bus.asc", _BUS_TAP_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["quality"])
    (note,) = [o for o in data["observations"] if "BUSTAP" in o]
    assert "2 BUSTAP records" in note
    assert "line 5" in note


async def test_records_the_drawing_leaves_out_on_purpose_are_not_reported(
    state_no_sim, work_dir, asc_symbols
):
    """A port's direction and a data label are known records with nothing to
    trace, so leaving them out of the drawing is not a gap in any check."""
    asc = _write(work_dir, "ports.asc", _PORT_AND_DATA_LABEL_ASC)
    data = await _run(state_no_sim, path=str(asc), checks=["quality"])
    assert [o for o in data.get("observations", []) if "IOPIN" in o or "DATAFLAG" in o] == []


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


async def test_render_svg(state_no_sim, work_dir, asc_symbols, monkeypatch):
    asc = _write(work_dir, "r.asc", _RES_ASC)
    # render.mode="only" skips every check, so the layout checks must not run.
    calls = {"n": 0}
    real_sheet_findings = circuit_checks._sheet_rules  # pyright: ignore[reportPrivateUsage]

    def _counting(view, rules=None):
        calls["n"] += 1
        return real_sheet_findings(view, rules)

    monkeypatch.setattr(circuit_checks, "_sheet_rules", _counting)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "svg"})
    render = data["render"]
    assert render["image_format"] == "svg"
    assert render["path"].endswith(".svg")
    assert Path(render["path"]).is_file()  # noqa: ASYNC240
    assert render["sha256"]
    assert "downscaled" not in render
    # mode="only" skips every check.
    assert "checks_run" not in data
    assert calls["n"] == 0, "render.mode='only' must not run the layout checks"


async def test_render_reports_the_digest_of_the_sheet_it_drew(state_no_sim, work_dir, asc_symbols):
    """Rendering reads the file on disk, and a peer may commit between an edit
    returning and this call running.

    Without the sheet's own digest beside the image, a picture of a revision
    the caller never wrote is indistinguishable from a picture of theirs: the
    render block's 'sha256' is the image's, and the export block's is the
    netlist's. 'source_sha256' is the one a caller compares with the sha256
    edit_schematic handed back.
    """
    asc = _write(work_dir, "digest.asc", _RES_ASC)
    on_disk = hashlib.sha256(asc.read_bytes()).hexdigest()

    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "svg"})
    render = data["render"]
    assert render["source_sha256"] == on_disk
    # Not the image's digest, and not the exported netlist's.
    assert render["source_sha256"] != render["sha256"]

    # A peer's commit changes it, which is the whole point.
    asc.write_text(_RES_ASC.replace("1k", "2k"), encoding="utf-8")
    again = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "svg"})
    assert again["render"]["source_sha256"] != on_disk


async def test_the_digest_names_the_bytes_that_were_drawn(state_no_sim, work_dir, asc_symbols):
    """The provenance rides with the scene, not with a second read of the path.

    A peer committing between the parse and the render is the race the field
    exists to expose. Hashing the file again afterwards reported a revision
    that was never drawn, and reported it as if nothing had happened.
    """
    asc = _write(work_dir, "drawn.asc", _RES_ASC)
    drawn = hashlib.sha256(asc.read_bytes()).hexdigest()
    scene = vc._analyze_scene(asc, state_no_sim, checks=()).scene

    asc.write_text(_RES_ASC.replace("1k", "2k"), encoding="utf-8")
    assert hashlib.sha256(asc.read_bytes()).hexdigest() != drawn

    payload, _, failures, _ = await vc._do_render(
        scene, "asc", vc.VerifyRenderPolicy(format="svg"), asc, state_no_sim
    )
    assert not failures
    assert payload is not None
    assert payload["source_sha256"] == drawn


@needs_raster
async def test_render_png_present(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "rp.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "png"})
    render = data["render"]
    assert render["image_format"] == "png"
    assert render["path"].endswith(".png")
    assert render["width"] and render["height"]


async def test_render_png_forced_absent_declares_the_dependency(
    state_no_sim, work_dir, asc_symbols, raster_dependency_missing
):
    asc = _write(work_dir, "rf.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "png"})
    render = data["render"]
    assert render["image_format"] == "svg"
    assert "resvg-py" in (render["note"] or "")
    render_failures = [f for f in data["failures"] if f["stage"] == "render"]
    assert render_failures, "a PNG request without a rasterizer must declare a per-item failure"
    assert "resvg-py, which ltspice-mcp depends on" in render_failures[0]["error"]
    assert "uv tool install --reinstall ltspice-mcp" in (render_failures[0]["remedy"] or "")


async def test_the_default_format_falling_back_is_not_a_failure(
    state_no_sim, work_dir, asc_symbols, raster_dependency_missing
):
    """PNG is the default, so without a rasterizer every render came back
    partial although the caller asked for no format. The SVG is what the
    server can draw; the note and the headline say why and how to get a PNG."""
    asc = _write(work_dir, "rd.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only"})
    assert data["render"]["image_format"] == "svg"
    assert "failures" not in data
    assert data["outcome"] == "complete"
    assert "resvg-py, which ltspice-mcp depends on" in data["render"]["note"]
    assert "uv tool install --reinstall ltspice-mcp" in data["hint"]


async def test_render_png_without_native_cairo_blames_the_library(
    state_no_sim, work_dir, asc_symbols, raster_native_missing
):
    """With cairosvg installed and libcairo absent, the failure names the
    native library. The remedy offers reinstalling, which brings back resvg-py,
    whose rasterizer needs no native library, then the library for the
    platform the server runs on."""
    asc = _write(work_dir, "rn.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "png"})
    assert data["render"]["image_format"] == "svg"
    (failure,) = [f for f in data["failures"] if f["stage"] == "render"]
    assert "Cairo" in failure["error"]
    assert "not installed" not in failure["error"]
    assert failure["remedy"].startswith("reinstall the server where it runs")
    assert "uv tool install --reinstall ltspice-mcp" in failure["remedy"]
    assert failure["remedy"].endswith(raster.native_library_remedy(sys.platform))
    assert "Cairo" in data["render"]["note"]
    # The headline a structured-only client reads carries it too.
    assert "Cairo" in data["hint"]


def _written_svg(render: dict[str, Any]) -> str:
    """The SVG the render wrote to its path."""
    return Path(render["path"]).read_text(encoding="utf-8")


async def test_an_inline_svg_request_returns_the_markup(state_no_sim, work_dir, asc_symbols):
    """Inline delivery of an SVG returns the drawing itself: its markup in
    render.svg, which a structured-aware client reads."""
    asc = _write(work_dir, "ri.asc", _RES_ASC)
    result = await handle_verify_circuit(
        VerifyCircuitInput.model_validate(
            {
                "path": str(asc),
                "render": {"mode": "only", "format": "svg", "delivery": "inline"},
            }
        ),
        state_no_sim,
    )
    data = _assert_schema(result)
    render = data["render"]
    markup = _written_svg(render)
    assert markup.startswith("<svg")
    assert render["returned_inline"] is True
    assert render["svg"] == markup
    # Once: no image block carries a second copy of the drawing.
    assert result.content == []
    # SVG was what the caller asked for: nothing to explain.
    assert "note" not in render
    assert "failures" not in data
    assert data["outcome"] == "complete"


async def test_an_inline_png_request_without_raster_returns_the_svg(
    state_no_sim, work_dir, asc_symbols, raster_dependency_missing
):
    asc = _write(work_dir, "rj.asc", _RES_ASC)
    data = await _run(
        state_no_sim,
        path=str(asc),
        render={"mode": "only", "format": "png", "delivery": "both"},
    )
    render = data["render"]
    assert render["image_format"] == "svg"
    assert render["returned_inline"] is True
    assert render["svg"] == _written_svg(render)
    note = render["note"] or ""
    # Why the PNG could not be made, then what came back in its place.
    assert "resvg-py, which ltspice-mcp depends on" in note
    assert "render.svg" in note


async def test_artifact_delivery_returns_no_markup(state_no_sim, work_dir, asc_symbols):
    # Nothing inline was asked for: the drawing is only on disk.
    asc = _write(work_dir, "ra.asc", _RES_ASC)
    result = await handle_verify_circuit(
        VerifyCircuitInput.model_validate(
            {"path": str(asc), "render": {"mode": "only", "format": "svg"}}
        ),
        state_no_sim,
    )
    data = _assert_schema(result)
    assert "returned_inline" not in data["render"]
    assert "svg" not in data["render"]
    assert "note" not in data["render"]
    # No image block: the server adds the reply's one text block.
    assert result.content == []


def _names(directory: Path) -> set[str]:
    return {entry.name for entry in directory.iterdir()} if directory.exists() else set()


def _drawings_aged(renders: Path, ages_s: dict[str, float]) -> None:
    """Earlier drawings in ``renders``, each last written ``ages_s`` ago."""
    renders.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for name, age in ages_s.items():
        drawing = renders / name
        drawing.write_bytes(b"<svg/>")
        os.utime(drawing, (now - age, now - age))


async def test_a_render_is_written_to_the_per_user_render_folder(
    state_no_sim, work_dir, asc_symbols
):
    """A drawing belongs to no working directory. It was written into the
    server's working-directory store, so a server started in one project
    collected drawings of sheets in others."""
    asc = _write(work_dir, "rw.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "svg"})
    drawing = Path(data["render"]["path"])
    assert drawing.parent == Store.renders_dir()
    assert drawing.name in _names(Store.renders_dir())
    assert _names(state_no_sim.store.root / "verify") == set()


async def test_a_render_deletes_drawings_a_week_old(
    state_no_sim, work_dir, asc_symbols, tmp_path, monkeypatch
):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path / "home"))
    _drawings_aged(
        Store.renders_dir(),
        {"old.svg": RENDER_RETENTION_S + 60, "recent.svg": RENDER_RETENTION_S - 3600},
    )
    asc = _write(work_dir, "ro.asc", _RES_ASC)
    data = await _run(state_no_sim, path=str(asc), render={"mode": "only", "format": "svg"})
    assert _names(Store.renders_dir()) == {"recent.svg", Path(data["render"]["path"]).name}


@needs_raster
async def test_inline_png_is_delivered(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "rk.asc", _RES_ASC)
    result = await handle_verify_circuit(
        VerifyCircuitInput.model_validate(
            {"path": str(asc), "render": {"mode": "only", "delivery": "inline"}}
        ),
        state_no_sim,
    )
    data = _assert_schema(result)
    assert data["render"]["returned_inline"] is True
    assert "svg" not in data["render"]
    assert [c.mime_type for c in result.content if c.type == "image"] == ["image/png"]


@needs_raster
async def test_render_max_pixels_downscales(state_no_sim, work_dir, asc_symbols):
    asc = _write(work_dir, "rd.asc", _RES_ASC)
    data = await _run(
        state_no_sim,
        path=str(asc),
        render={"mode": "only", "format": "png", "scale": 3.0, "max_pixels": 100},
    )
    render = data["render"]
    assert render["downscaled"] is True
    assert render["width"] * render["height"] <= 100 * 4  # bounded near the cap


# ---------------------------------------------------------------------------
# export — managed (non-destructive) and sidecar (in-place + diff)
# ---------------------------------------------------------------------------

_NEW_NET = "* exported\nR1 in out 1k\nR2 out 0 2k\nV1 in 0 5\n.end\n"
_PRIOR_NET = "* exported\nR1 in out 1k\nV1 in 0 5\n.end\n"


def _fake_exporter(_cls, asc_path, timeout=0):
    net = Path(asc_path).with_suffix(".net")
    net.write_text(_NEW_NET)
    return net


async def test_the_default_export_writes_nothing_beside_the_sheet(
    config, work_dir, asc_symbols, monkeypatch
):
    """A check changes nothing in the caller's folder unless asked to: the
    default export is a copy in the server's own folder, and a .net already
    beside the sheet is left as it was."""
    monkeypatch.setattr(vc, "_create_netlist", _fake_exporter)
    state = _with_ltspice(config)
    asc = _write(work_dir, "d.asc", _RES_ASC)
    theirs = _write(work_dir, "d.net", _PRIOR_NET)

    data = await _run(state, path=str(asc), checks=["export"])

    assert data["export"]["ok"] is True
    assert data["export"]["destination"] == "managed"
    assert ".ltspice-mcp" in data["export"]["netlist"]
    assert theirs.read_text() == _PRIOR_NET
    # Nothing new beside the sheet; the server's own folder holds the copy.
    assert {path.name for path in work_dir.iterdir()} - {".ltspice-mcp"} == {"d.asc", "d.net"}


async def test_a_failed_sidecar_export_names_the_mode_that_writes_nothing_beside_it(
    config, work_dir, asc_symbols, monkeypatch
):
    """A schematic in a folder the user cannot write (LTspice's bundled examples
    under Program Files) cannot take a sidecar; the managed export can."""

    def refused(_cls, asc_path, timeout=0):
        raise PermissionError(
            f"[Errno 13] Permission denied: '{Path(asc_path).with_suffix('.net')}'"
        )

    monkeypatch.setattr(vc, "_create_netlist", refused)
    state = _with_ltspice(config)
    asc = _write(work_dir, "ro.asc", _RES_ASC)

    data = await _run(state, path=str(asc), checks=["export"], export_to="sidecar")

    (failure,) = data["failures"]
    assert failure["stage"] == "export"
    assert "export_to='managed'" in failure["remedy"]


class TestAReplyWithoutAComparisonSaysWhy:
    """``comparison`` is left out whenever compare did not produce one, so the
    reply says why in a field with content: a ``checks_skipped`` row or a
    ``failures`` row, never silence."""

    async def test_no_reference_is_a_skipped_check(self, state_no_sim, work_dir):
        deck = _write(work_dir, "rc.cir", "* rc\nR1 a 0 1k\n.op\n.end\n")
        data = await _run(state_no_sim, path=str(deck))
        assert "comparison" not in data
        assert {"check": "compare", "reason": "no reference supplied"} in data["checks_skipped"]

    async def test_a_reference_compared_is_a_check_that_ran(self, state_no_sim, work_dir):
        deck = _write(work_dir, "rc.cir", "* rc\nR1 a 0 1k\n.op\n.end\n")
        data = await _run(state_no_sim, path=str(deck), reference=str(deck), checks=["compare"])
        assert "compare" in data["checks_run"]
        assert data["comparison"]["equivalent"] is True

    async def test_an_export_that_ran_and_wrote_nothing_is_named_as_such(
        self, config, work_dir, asc_symbols, monkeypatch
    ):
        """Two facts once read the same: an export that never ran and one that ran
        and failed. The second has its failure row, and the skipped compare says
        which of the two it was."""

        def refused(_cls, asc_path, timeout=0):
            raise PermissionError(f"[Errno 13] Permission denied: '{asc_path}'")

        monkeypatch.setattr(vc, "_create_netlist", refused)
        state = _with_ltspice(config)
        asc = _write(work_dir, "ro.asc", _RES_ASC)
        reference = _write(work_dir, "ref.cir", "* ref\nR1 a 0 1k\n.end\n")

        data = await _run(
            state, path=str(asc), reference=str(reference), checks=["export", "compare"]
        )

        assert "comparison" not in data
        assert [failure["stage"] for failure in data["failures"]] == ["export"]
        assert {
            "check": "compare",
            "reason": "the export ran and wrote no netlist to compare",
        } in data["checks_skipped"]


async def test_managed_export_is_non_destructive(config, work_dir, asc_symbols, monkeypatch):
    monkeypatch.setattr(vc, "_create_netlist", _fake_exporter)
    state = _with_ltspice(config)
    asc = _write(work_dir, "m.asc", _RES_ASC)
    data = await _run(state, path=str(asc), checks=["export"], export_to="managed")
    assert data["export"]["ok"] is True
    assert data["export"]["destination"] == "managed"
    assert data["export"]["sha256"]
    # The caller's own sidecar .net is untouched by a managed export.
    assert not (work_dir / "m.net").exists()
    assert ".ltspice-mcp" in data["export"]["netlist"]


async def test_a_managed_export_reports_what_changed_since_the_previous_one(
    config, work_dir, asc_symbols, monkeypatch
):
    """The default export writes nothing beside the sheet, so it compares with
    the copy the server kept of the previous one, as a sidecar export compares
    with the .net it replaces."""
    exports = iter([_PRIOR_NET, _NEW_NET])

    def exporter(_cls, asc_path, timeout=0):
        net = Path(asc_path).with_suffix(".net")
        net.write_text(next(exports))
        return net

    monkeypatch.setattr(vc, "_create_netlist", exporter)
    state = _with_ltspice(config)
    asc = _write(work_dir, "m.asc", _RES_ASC)

    first = await _run(state, path=str(asc), checks=["export"])
    assert first["export"]["destination"] == "managed"
    assert "diff_vs_prior" not in first["export"]  # nothing was exported before

    second = await _run(state, path=str(asc), checks=["export"])
    diff = second["export"]["diff_vs_prior"]
    assert diff is not None
    assert diff["components_added"] == ["R2"]
    assert not (work_dir / "m.net").exists()


async def test_sidecar_export_writes_in_place_with_diff(
    config, work_dir, asc_symbols, monkeypatch
):
    monkeypatch.setattr(vc, "_create_netlist", _fake_exporter)
    state = _with_ltspice(config)
    asc = _write(work_dir, "s.asc", _RES_ASC)
    prior = _write(work_dir, "s.net", _PRIOR_NET)  # a prior sidecar to diff against

    data = await _run(state, path=str(asc), checks=["export"], export_to="sidecar")
    assert data["export"]["destination"] == "sidecar"
    assert data["export"]["netlist"] == str(prior)  # overwrote the sidecar in place
    assert prior.read_text() == _NEW_NET
    diff = data["export"]["diff_vs_prior"]
    assert diff is not None
    assert "R2" in diff["components_added"]


# ---------------------------------------------------------------------------
# render argument spellings
# ---------------------------------------------------------------------------


def test_render_true_is_the_default_policy():
    args = VerifyCircuitInput.model_validate({"path": "x.asc", "render": True})
    assert args.render is not None
    assert args.render.mode == "with_checks"
    assert args.render.format == "png"
    assert args.render.delivery == "artifact"


def test_advertised_delivery_states_the_inline_cost():
    """The advertised copy of render.delivery must say what an inline image costs.

    The choice is paid on every later turn (the image stays in context), and
    the bare enum gave a caller no reason to prefer the default: one caller
    asked for 'both' on every post-edit verify, and the three images came to
    86% of everything that session read back.
    """
    from ltspice_mcp.tools import registry

    defs, _ = registry.get_tools()
    schema = next(d for d in defs if d.name == "verify_circuit").input_schema
    delivery = schema["$defs"]["VerifyRenderPolicy"]["properties"]["delivery"]
    text = delivery.get("description") or ""
    assert "tokens" in text and "artifact" in text, text


def test_render_false_and_none_skip_the_drawing():
    assert VerifyCircuitInput.model_validate({"path": "x.asc", "render": False}).render is None
    assert VerifyCircuitInput.model_validate({"path": "x.asc", "render": None}).render is None
    assert VerifyCircuitInput.model_validate({"path": "x.asc"}).render is None


def test_render_object_still_validates_and_overrides():
    args = VerifyCircuitInput.model_validate(
        {"path": "x.asc", "render": {"mode": "only", "format": "svg"}}
    )
    assert args.render is not None
    assert args.render.mode == "only"
    assert args.render.format == "svg"


def test_render_bad_mode_error_enumerates_the_modes():
    with pytest.raises(ValidationError) as excinfo:
        VerifyCircuitInput.model_validate({"path": "x.asc", "render": {"mode": "always"}})
    detail = compact_validation_error(excinfo.value)
    assert "with_checks" in detail
    assert "only" in detail


def test_render_scalar_refusal_names_the_accepted_spellings():
    with pytest.raises(ValidationError) as excinfo:
        VerifyCircuitInput.model_validate({"path": "x.asc", "render": "png"})
    detail = compact_validation_error(excinfo.value)
    assert "with_checks" in detail
    assert "only" in detail
    assert "true" in detail


def test_render_boolean_is_advertised_in_the_json_schema():
    schema = VerifyCircuitInput.model_json_schema()
    advertised = repr(schema["properties"]["render"]) + repr(schema.get("$defs", {}))
    assert "boolean" in advertised


def test_api_types_exports_the_models_errors_name():
    from ltspice_mcp.api import types as api_types

    # Asserted against the classes the two tools' own fields validate against;
    # an identity check against the module the export came from would hold no
    # matter which class had been re-exported there.
    assert api_types.VerifyRenderPolicy is _model_of(VerifyCircuitInput, "render")
    assert api_types.VerifyCompareSpec is _model_of(VerifyCircuitInput, "compare")
    # Both tools take the same compare spec: one comparison, one shape.
    assert api_types.VerifyCompareSpec is _model_of(EditSchematicInput, "compare")
    # RenderPolicy is exported as the base VerifyRenderPolicy subclasses; only
    # verify_circuit takes a render, so no tool field validates against it.
    assert issubclass(api_types.VerifyRenderPolicy, api_types.RenderPolicy)
    for name in api_types.__all__:
        assert getattr(api_types, name, None) is not None, name


def test_the_exported_policy_models_are_accepted_by_their_tool():
    """An exported argument model must validate on the field it is exported for.

    verify_circuit takes VerifyRenderPolicy, a SUBCLASS of the shared
    RenderPolicy, and a parent instance is not a child instance — so passing a
    base RenderPolicy is rejected by pydantic. Exporting only the base under
    the verify_circuit heading pointed callers at the one type that tool
    cannot take, and never exported the one it can.
    """
    from ltspice_mcp.api import types as api_types

    verify = api_types.VerifyCircuitInput(
        path="divider.asc",
        render=api_types.VerifyRenderPolicy(format="svg"),
        compare=api_types.VerifyCompareSpec(reference="ref.cir"),
    )
    assert verify.render is not None and verify.render.format == "svg"
    assert verify.compare is not None and verify.compare.reference == "ref.cir"

    edit = api_types.EditSchematicInput.model_validate(
        {
            "path": "divider.asc",
            "ops": [{"op": "add_net_label", "net": "vout", "pin": "R1.2"}],
            "compare": api_types.VerifyCompareSpec(reference="ref.cir"),
        }
    )
    assert edit.compare is not None and edit.compare.reference == "ref.cir"


class TestRenderAndCompareArguments:
    """What this tool accepts for `render` and `compare`, on the resolved value.

    Both tools that compare take the same model — literally the same class, so
    they cannot drift — and a tool that needs more subclasses it, which is why
    only this one advertises the two comparison modes and the render policy's
    delivery and mode.
    """

    @staticmethod
    def _verify(**kwargs: Any) -> VerifyCircuitInput:
        return VerifyCircuitInput.model_validate({"path": "deck.cir", **kwargs})

    def test_no_arguments_render_nothing_and_compare_nothing(self):
        args = self._verify()
        assert args.render is None
        assert args.compare is None

    @pytest.mark.parametrize(
        ("payload", "field", "expected"),
        [
            ({"render": True}, "format", "png"),
            ({"render": {"format": "svg"}}, "format", "svg"),
            ({"render": {"scale": 2.0}}, "scale", 2.0),
            ({"render": {"max_pixels": 100_000}}, "max_pixels", 100_000),
            ({"render": {"mode": "only"}}, "mode", "only"),
            ({"render": {"delivery": "inline"}}, "delivery", "inline"),
        ],
    )
    def test_render_policy_spellings(self, payload: dict[str, Any], field: str, expected: Any):
        policy = self._verify(**payload).render
        assert policy is not None
        assert getattr(policy, field) == expected

    def test_false_and_omitted_both_draw_nothing(self):
        assert self._verify(render=False).render is None
        assert self._verify().render is None

    def test_the_compare_object_carries_every_control(self):
        spec = self._verify(
            compare={
                "reference": "golden.cir",
                "mode": "structural_diff",
                "anchors": ["out", "vdd"],
                "rtol": 1e-3,
            }
        ).compare
        assert spec is not None
        assert spec.reference == "golden.cir"
        assert spec.mode == "structural_diff"
        assert spec.anchors == ["out", "vdd"]
        assert spec.rtol == 1e-3

    @pytest.mark.parametrize(
        "payload",
        [
            {"render": "yes"},
            {"render": {"mode": "sideways"}},
            {"compare": {"rtol": 1e-3}},
        ],
        ids=["not-a-policy", "unknown-mode", "no-reference"],
    )
    def test_refused_spellings(self, payload: dict[str, Any]):
        with pytest.raises(ValidationError):
            self._verify(**payload)

    @pytest.mark.parametrize(
        ("tool", "field", "shared"),
        [
            (EditSchematicInput, "compare", CompareSpec),
            (VerifyCircuitInput, "compare", CompareSpec),
            (VerifyCircuitInput, "render", RenderPolicy),
        ],
    )
    def test_the_two_tools_share_one_argument_model(
        self, tool: type[Any], field: str, shared: type
    ):
        """Not "the same fields" — literally the same class, so they cannot drift.

        A tool that needs more subclasses the shared model, so the shared half
        stays one declaration and the extra half is visibly that tool's own.
        """
        assert issubclass(_model_of(tool, field), shared)


class FakeXyce(XyceSimulator):
    """A Xyce install: a family the validator declares no rules for."""

    spice_exe: typing.ClassVar[list[str]] = ["/fake/path/Xyce"]


async def test_a_family_with_no_validator_rules_gets_the_neutral_checks_and_says_so(
    config, work_dir
):
    """A session whose default simulator is Xyce had its decks checked against
    LTspice's rules, so a .meas named 'q' was a finding Xyce does not have. The
    check now runs the dialect-neutral rules for a family the capability table
    declares no validator rules for, and the reply names the declared gap."""
    deck = work_dir / "rc.cir"
    deck.write_text(
        "* rc\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n"
        ".meas tran q FIND V(out) AT 0.5m\n.end\n"
    )
    with_ltspice = await _run(_with_ltspice(config), path=str(deck), checks=["syntax"])
    assert [f["at"]["line"] for f in with_ltspice["findings"]] == [6]

    state = SessionState.create(config, available={"xyce": FakeXyce})
    data = await _run(state, path=str(deck), checks=["syntax"])

    assert data["checks_run"] == ["syntax"]
    assert "findings" not in data
    assert any(
        note.startswith("syntax: No validator rules for Xyce are declared")
        for note in data["observations"]
    ), data["observations"]


# A deck whose subcircuit body lives in an included file. verify_circuit reads
# the one file it is given, so it cannot see that the body ties its port to
# ground; a run reads its staged includes and can (test_run_checks.py pins the
# run's half of this difference).
_INCLUDE_MAIN = ".include sub.lib\nC1 a 0 1n\nR2 a b 1k\nX1 b mysub\n.op\n.end\n"
_INCLUDE_SUB = ".subckt mysub p\nR1 p 0 1k\n.ends\n"


async def test_quality_reads_one_file_so_it_states_an_included_subcircuit_not_read(
    state_no_sim, work_dir
):
    """A subcircuit defined in a file the check did not read may tie its port
    to ground, so no floating net is reported through it; the check states which
    subcircuits it did not read instead of guessing."""
    _write(work_dir, "sub.lib", _INCLUDE_SUB)
    deck = _write(work_dir, "main.cir", _INCLUDE_MAIN)
    data = await _run(state_no_sim, path=str(deck), checks=["quality"])
    findings = data.get("findings", [])
    assert [f for f in findings if f["rule_id"] == "floating_net"] == [], findings
    not_read = [f for f in findings if f["rule_id"] == "subcircuit_not_read"]
    assert len(not_read) == 1, findings
    assert not_read[0]["severity"] == "observation"
    assert not_read[0]["evidence"]["subcircuit"] == "mysub"
    assert not_read[0]["at"] == {"file": str(deck), "line": 4}
