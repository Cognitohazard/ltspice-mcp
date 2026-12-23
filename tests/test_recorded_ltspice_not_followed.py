"""What LTspice was recorded doing that the server does not say yet.

Each recorded fact has a test that passes: it reads the recording. The test
beside it asks the server the same question and is a strict expected failure
whose reason states the fact, so it fails the suite once the server answers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from ltspice_mcp.lib import guide, sheet_results
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_lex import definition_rule
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import dispatched
from tests.ltspice_recorder import INPUTS

PRODUCERS = {
    "ltspice26": Producer("ltspice", "LTspice 26.1.1 for Windows", None),
    "ltspice17": Producer("ltspice", "Linear Technology Corporation LTspice XVII", None),
}


def _log(build: str, case_id: str) -> str:
    return read_spice_text(rec.recorded(build, f"{case_id}.log"))


def _exit_code(build: str, case_id: str) -> int:
    return rec.entry(build, case_id)["exit_code"]


async def _findings(state: SessionState, work_dir: Path, case_id: str) -> list[dict[str, Any]]:
    """What ``verify_circuit`` finds in a recorded input."""
    case = rec.CASES.case(case_id)
    for name in [case.source, *case.extra]:
        (work_dir / Path(name).name).write_bytes((INPUTS / name).read_bytes())
    reply = await dispatched(state, "verify_circuit", path=str(work_dir / Path(case.source).name))
    return reply.get("findings", [])


# --------------------------------------------------------------------------
# A frequency response analysis that crosses 0 dB in the megahertz range
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "hertz"),
    [
        ("raw/fra_crossover_hz", 15.9),
        pytest.param(
            "raw/fra_crossover_mhz",
            15.9e6,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "LTspice 26 prints F(0dB) = 15.900 Megahertz, and the server reads no "
                    "margin from that line"
                ),
            ),
        ),
    ],
)
def test_the_crossover_of_a_frequency_response_analysis_is_read(
    case_id: str, hertz: float, tmp_path: Path
):
    unit = "Megahertz" if hertz > 1e6 else "Hz"
    assert re.search(rf"F\(0dB\) = 15\.9(00)? {unit},", _log("ltspice26", case_id))
    margins = rec.decode_log("ltspice26", case_id, tmp_path).value("fra_margins")
    (margin,) = margins or [{"crossover_hz": None}]
    assert margin["crossover_hz"] == pytest.approx(hertz)


# --------------------------------------------------------------------------
# One subcircuit name defined more than once, outside two at the top level
# --------------------------------------------------------------------------

Place = Literal["deck", "nested", "include"]

#: Where each deck's definitions are, how many it has, and the resistance of
#: the last in reading order.
DEFINED_TWICE: dict[str, tuple[Place, int, float]] = {
    "deck/subckt_twice_inside_body": ("nested", 2, 2000.0),
    "deck/subckt_three_times": ("deck", 3, 3000.0),
    "deck/subckt_twice_in_library": ("include", 2, 2000.0),
    "deck/subckt_twice_deck_then_include": ("include", 2, 2000.0),
    "deck/subckt_twice_include_then_deck": ("include", 2, 2000.0),
    "deck/subckt_twice_nested_include": ("include", 2, 2000.0),
}


@pytest.mark.parametrize("case_id", sorted(DEFINED_TWICE))
def test_ltspice_26_refuses_a_second_definition_and_xvii_runs_the_last(
    case_id: str, tmp_path: Path
):
    assert _exit_code("ltspice26", case_id) == 1
    assert "There is more than one sub-circuit definition with this name" in _log(
        "ltspice26", case_id
    )
    _, _, last = DEFINED_TWICE[case_id]
    assert rec.operating_point("ltspice17", case_id, tmp_path)["v(in)"] == pytest.approx(last)


@pytest.mark.parametrize(
    ("build", "choice"),
    [
        pytest.param(
            "ltspice26",
            "refused",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "LTspice 26 refuses a second definition in these places too, and the "
                    "server calls it not recorded"
                ),
            ),
        ),
        pytest.param(
            "ltspice17",
            "last",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "XVII runs the last definition in reading order in these places too, and "
                    "the server calls it not recorded"
                ),
            ),
        ),
    ],
)
@pytest.mark.parametrize("case_id", sorted(DEFINED_TWICE))
def test_the_server_knows_which_definition_a_build_keeps(build: str, choice: str, case_id: str):
    place, count, _ = DEFINED_TWICE[case_id]
    assert definition_rule(PRODUCERS[build]).choice(place, count) == choice


# --------------------------------------------------------------------------
# Cards a build refuses
# --------------------------------------------------------------------------


@pytest.mark.parametrize("letter", ["r", "c", "l"])
def test_a_value_given_twice_on_one_card_stops_ltspice_26_alone(letter: str):
    case_id = f"deck/card_{letter}_value_and_keyed"
    assert _exit_code("ltspice26", case_id) == 1
    assert "Unknown parameter" in _log("ltspice26", case_id)
    assert _exit_code("ltspice17", case_id) == 0
    assert "Unknown parameter" in _log("ltspice17", case_id)


def test_both_builds_refuse_a_behavioural_source_with_a_voltage_and_a_current():
    assert [_exit_code(build, "deck/bsource_v_and_i") for build in rec.BUILDS] == [1, 1]


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param(
            "deck/card_r_value_and_keyed",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "LTspice 26 refuses R1 a 0 1k R=2k (Unknown parameter), and "
                    "verify_circuit finds nothing; it reports the C and L forms"
                ),
            ),
        ),
        "deck/card_c_value_and_keyed",
        "deck/card_l_value_and_keyed",
        pytest.param(
            "deck/bsource_v_and_i",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "both builds refuse a B source given V= and I=, and verify_circuit "
                    "finds nothing"
                ),
            ),
        ),
    ],
)
async def test_verify_circuit_reports_a_card_a_build_refuses(
    case_id: str, state_no_sim: SessionState, work_dir: Path
):
    found = await _findings(state_no_sim, work_dir, case_id)
    assert [f["rule_id"] for f in found if f["severity"] == "error"] != []


@pytest.mark.parametrize("case_id", ["deck/repeat_in_subckt_body", "deck/repeat_differs_in_case"])
async def test_both_builds_refuse_a_repeated_reference_the_server_warns_of(
    case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """Two cards of one reference inside a subcircuit, and two whose names
    differ only in letter case, are refused like two of one spelling at the
    top level."""
    assert [_exit_code(build, case_id) for build in rec.BUILDS] == [1, 1]
    assert "Instance with that name already defined" in _log("ltspice26", case_id)
    assert "Multiple instances of" in _log("ltspice17", case_id)
    found = await _findings(state_no_sim, work_dir, case_id)
    assert [f["rule_id"] for f in found] == ["shared_reference"]


# --------------------------------------------------------------------------
# A .save pattern inside a subcircuit
# --------------------------------------------------------------------------

_WILDCARD = "raw/save_subckt_wildcard"


def _lint_wildcard(build: str, measure: str = "") -> set[str]:
    text = read_spice_text(INPUTS / f"{_WILDCARD}.cir").replace(".op\n", f"{measure}.op\n")
    path = INPUTS / f"{_WILDCARD}.cir"
    found = lint_deck(text, path, "ltspice", "ltspice", reader=PRODUCERS[build])
    return {f["rule_id"] for f in found}


def test_ltspice_26_saves_the_nodes_of_the_instance_a_pattern_names(tmp_path: Path):
    assert set(rec.operating_point("ltspice26", _WILDCARD, tmp_path)) == {"v(x1:mid)"}


def test_ltspice_xvii_refuses_the_pattern_and_saves_as_with_no_save(tmp_path: Path):
    assert "Invalid .save command.  Just saving everything..." in _log("ltspice17", _WILDCARD)
    stored = set(rec.operating_point("ltspice17", _WILDCARD, tmp_path))
    assert {"v(in)", "i(v1)"} <= stored
    assert "v(1:mid)" not in stored


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "LTspice 26 stores V(x1:mid) for .save V(x1:*), and the lint says that which signals "
        "a pattern saves is not recorded"
    ),
)
def test_the_lint_knows_what_the_pattern_saves_on_ltspice_26():
    found = _lint_wildcard("ltspice26", ".meas op z find V(x1:mid)\n")
    assert "save-pattern-unrecorded" not in found


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "XVII refuses .save V(x1:*) (Invalid .save command) and saves as with no .save, and the "
        "lint finds nothing"
    ),
)
def test_the_lint_reports_the_pattern_xvii_refuses():
    assert _lint_wildcard("ltspice17") != set()


# --------------------------------------------------------------------------
# A block and a card that both name X1
# --------------------------------------------------------------------------


def test_a_card_x1_beside_a_block_x1_stops_ltspice_26_alone(tmp_path: Path):
    """The export names the block X§X1 on LTspice 26 and XX1 on XVII, and the
    card on the sheet stays X1."""
    case_id = "export/block_and_card_x1"
    assert _exit_code("ltspice26", case_id) == 1
    assert "Instance with that name already defined" in _log("ltspice26", case_id)
    assert _exit_code("ltspice17", case_id) == 0
    assert rec.operating_point("ltspice17", case_id, tmp_path)["v(b)"] == pytest.approx(0.5)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "LTspice 26 refuses the netlist it exports for a sheet with a block X1 and a card X1, "
        "and verify_circuit reports no error in it"
    ),
)
async def test_verify_circuit_reports_a_card_x1_beside_a_block_x1(
    state_no_sim: SessionState, work_dir: Path
):
    netlist = work_dir / "block_and_card_x1.net"
    netlist.write_bytes(rec.recorded("ltspice26", "export/block_and_card_x1.net").read_bytes())
    reply = await dispatched(state_no_sim, "verify_circuit", path=str(netlist))
    found = {f["rule_id"] for f in reply.get("findings", [])}
    assert found & {"shared_reference", "repeated_reference"}


# --------------------------------------------------------------------------
# What LTspice adds to a capacitor or an inductor in a transient
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_transient_starts_with_the_conductance_of_the_operating_point(
    build: str, tmp_path: Path
):
    """Each capacitor sits alone on a source held at 1 V. The point at time 0
    carries 1e-12 S per farad, as an operating point does. At the end of the
    run nothing is left, except that XVII still has 1 A through 1 TF.
    ``.options gfarad=0`` removes it at every point."""
    raw = rec.decode(build, "bench/capacitor_leak_tran", tmp_path).raw
    off = rec.decode(build, "bench/capacitor_leak_tran_gfarad0", tmp_path).raw
    for name, farads in {"C1": 1e-6, "C2": 1.0, "C3": 1e6, "C4": 1e12}.items():
        current = np.real(raw.get_wave(f"I({name})", 0))
        assert current[0] == pytest.approx(1e-12 * farads, rel=1e-6), name
        kept = rec.generation(build) == "xvii" and name == "C4"
        assert current[-1] == (1.0 if kept else 0.0), name
        assert not np.any(off.get_wave(f"I({name})", 0)), name


@pytest.mark.parametrize("build", rec.BUILDS)
def test_dampinductors_changes_nothing_in_a_transient_of_an_inductor_on_a_source(
    build: str, tmp_path: Path
):
    """1 H, 1 MH and 1 TH, each alone on a 1 kHz sine: the current is that of
    the inductance, and ``.options DampInductors=0`` leaves it the same."""
    raws = [
        rec.decode(build, f"bench/inductor_damping_tran{end}", tmp_path).raw
        for end in ("", "_off")
    ]
    times = [np.abs(np.real(raw.get_axis(0))) for raw in raws]
    assert np.array_equal(times[0], times[1])
    omega = 2 * np.pi * 1e3
    for name, henries in {"L1": 1.0, "L2": 1e6, "L3": 1e12}.items():
        with_damping, without = (np.real(raw.get_wave(f"I({name})", 0)) for raw in raws)
        peak = 2 / (omega * henries)
        assert np.max(np.abs(with_damping - without)) < 1e-6 * peak, name
        expected = (1 - np.cos(omega * times[0])) / (omega * henries)
        assert np.max(np.abs(with_damping - expected)) < 1e-4 * peak, name


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "a transient has the capacitor's conductance at time 0 and DampInductors changes "
        "nothing in it, on both builds, and the guide calls both not recorded"
    ),
)
def test_the_guide_says_what_a_transient_adds_to_a_capacitor_and_an_inductor():
    (text,) = [entry.body for entry in guide.sections() if entry.name == "ltspice"]
    assert "A transient is not recorded" not in text
    assert "a transient is not recorded" not in text


# --------------------------------------------------------------------------
# What LTspice 26's window does with results beside a netlist, and with
# another run's (observed in tests/test_ltspice_bridge.py)
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "LTspice 26's window opens the results beside a netlist with Visible Traces when they "
        "were there as the netlist was opened, and the server says this was not checked"
    ),
)
def test_a_reply_says_what_the_window_does_with_results_beside_a_netlist():
    assert "has not been checked" not in sheet_results.NETLIST_WINDOW_UNCHECKED


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "LTspice 26's window never opens another run's .op.raw or .fra_1.raw with Visible "
        "Traces, and the server says this is not recorded"
    ),
)
def test_a_reply_says_what_the_window_does_with_another_runs_results(tmp_path: Path):
    said = sheet_results._left_said(tmp_path / "rc.asc", [tmp_path / "rc.op.raw"])
    assert "has not been recorded" not in said
