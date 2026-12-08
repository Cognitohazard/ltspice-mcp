"""The guide's loop-gain bench (section 'bench-craft'), checked against what
each LTspice build did with it and against ngspice live.

The bench closes an amplifier's loop at DC through an inductor and holds the
inverting input at AC ground with a capacitor. LTspice puts a conductance of
1e-12 S per farad across every capacitor at the operating point, so the
capacitor's value decides whether the DC loop closes on the amplifier or on
that conductance. The recordings are under ``bench/`` (behaviours
``capacitor-leak``, ``inductor-damping`` and ``servo-bench`` in
``inputs/cases.toml``).

Each recorded bench deck is a listing of the guide rendered with the values
below. ``test_each_bench_listing_is_the_deck_that_was_recorded`` fails when a
listing changes; the recorder's tree checks fail when the deck changes without
a new recording. So the guide cannot print other element values, or an
option line, than the ones LTspice was recorded with.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ltspice_mcp.lib import guide, metrics, services
from ltspice_mcp.lib.decoded_raw import DecodedRaw
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.format import parse_spice_value
from ltspice_mcp.lib.recipes import StabilityRecipe
from ltspice_mcp.lib.spice_lex import lex_deck
from ltspice_mcp.lib.trace_names import find_trace
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._ngspice_decks import run_ngspice
from tests.ltspice_recorder import INPUTS

GUIDE_SECTION = "bench-craft"
DUT = "bench/servo_dut.lib"

#: The parameter dictionary each recorded bench was rendered with. The DUT is
#: ``servo_amp`` (gain 1000 at zero input, one pole with CL) or, for the
#: operating point, ``servo_regulator``, whose out is a divider tap of 64k.
AC_VALUES = {
    "DUT_INCLUDE": "servo_dut.lib",
    "VDD": "2",
    "VCM": "1",
    "CL": "1n",
    "TEMP": "27",
    "DUT_INSTANCE": "XA inp inn out vdd servo_amp",
    "POINTS_PER_DECADE": "10",
    "FSTART": "1m",
    "FSTOP": "10Meg",
}
OP_VALUES = {
    "DUT_INCLUDE": "servo_dut.lib",
    "VDD": "5",
    "VCM": "1.2",
    "CL": "1n",
    "TEMP": "27",
    "DUT_INSTANCE": "XA inp inn out vdd servo_regulator",
}

#: Each recorded bench and the listing it renders.
RECORDED_BENCHES = {
    "bench/servo_ac": "ac",
    "bench/servo_ac_balanced": "ac_balanced",
    "bench/servo_op_regulator": "op",
}

#: The values the guide printed for the servo before the recordings showed
#: what LTspice does with them; ``bench/servo_ac_old_values`` is
#: ``bench/servo_ac`` with these.
OLD_SERVO = {"LFB": "1T", "CFB": "1T"}

# What servo_amp's gain and pole give, by hand: a transconductance of
# 1e-4 A / 0.1 V into 1 Meg at zero input, and the pole of 1 Meg with CL.
GAIN = 1e-4 / 0.1 * 1e6
POLE_HZ = 1 / (2 * math.pi * 1e6 * 1e-9)
CROSSOVER_HZ = POLE_HZ * math.sqrt(GAIN**2 - 1)
PHASE_MARGIN_DEG = 180 - math.degrees(math.atan(CROSSOVER_HZ / POLE_HZ))
LOOP_GAIN = "V(out)/V(inp,inn)"


# --------------------------------------------------------------------------
# The guide's listings, rendered as the guide tells an agent to
# --------------------------------------------------------------------------


def _listings() -> dict[str, str]:
    """The guide's SPICE listings, by the comment each begins with."""
    blocks = re.findall(r"```spice\n(.*?)```", guide.read(GUIDE_SECTION), re.S)
    return {block.splitlines()[0]: block for block in blocks}


def _render(listing: str, values: dict[str, str]) -> str:
    text = listing
    for name, value in values.items():
        text = text.replace(f"@{name}@", value)
    assert "@" not in re.sub(r"@\w+\[\w+\]", "", text), text  # ngspice's @m1[gm] stays
    return text


def _cards(text: str) -> list[str]:
    """What a simulator reads of a deck: each card's words, comments left out."""
    return [
        " ".join(card.body.split())
        for card in lex_deck(text).cards
        if card.kind not in ("comment", "blank")
    ]


def _replace_by_name(deck: str, lines: str) -> str:
    """``deck`` with each card of ``lines`` in place of the card of its name,
    or added before the analysis when the deck has none of that name."""
    kept = deck.splitlines()
    names = [line.split()[0].upper() if line.split() else "" for line in kept]
    for line in _cards(lines):
        name = line.split()[0].upper()
        if name in names:
            kept[names.index(name)] = line
        else:
            at = next(i for i, old in enumerate(kept) if old.lower().startswith(".ac"))
            kept.insert(at, line)
            names.insert(at, name)
    return "\n".join(kept) + "\n"


def rendered(listing: str) -> str:
    """The deck the guide's listing ``listing`` gives with the recorded values."""
    listings = _listings()
    if listing == "op":
        return _render(listings["* generated operating-point bench"], OP_VALUES)
    ac = _render(listings["* generated open-loop AC bench"], AC_VALUES)
    if listing == "ac":
        return ac
    assert listing == "ac_balanced", listing
    return _replace_by_name(ac, listings["* balanced drive for the open-loop AC bench"])


def _servo_values(cards: list[str]) -> dict[str, str]:
    """The value of each servo element among a deck's cards, by name."""
    return {
        card.split()[0].upper(): card.split()[3]
        for card in cards
        if card.split()[0].upper() in ("LFB", "CFB")
    }


def _deck_cards(case_id: str) -> list[str]:
    return _cards((INPUTS / f"{case_id}.cir").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("case_id", "listing"), sorted(RECORDED_BENCHES.items()))
def test_each_bench_listing_is_the_deck_that_was_recorded(case_id: str, listing: str):
    """Rendered with the recorded values, each bench listing of the guide is
    card for card the deck both builds ran."""
    assert _cards(rendered(listing)) == _deck_cards(case_id)


def test_no_listing_of_the_section_holds_an_option_line():
    """An option changes how a simulator treats every element of the circuit;
    the bench gives the loop gain without one, on each simulator it was run
    on."""
    for listing in _listings().values():
        assert not [card for card in _cards(listing) if card.lower().startswith(".opt")], listing


def test_every_servo_element_the_guide_prints_has_the_recorded_value():
    """The servo fragment at the head of the section and the prose name the
    elements too: each LFB and CFB the guide prints has the value of the
    recorded bench."""
    recorded = _servo_values(_deck_cards("bench/servo_ac"))
    printed = re.findall(r"\b(LFB|CFB)\s+\S+\s+\S+\s+([^\s`,;]+)", guide.read(GUIDE_SECTION))
    assert {name for name, _ in printed} == {"LFB", "CFB"}
    assert [(name, value) for name, value in printed if value != recorded[name]] == []


def test_the_old_values_deck_differs_from_the_bench_only_in_them():
    """Guards the comparison the old-values test makes: the deck it reads is
    the recorded bench with the old servo values and nothing else changed."""
    old = _deck_cards("bench/servo_ac_old_values")
    assert _servo_values(old) == OLD_SERVO
    swapped = [
        " ".join([*card.split()[:3], OLD_SERVO[card.split()[0].upper()]])
        if card.split()[0].upper() in OLD_SERVO
        else card
        for card in _deck_cards("bench/servo_ac")
    ]
    assert old == swapped


# --------------------------------------------------------------------------
# What LTspice puts across the servo's elements
# --------------------------------------------------------------------------


def _element_values(case_id: str, letter: str) -> dict[str, float]:
    """Each element of ``letter`` in a recorded deck, and its value."""
    return {
        card.instance_ref.upper(): parse_spice_value(card.body.split()[3])
        for card in rec.deck_cards(f"{case_id}.cir")
        if card.instance_ref and card.instance_ref.upper().startswith(letter)
    }


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_capacitor_carries_a_picosiemens_per_farad_at_the_operating_point(
    build: str, tmp_path: Path
):
    """Each capacitor sits alone on a 1 V source. Both builds put 1e-12 S per
    farad across it (LTspice's ``gfarad``, whose help gives that default), from
    1 uF to 1 TF, so 1 TF carries 1 S; ``.options gfarad=0`` removes it."""
    capacitors = _element_values("bench/capacitor_leak", "C")
    assert len(capacitors) >= 3
    default = rec.operating_point(build, "bench/capacitor_leak", tmp_path)
    off = rec.operating_point(build, "bench/capacitor_leak_gfarad0", tmp_path)
    for name, farads in capacitors.items():
        source = f"i(v{name[1:].lower()})"
        assert -default[source] == pytest.approx(1e-12 * farads, rel=1e-6), name
        assert off[source] == 0.0, name


#: The capacitors of ``bench/capacitor_leak`` each build's log warns of as
#: large, with the parallel resistance it adds; XVII warns of none.
WARNED_LARGE = {"current": {"C4", "C5"}, "xvii": set()}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_which_capacitors_each_build_warns_of(build: str):
    """LTspice 26 names the 1 MF and 1 TF capacitors in its log, not those of
    1 kF or less; XVII names none. The guide says so for each build."""
    log = read_spice_text(rec.recorded(build, "bench/capacitor_leak.log"))
    assert "Direct Newton iteration" in log  # the log of the run, read
    warned = set(re.findall(r"Capacitor (\w+) has large value", log))
    assert warned == WARNED_LARGE[rec.generation(build)]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_in_an_ac_analysis_a_capacitor_carries_no_conductance(build: str, tmp_path: Path):
    """The same capacitors on sources of AC 1: each admittance is j*omega*C
    alone on both builds, its real part exactly 0. The conductance of the
    operating point is not in the small-signal circuit, so it moves a bench's
    bias, not its AC load."""
    capacitors = _element_values("bench/capacitor_leak_ac", "C")
    raw = rec.decode(build, "bench/capacitor_leak_ac", tmp_path).raw
    omega = 2 * np.pi * np.real(raw.get_axis())
    for name, farads in capacitors.items():
        admittance = -raw.get_wave(f"I(V{name[1:]})")
        assert np.all(np.real(admittance) == 0), name
        assert np.allclose(np.imag(admittance), omega * farads, rtol=1e-9, atol=0), name


@pytest.mark.parametrize("case_id", ["bench/inductor_damping", "bench/inductor_damping_off"])
@pytest.mark.parametrize("build", rec.BUILDS)
def test_in_an_ac_analysis_an_inductor_carries_only_its_series_resistance(
    build: str, case_id: str, tmp_path: Path
):
    """Each inductor, 1 H to 1 TH, sits alone on a source of AC 1. Its
    admittance at every frequency is that of the 1 mOhm series resistance the
    LTspice help says a build gives an inductor, in series with the
    inductance, and nothing across it, with or without
    ``.options DampInductors=0``: no damping in an AC analysis."""
    inductors = _element_values(case_id, "L")
    assert len(inductors) >= 3
    raw = rec.decode(build, case_id, tmp_path).raw
    omega = 2 * np.pi * np.real(raw.get_axis())
    for name, henries in inductors.items():
        admittance = -raw.get_wave(f"I(V{name[1:]})")
        expected = 1 / (1e-3 + 1j * omega * henries)
        assert np.allclose(admittance, expected, rtol=1e-5, atol=0), name


# --------------------------------------------------------------------------
# The bench, as the guide prints it, on each build and on ngspice
# --------------------------------------------------------------------------


async def _loop_gain(raw: Path, state: SessionState, *, dialect: str | None = None) -> dict:
    source = services.source_for_raw_path(raw, state, dialect=dialect)
    return await metrics.stability(
        source, StabilityRecipe(key="loop", metric="stability", signal=LOOP_GAIN), 0, state
    )


def _assert_the_amplifiers_loop_gain(result: dict) -> None:
    assert result["dc_gain_db"] == pytest.approx(20 * math.log10(GAIN), abs=0.01)
    (margin,) = result["phase_margins"]
    assert margin["frequency_hz"] == pytest.approx(CROSSOVER_HZ, rel=0.01)
    assert margin["margin_deg"] == pytest.approx(PHASE_MARGIN_DEG, abs=0.05)


@pytest.mark.parametrize("case_id", ["bench/servo_ac", "bench/servo_ac_balanced"])
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_the_bench_reads_the_amplifiers_loop_gain(
    build: str, case_id: str, state_no_sim: SessionState, tmp_path: Path
):
    """Around an amplifier of gain 1000 and one pole, the guide's bench, single
    ended and balanced, reads 60 dB at 1 mHz, one crossover where the pole
    puts it, and the phase margin the pole gives, with LTspice's defaults."""
    raw = rec.stage_run(build, case_id, tmp_path / build)
    _assert_the_amplifiers_loop_gain(await _loop_gain(raw, state_no_sim))


def _old_values_gain_db() -> float:
    """What the old servo values give, by hand. At the operating point CFB's
    1 S, through LFB's 1 mOhm, loads out with 1.001 Ohm to ground. servo_amp's
    stage, saturated, drives 100 uA into it and RO another 1 uA from its 1 V
    bias, so out is about 0.1 mV and the input difference VCM less out. The
    loop gain at 1 mHz is the stage's slope there into RO."""
    out = 1.001 * (1e-4 + 1e-6)
    difference = float(AC_VALUES["VCM"]) - out / 1.001
    slope = 1e-4 / 0.1 / math.cosh(difference / 0.1) ** 2
    return 20 * math.log10(slope * 1e6)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_the_old_servo_values_read_a_loop_gain_far_below_the_amplifiers(
    build: str, state_no_sim: SessionState, tmp_path: Path
):
    """The bench as the guide printed it before, with a 1 TF capacitor: at the
    operating point that capacitor is 1 S to ground, which pulls out to
    ground through the inductor and drives the input stage out of its linear
    range. Both builds read -101.7 dB where the amplifier has 60 dB."""
    raw = rec.stage_run(build, "bench/servo_ac_old_values", tmp_path / build)
    result = await _loop_gain(raw, state_no_sim)
    assert result["dc_gain_db"] == pytest.approx(_old_values_gain_db(), abs=0.05)
    assert round(result["dc_gain_db"], 1) == -101.7  # as the guide prints it


def _assert_the_closed_loop_point(raw: DecodedRaw, *, xvii: bool) -> None:
    """servo_regulator's out is the tap of 175k over 100k; with the loop
    closed the tap sits at VCM (1.2 V), the regulated node at 3.3 V, where
    the amplifier's input is zero."""
    names = raw.get_trace_names()
    vcm = float(OP_VALUES["VCM"])
    for node in ("V(out)", "V(inn)"):
        name = find_trace(names, node, xvii=xvii, schematic=False)
        assert name is not None, (node, names)
        assert float(np.real(raw.get_wave(name)[0])) == pytest.approx(vcm, rel=1e-6), node


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_op_bench_holds_a_divider_tap_at_the_closed_loop_point(build: str, tmp_path: Path):
    """The guide's operating-point bench around a regulator whose servo closes
    on a 64k divider tap, the node a 1 S capacitor conductance pulls to
    ground: with the guide's values the tap sits where the closed loop puts
    it."""
    raw = rec.decode(build, "bench/servo_op_regulator", tmp_path).raw
    _assert_the_closed_loop_point(raw, xvii=rec.generation(build) == "xvii")


def _ngspice_run(listing: str, directory: Path) -> Path:
    """The raw ngspice writes for the guide's listing, rendered as recorded."""
    run = directory / "run"
    run.mkdir(parents=True)
    shutil.copy(INPUTS / DUT, run / Path(DUT).name)
    deck = directory / f"{listing}.cir"
    deck.write_text(rendered(listing), encoding="utf-8")
    return run_ngspice(deck, run, text=False)


@pytest.mark.parametrize("listing", ["ac", "ac_balanced"])
async def test_on_ngspice_the_bench_reads_the_amplifiers_loop_gain(
    listing: str, state_no_sim: SessionState, tmp_path: Path
):
    """The same listings, as printed, on ngspice."""
    raw = _ngspice_run(listing, tmp_path)
    _assert_the_amplifiers_loop_gain(await _loop_gain(raw, state_no_sim, dialect="ngspice"))


def test_on_ngspice_the_op_bench_holds_the_divider_tap(tmp_path: Path):
    raw = _ngspice_run("op", tmp_path)
    decoded = rec.decode_file(raw, tmp_path, producing="ngspice").raw
    _assert_the_closed_loop_point(decoded, xvii=False)
