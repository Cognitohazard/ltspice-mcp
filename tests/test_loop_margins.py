"""The margins ``stability`` finds and the word it states them with.

A loop's phase passes 180 degrees on whatever turn the unwrapped phase reads
it, every such place has a gain margin, every 0 dB crossing has a phase margin,
and the word beside them says only which signs they have. Each loop here is a
formula in ``s = jf`` (``f`` in Hz), and its margins are that formula's; three
are also circuits ngspice runs. ``analyze_results``, the Python API, the
function on loaded arrays and the chart's marks give one answer.
"""

from __future__ import annotations

import ast
import json
import math
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import plot_look
from ltspice_mcp.lib.ac_analysis import (
    compute_stability_metrics,
    detect_crossings,
    find_crossings_any_quantity,
    phase_angle_crossings,
    prepare_ac_arrays,
)
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.state import SessionState
from tests._ngspice_decks import run_ngspice
from tests._source_scan import modules, scopes
from tests.conftest import load_raw_result, terminal_experiment
from tests.test_loop_gain_recipes import ROUTES, Reader, _fra_job, _rows, _stability, _through_tool
from tests.test_plot_look import _assert_no_overlap, _blob, _box, _of_class, _plot, _svg

#: Each row's value whole: a row leaves its lists out unless they are asked for.
_WHOLE = {"fields": ["assignments", "value"]}

#: 200 points per decade, 1 Hz to 10 MHz.
_F = np.logspace(0, 7, 1401)
_S = 1j * _F


def _three_poles(gain: float) -> np.ndarray:
    return gain / ((1 + _S / 100) * (1 + _S / 1e3) * (1 + _S / 1e4))


def _two_dips(gain: float) -> np.ndarray:
    """Phase below -180 degrees between 204 and 1673 Hz, back above it after."""
    return gain * (1 + _S / 2e3) ** 2 / ((1 + _S / 100) ** 3 * (1 + _S / 1e6))


class Loop(NamedTuple):
    h: np.ndarray
    word: str
    #: (frequency in Hz, margin in degrees or dB, direction), in sweep order.
    phase_margins: list[tuple[float, float, str]]
    gain_margins: list[tuple[float, float, str]]
    #: A part of each warning, in order.
    warnings: tuple[str, ...] = ()


_NEAR_180 = "The start is not counted as a crossing."
_THREE_INTEGRATORS = 1e4 * (_S + 1e3) ** 2 / _S**3
_PEAK = 5e3 / (_S * (1 + _S / (30 * 5e4) + (_S / 5e4) ** 2))

LOOPS: dict[str, Loop] = {
    # Its phase starts at -270 degrees, which the unwrapped phase reads as +90.
    "three_integrators": Loop(
        _THREE_INTEGRATORS,
        "margin_not_positive",
        [(10098, 78.69, "falling")],
        [(1000, -26.02, "rising")],
    ),
    "three_integrators_low_gain": Loop(
        _THREE_INTEGRATORS / 100,
        "margin_not_positive",
        [(500, -36.87, "falling")],
        [(1000, 13.98, "rising")],
    ),
    "two_dips_1e5": Loop(
        _two_dips(1e5),
        "margin_not_positive",
        [(25150, 80.15, "falling")],
        [(203.9, -78.71, "falling"), (1673, -31.15, "rising")],
    ),
    "two_dips_1e3": Loop(
        _two_dips(1e3),
        "margin_not_positive",
        [(1085, -17.30, "falling")],
        [(203.9, -38.71, "falling"), (1673, 8.85, "rising")],
    ),
    "two_dips_10": Loop(
        _two_dips(10),
        "margins_positive",
        [(191.6, 3.63, "falling")],
        [(203.9, 1.29, "falling"), (1673, 48.85, "rising")],
    ),
    "starts_near_minus_180": Loop(
        1e7 * (1 + _S / 1e3) / (_S**2 * (1 + _S / 1e5) * (1 + _S / 3e5)),
        "margins_positive",
        [(9995, 76.67, "falling")],
        [(172047, 31.92, "falling")],
        (_NEAR_180,),
    ),
    "starts_near_plus_180": Loop(
        _three_poles(-1000), "margins_positive", [(8664, 146.34, "falling")], [], (_NEAR_180,)
    ),
    # Rounding noise on a phase of 180 degrees.
    "flat_on_180": Loop(
        -10 * np.exp(1e-13j * np.sin(np.arange(_F.size) * 1.7)),
        "no_unity_crossing",
        [],
        [],
        (_NEAR_180,),
    ),
    "negative_integrator": Loop(-1e4 / _S, "margin_not_positive", [(1e4, -90, "falling")], []),
    "below_unity": Loop(_three_poles(0.5), "no_unity_crossing", [], [(3332, 47.76, "falling")]),
    "flat_ten": Loop(np.full(_F.size, 10 + 0j), "no_unity_crossing", [], []),
    "above_unity": Loop(
        _three_poles(1e14), "margin_not_positive", [], [(3332, -238.26, "falling")]
    ),
    # The peak is sharper than the sampling: these are the margins of straight
    # lines between the samples. The formula's own are 72.55 and -68.71
    # degrees, and -9.54 dB at 50 kHz.
    "peak": Loop(
        _PEAK,
        "margin_not_positive",
        [(5052, 89.81, "falling"), (47410, 72.49, "rising"), (52198, -68.52, "falling")],
        [(49992, -9.23, "falling")],
    ),
    "both_positive": Loop(
        _three_poles(5),
        "margins_positive",
        [(445.2, 76.11, "falling")],
        [(3332, 27.76, "falling")],
    ),
    "both_negative": Loop(
        _three_poles(1000),
        "margin_not_positive",
        [(8664, -33.66, "falling")],
        [(3332, -18.26, "falling")],
    ),
    # It starts 0.0004 dB below 0 dB and is back there at its last point.
    "ac_coupled": Loop(
        _S / ((1 + _S / 100) * (1 + _S / 1e5)),
        "margin_not_positive",
        [(1, -90.57, "rising")],
        [],
        ("The gain crosses 0 dB at 1 more place without moving 0.3 dB past it",),
    ),
}


def _assert_margins(value: dict[str, Any], loop: Loop, name: str) -> None:
    """``value`` states the loop's margins, their worst and its word."""
    for field, unit, worst, expected in (
        ("phase_margins", "margin_deg", "phase_margin_worst_deg", loop.phase_margins),
        ("gain_margins", "margin_db", "gain_margin_worst_db", loop.gain_margins),
    ):
        found = value.get(field) or []
        assert [m["direction"] for m in found] == [e[2] for e in expected], (name, field, found)
        assert [m["frequency_hz"] for m in found] == pytest.approx(
            [e[0] for e in expected], rel=2e-3
        ), name
        assert [m[unit] for m in found] == pytest.approx([e[1] for e in expected], abs=0.02), name
        if expected:
            assert value[worst] == pytest.approx(min(e[1] for e in expected), abs=0.02), name
        else:
            assert value.get(worst) is None, name
    assert value["stability"] == loop.word, name
    assert value["sweep_start_hz"] == pytest.approx(1), name
    assert value["sweep_stop_hz"] == pytest.approx(1e7), name


def _write_ac(path: Path, traces: dict[str, np.ndarray]) -> None:
    from spicelib.raw.raw_write import RawWrite, Trace

    # spicelib writes a complex plot point by point under a fastaccess flag
    # (docs/spicelib_bugs.md, Bug 49).
    writer = RawWrite(plot_name="AC Analysis", fastacces=False)
    writer.add_trace(
        Trace("frequency", _F.astype(complex), whattype="frequency", numerical_type="complex")
    )
    for name, values in traces.items():
        writer.add_trace(Trace(name, values, whattype="voltage", numerical_type="complex"))
    writer.save(path)


# ---------------------------------------------------------------------------
# The margins and the word
# ---------------------------------------------------------------------------


@ROUTES
async def test_each_loop_gives_its_margins_and_a_word_for_their_signs(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "loops.raw"
    _write_ac(raw, {f"V({name})": loop.h for name, loop in LOOPS.items()})
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw)}],
            "include": _WHOLE,
            "recipes": [
                {"key": name, "metric": "stability", "signal": f"V({name})"} for name in LOOPS
            ],
        },
    )
    for name, loop in LOOPS.items():
        (row,) = _rows(data, name)
        value = row["value"]
        _assert_margins(value, loop, name)
        listed = [m["margin_deg"] for m in value.get("phase_margins") or []]
        listed += [m["margin_db"] for m in value.get("gain_margins") or []]
        assert (value["stability"] == "margin_not_positive") == any(m <= 1e-6 for m in listed)
        _assert_margins(dict(compute_stability_metrics(_F, loop.h)), loop, name)
        warnings = compute_stability_metrics(_F, loop.h)["warnings"]
        assert len(warnings) == len(loop.warnings), (name, warnings)
        for said, part in zip(warnings, loop.warnings, strict=True):
            assert part in said, name
    # Margins alone do not decide whether a closed loop is stable.
    assert "stable" not in json.dumps(data).lower()
    (flat,) = _rows(data, "flat_ten")
    assert flat["value"]["dc_gain_db"] == pytest.approx(20)


def test_a_start_within_ten_degrees_of_180_draws_the_warning():
    for start, stated in ((171.0, True), (-171.0, True), (169.0, False)):
        h = np.array([10, 9, 8]) * np.exp(1j * np.deg2rad(start))
        warnings = compute_stability_metrics(np.array([1.0, 10.0, 100.0]), h)["warnings"]
        assert any(_NEAR_180 in w for w in warnings) is stated, start


def test_a_start_near_180_degrees_is_stated_with_its_phase_and_gain():
    (warning,) = compute_stability_metrics(_F, LOOPS["starts_near_plus_180"].h)["warnings"]
    assert warning.startswith(
        "The phase at the first point, 1 Hz, is 179.4° and the gain 60.0 dB. "
        "The start is not counted as a crossing."
    )
    assert warning.endswith("read stability on its negative.")


@pytest.mark.parametrize(
    ("below_db", "word"), [(0.0, "margin_not_positive"), (0.005, "margins_positive")]
)
def test_a_margin_of_zero_is_not_positive_and_a_small_one_is(below_db: float, word: str):
    """The gain is ``below_db`` under 0 dB where the phase passes 180 degrees:
    at -20 dB and -30 degrees a decade, a phase margin of 1.5 times that."""
    x = np.log10(_F)
    h = 10 ** (-(x - 3) - below_db / 20) * np.exp(1j * np.deg2rad(-180 - 30 * (x - 3)))
    found = compute_stability_metrics(_F, h)
    assert found["phase_margin_worst_deg"] == pytest.approx(1.5 * below_db, abs=1e-9)
    assert found["gain_margin_worst_db"] == pytest.approx(below_db, abs=1e-9)
    assert found["stability"] == word


_STARTS_AT_0_DB = (
    "The gain at the first point, 1 Hz, is 0 dB. The start is not counted as a "
    "crossing, and no phase margin is given there."
)


@pytest.mark.parametrize(
    ("gain_db", "warnings"),
    [
        pytest.param([0.0, -10.0, -20.0, -30.0, -40.0], [_STARTS_AT_0_DB], id="starts on 0 dB"),
        pytest.param([1e-13, -10.0, -20.0, -30.0, -40.0], [_STARTS_AT_0_DB], id="just above"),
        pytest.param([-1e-13, 10.0, 20.0, 30.0, 40.0], [_STARTS_AT_0_DB], id="just below"),
        pytest.param([-6.0, -6.0, 0.0, -6.0, -6.0], [], id="touches 0 dB"),
        pytest.param([1e-13, -1e-13, 1e-13, -1e-13, 1e-13], [_STARTS_AT_0_DB], id="noise on 0 dB"),
        pytest.param(
            [20.0, 10.0, 5.0, 2.0, -0.2],
            [
                "The gain crosses 0 dB at 1 place without moving 0.3 dB past it; "
                "no phase margin is given there."
            ],
            id="ends 0.2 dB past",
        ),
        pytest.param(
            [-0.1, 0.1, -0.1, -0.1, -0.1],
            [
                "The gain crosses 0 dB at 2 places without moving 0.3 dB past it; "
                "no phase margin is given there."
            ],
            id="passes by 0.1 dB",
        ),
    ],
)
def test_only_a_gain_that_goes_past_0_db_is_said_to_cross_it(
    gain_db: list[float], warnings: list[str]
):
    found = compute_stability_metrics(np.logspace(0, 4, 5), 10 ** (np.array(gain_db) / 20) + 0j)
    assert found["warnings"] == warnings
    assert found["stability"] == "no_unity_crossing"


@pytest.mark.parametrize("start_db", [0.0, 1e-13, -1e-13, 0.1])
def test_a_gain_that_rises_from_0_db_and_falls_through_it_crosses_it_once(start_db: float):
    """It is above 0 dB by more than rounding before it falls, so the start
    takes no crossing away. A start 0.1 dB above is a side of its own."""
    gain_db = np.array([start_db, 10.0, 10.0, -10.0, -20.0])
    found = compute_stability_metrics(np.logspace(0, 4, 5), 10 ** (gain_db / 20) + 0j)
    (margin,) = found["phase_margins"]
    assert margin["frequency_hz"] == pytest.approx(10**2.5)
    assert margin["direction"] == "falling"
    assert found["warnings"] == ([] if start_db == 0.1 else [_STARTS_AT_0_DB])


def test_a_gain_that_goes_from_0_db_to_one_side_and_then_the_other_crosses_it():
    gain_db = np.array([0.0, -0.1, 10.0, 20.0, 30.0])
    found = compute_stability_metrics(np.logspace(0, 4, 5), 10 ** (gain_db / 20) + 0j)
    (margin,) = found["phase_margins"]
    assert margin["direction"] == "rising"
    assert 10 < margin["frequency_hz"] < 100
    assert found["warnings"] == [_STARTS_AT_0_DB]


@ROUTES
async def test_the_crossover_named_beside_the_worst_margin_is_the_one_it_belongs_to(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """The peak's three crossovers have margins of 84, 11 and -131 degrees, so
    the worst is at the last; it is the frequency ``summary`` gives too."""
    raw = work_dir / "peak.raw"
    _write_ac(raw, {"V(loop)": _PEAK})
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw)}],
            "include": _WHOLE,
            "recipes": [
                {"key": "loop", "metric": "stability", "signal": "V(loop)"},
                {"key": "sum", "metric": "summary"},
                {
                    "key": "most",
                    "metric": "stability",
                    "signal": "V(loop)",
                    "field": "unity_gain_hz",
                    "reduce": ["max"],
                },
            ],
        },
    )
    (row,) = _rows(data, "loop")
    (summary,) = _rows(data, "sum")
    margins = compute_stability_metrics(_F, _PEAK)["phase_margins"]
    assert len(margins) == 3
    worst = min(margins, key=lambda margin: margin["margin_deg"])
    assert worst is not margins[0]
    assert row["value"]["phase_margin_worst_deg"] == pytest.approx(worst["margin_deg"])
    named = row["value"]["unity_gain_hz"]
    assert named == pytest.approx(worst["frequency_hz"])
    assert summary["value"]["ac_bandwidth_metrics"]["unity_gain_freq"] == named
    assert data["results"]["most"]["reduced"][0]["value"] == named


def test_a_crossing_is_placed_where_the_gain_leaves_0_db_not_at_an_earlier_graze():
    """The gain dips 0.1 dB below 0 dB at 10 Hz, comes back, and falls through
    it at 100 kHz, where the phase is -120 degrees; at 10 Hz it is -30."""
    x = np.log10(_F)
    gain_db = np.interp(x, [0, 0.5, 1, 1.5, 4, 6, 7], [5, 5, -0.1, 5, 5, -5, -5])
    phase = np.interp(x, [0, 2, 4, 7], [-30, -30, -120, -120])
    found = compute_stability_metrics(_F, 10 ** (gain_db / 20) * np.exp(1j * np.deg2rad(phase)))
    (margin,) = found["phase_margins"]
    assert margin["frequency_hz"] == pytest.approx(1e5, rel=1e-6)
    assert margin["margin_deg"] == pytest.approx(60, abs=1e-6)
    assert margin["direction"] == "falling"
    assert found["warnings"] == [
        "The gain crosses 0 dB at 2 more places without moving 0.3 dB past it; "
        "no phase margin is given there."
    ]


@pytest.mark.parametrize(
    ("signal", "all_steps", "word", "margins"),
    [
        ("gain_1", False, "margin_not_positive", [-89.37]),
        ("-gain_1", False, "margins_positive", [90.63]),
        ("gain_1", True, "margin_not_positive", [-89.37, -89.80]),
    ],
)
@ROUTES
async def test_a_recorded_fra_gain_keeps_its_margin_and_its_check(
    read: Reader,
    signal: str,
    all_steps: bool,
    word: str,
    margins: list[float],
    state_no_sim: SessionState,
    work_dir: Path,
):
    """``-gain_1`` is the loop gain whose margin LTspice prints, and
    ``gain_1`` its negative."""
    job_id = _fra_job(state_no_sim, work_dir, "fra_step" if all_steps else "fra")
    values, made = await _stability(
        read,
        state_no_sim,
        {"job_id": job_id, "other_raw": "fra_1"},
        signal,
        **({"all_steps": True} if all_steps else {}),
    )
    assert [v["stability"] for v in values] == [word] * len(margins)
    assert [v["phase_margin_worst_deg"] for v in values] == pytest.approx(margins, abs=0.01)
    assert [o["code"] for o in made] == (
        [] if signal == "-gain_1" else ["fra_margin_differs"] * len(margins)
    )


# ---------------------------------------------------------------------------
# Where a phase passes an angle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("turn", [-360.0, 0.0, 360.0])
def test_a_phase_passes_an_angle_on_whatever_turn_it_is_unwrapped(turn: float):
    phase = np.rad2deg(np.unwrap(np.angle(_THREE_INTEGRATORS))) + turn
    for angle in (-180.0, 180.0):
        (crossing,) = phase_angle_crossings(_F, phase, angle)
        assert crossing["frequency_hz"] == pytest.approx(1e3, rel=1e-6)
        assert crossing["direction"] == "rising"
        assert crossing["level"] == 180.0 + turn


def test_a_phase_that_turns_twice_passes_the_angle_on_each_turn_in_order():
    f = np.array([1.0, 10.0, 100.0, 1e3])
    found = phase_angle_crossings(f, np.array([-90.0, -270.0, -450.0, -630.0]), 180.0)
    assert [(c["level"], c["direction"]) for c in found] == [
        (-180.0, "falling"),
        (-540.0, "falling"),
    ]
    assert [c["frequency_hz"] for c in found] == pytest.approx([10**0.5, 10**2.5])


@pytest.mark.parametrize(
    "phase",
    [
        pytest.param([180.0, 180.0, 170.0, 160.0, 150.0], id="starts on the angle"),
        pytest.param([180.0 + 1e-10, 180.0 - 1e-10, 170.0, 160.0, 150.0], id="noise, then leaves"),
        pytest.param([170.0, 180.0, 170.0, 160.0, 150.0], id="touches and turns back"),
        pytest.param([180.0, 180.0 - 1e-10, 180.0 + 1e-10, 180.0, 180.0], id="noise on the angle"),
    ],
)
def test_a_phase_that_does_not_get_past_the_angle_has_no_crossing(phase: list[float]):
    assert phase_angle_crossings(np.logspace(0, 4, 5), np.array(phase), 180.0) == []


def test_a_phase_that_gets_a_tenth_of_a_degree_past_the_angle_has_passed_it():
    phase = np.array([179.0, 180.1, 179.0])
    found = phase_angle_crossings(np.array([1.0, 10.0, 100.0]), phase, 180.0)
    assert [c["direction"] for c in found] == ["rising", "falling"]


def test_a_delay_over_thousands_of_turns_searches_each_sample_a_fixed_number_of_times(
    monkeypatch: pytest.MonkeyPatch,
):
    """A search of the whole sweep on each turn is quadratic, and it holds up
    every other request of the server."""
    turns, per_turn = 2000, 5
    phase = -360.0 / per_turn * np.arange(turns * per_turn + 1)
    searched: list[int] = []

    def counting(freqs: np.ndarray, *args: Any, **options: Any) -> Any:
        searched.append(len(freqs))
        return detect_crossings(freqs, *args, **options)

    monkeypatch.setattr("ltspice_mcp.lib.ac_analysis.detect_crossings", counting)
    found = phase_angle_crossings(np.arange(1.0, len(phase) + 1), phase, 180.0)
    assert [c["level"] for c in found] == [-180.0 - 360.0 * k for k in range(turns)]
    assert sum(searched) <= 2 * len(phase)


def test_a_level_that_is_no_angle_is_refused():
    with pytest.raises(ValueError, match="phase level must be a finite number"):
        phase_angle_crossings(_F, np.zeros(_F.size), math.inf)


@ROUTES
async def test_a_phase_level_is_one_angle_on_every_turn(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": _THREE_INTEGRATORS})
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw)}],
            "include": _WHOLE,
            "recipes": [
                {
                    "key": f"at{level}",
                    "metric": "bode_crossing",
                    "signal": "V(loop)",
                    "level_deg": level,
                }
                for level in (-180, 180)
            ],
        },
    )
    for level in (-180, 180):
        (row,) = _rows(data, f"at{level}")
        assert row["value"]["level"] == level
        (crossing,) = row["value"]["crossings"]
        assert crossing["frequency_hz"] == pytest.approx(1e3, rel=1e-6)
        assert (crossing["direction"], crossing["level"]) == ("rising", 180)


def test_a_phase_on_the_angle_at_a_windows_edge_has_passed_it():
    """Only a sweep that starts on the angle has not passed it; one read from
    there on has a sample before the window that says it did."""
    h = np.exp(1j * np.deg2rad([170.0, 180.0, 190.0, 200.0]))
    # The second edge does not come back from its logarithm unchanged.
    assert 10 ** math.log10(3.7) < 3.7
    for edge in (10.0, 3.7):
        found, _ = find_crossings_any_quantity(
            np.array([1.0, edge, 100.0, 1000.0]),
            h,
            quantity="phase_deg",
            level=180.0,
            f_start=edge,
        )
        assert [c["frequency_hz"] for c in found] == pytest.approx([edge])


def test_a_phase_on_the_angle_at_a_windows_end_has_passed_it():
    """The crossing on the last sample of the window comes back from its
    logarithm a rounding above it."""
    h = np.exp(1j * np.deg2rad([160.0, 170.0, 180.0, 190.0]))

    def search(edge: float, f_end: float | None = None) -> list[float]:
        found, _ = find_crossings_any_quantity(
            np.array([1.0, 2.0, edge, 1000.0]), h, quantity="phase_deg", level=180.0, f_end=f_end
        )
        return [c["frequency_hz"] for c in found]

    edge = next(at for at in np.arange(3.0, 100.0, 0.1).tolist() if search(at)[0] > at)
    assert search(edge, f_end=edge) == pytest.approx([edge], rel=1e-12)


_ON_THE_LEVEL = (
    "The phase at the first point, 1 Hz, is on the level, -90°. The start is not counted"
)


@pytest.mark.parametrize(
    ("phase", "said"),
    [
        pytest.param([-90.0, -100.0, -110.0, -120.0, -130.0], [_ON_THE_LEVEL], id="starts on it"),
        pytest.param(
            [-80.0, -90.0, -80.0, -90.0, -80.0],
            ["The phase comes within 0.001° of the level at 2 places, first at 10 Hz, without"],
            id="touches it",
        ),
        pytest.param(
            [-90.0, -100.0, -90.0, -100.0, -100.0],
            [
                _ON_THE_LEVEL,
                "The phase comes within 0.001° of the level at 1 place, first at 100 Hz, without",
            ],
            id="both",
        ),
        pytest.param(
            [-60.0, -70.0, -80.0, -85.0, -90.0],
            ["The phase comes within 0.001° of the level at 1 place, first at 10000 Hz, without"],
            id="ends on it",
        ),
        pytest.param([-80.0, -80.0, -85.0, -89.0, -89.0], [], id="stays clear"),
    ],
)
@pytest.mark.parametrize("level", [-90.0, 270.0])
def test_a_phase_that_reaches_the_level_and_does_not_pass_it_is_said_to(
    phase: list[float], said: list[str], level: float
):
    h = np.exp(1j * np.deg2rad(phase))
    found, warnings = find_crossings_any_quantity(
        np.logspace(0, 4, 5), h, quantity="phase_deg", level=level
    )
    assert found == []
    assert len(warnings) == len(said), warnings
    for warning, start in zip(warnings, said, strict=True):
        assert warning.startswith(start)
        assert "not counted as a crossing" in warning


def test_a_phase_that_passes_the_level_on_a_sample_is_only_a_crossing():
    h = np.exp(1j * np.deg2rad([-80.0, -90.0, -100.0, -110.0]))
    found, warnings = find_crossings_any_quantity(
        np.logspace(0, 3, 4), h, quantity="phase_deg", level=-90.0
    )
    assert [c["frequency_hz"] for c in found] == pytest.approx([10.0])
    assert warnings == []


def test_what_a_phase_reaches_outside_the_window_is_not_said():
    h = np.exp(1j * np.deg2rad([-90.0, -100.0, -110.0, -100.0, -90.0, -100.0]))
    found, warnings = find_crossings_any_quantity(
        np.logspace(0, 5, 6), h, quantity="phase_deg", level=-90.0, f_start=5.0, f_end=2e3
    )
    assert (found, warnings) == ([], [])


@ROUTES
async def test_a_reply_says_a_phase_starts_on_the_level(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "integrator.raw"
    _write_ac(raw, {"V(loop)": 1e3 / _S / (1 + _S / 1e6)})
    level = float(np.rad2deg(np.angle(1e3 / _S[0] / (1 + _S[0] / 1e6))))
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw)}],
            "recipes": [
                {"key": "at", "metric": "bode_crossing", "signal": "V(loop)", "level_deg": level}
            ],
        },
    )
    (row,) = _rows(data, "at")
    assert row["value"]["first_crossing_hz"] is None
    # Beside the row, so a reply that leaves the row's lists out says it too.
    (warning,) = data["results"]["at"]["warnings"]
    assert warning.startswith("The phase at the first point, 1 Hz, is on the level")


def test_a_phase_search_keeps_its_direction_and_separation():
    f = np.logspace(0, 4, 5)
    h = np.exp(1j * np.deg2rad([170.0, 190.0, 170.0, 190.0, 170.0]))

    def at(**options: Any) -> list[float]:
        found, _ = find_crossings_any_quantity(f, h, quantity="phase_deg", level=-180.0, **options)
        return [math.log10(c["frequency_hz"]) for c in found]

    assert at() == pytest.approx([0.5, 1.5, 2.5, 3.5])
    assert at(direction="falling") == pytest.approx([1.5, 3.5])
    assert at(min_separation_decades=1.5) == pytest.approx([0.5, 2.5])


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

_MARK = {"key": "pm", "metric": "stability", "signal": "V(loop)"}


@pytest.mark.parametrize("name", ["flat_ten", "above_unity"])
async def test_a_mark_says_the_gain_has_no_crossing_to_draw(
    name: str, state_no_sim: SessionState, work_dir: Path
):
    """The word of the second loop is ``margin_not_positive``, for its gain
    margin; what leaves the crossover out is still that there is none."""
    raw = work_dir / "flat.raw"
    _write_ac(raw, {"V(loop)": LOOPS[name].h})
    data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK])
    assert data["marks_not_drawn"] == [
        {"key": "pm", "mark": "crossover", "reason": "no_unity_crossing"}
    ]
    assert data["marks"][0]["value"]["stability"] == LOOPS[name].word


@pytest.mark.parametrize(
    ("name", "turn"),
    [
        pytest.param("both_positive", 0, id="one positive"),
        pytest.param("two_dips_1e5", 0, id="two negative below the crossover"),
        # Its phase starts at -270 degrees and is drawn from +90.
        pytest.param("three_integrators", 1, id="a phase drawn one turn up"),
    ],
)
async def test_each_gain_margin_is_drawn_from_0_db_to_the_gain_curve(
    name: str, turn: int, state_no_sim: SessionState, work_dir: Path
):
    """``LOOPS`` holds each loop's margins as worked out by hand."""
    loop = LOOPS[name]
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": loop.h})
    data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK])
    spec = _blob(data)
    magnitude, phase = spec["panels"]
    expected = [(f, -margin) for f, margin, _ in loop.gain_margins]

    bars = [m for m in magnitude["marks"] if m["type"] == "bar"]
    assert {m["y0"] for m in bars} == {0.0}
    dots = [m for m in magnitude["marks"] if m["type"] == "dot" and m["field"] == "gain_margins"]
    for ends in ([(m["x"], m["y1"]) for m in bars], [(m["x"], m["y"]) for m in dots]):
        assert [x for x, _ in ends] == pytest.approx([f for f, _ in expected], rel=2e-3)
        assert [y for _, y in ends] == pytest.approx([y for _, y in expected], abs=0.02)

    crossings = [m for m in phase["marks"] if m.get("field") == "gain_margins"]
    assert {m["type"] for m in crossings} == {"dot"}
    assert [m["x"] for m in crossings] == [m["x"] for m in dots]
    level = -180.0 + 360.0 * turn
    assert {m["y"] for m in crossings} == {level}
    assert [m["y"] for m in phase["marks"] if m["type"] == "ref"] == [level]

    # Each dot lies on the curve its panel draws.
    for panel, marks, within in ((magnitude, dots, 0.1), (phase, crossings, 0.5)):
        ((x, y),) = panel["tables"]
        for mark in marks:
            drawn = np.interp(math.log10(mark["x"]), np.log10(x), y)
            assert mark["y"] == pytest.approx(drawn, abs=within)


async def test_the_table_lists_each_gain_margin_with_its_sign_and_frequency(
    state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": LOOPS["two_dips_1e3"].h})
    data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK])
    (row,) = _blob(data)["legend"]["rows"]
    assert row["cells"][2] == "−38.7 dB, 8.9 dB"
    first, second = row["cells"][3].split(", ")
    # Each in its own prefix, so a crossing decades below another keeps its digits.
    assert (first.split()[1], second.split()[1]) == ("Hz", "kHz")
    assert float(first.split()[0]) == pytest.approx(203.9, abs=0.2)
    assert float(second.split()[0]) == pytest.approx(1.673, abs=0.004)


async def test_a_gain_margin_outside_the_range_drawn_is_named_and_the_others_drawn(
    state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": LOOPS["two_dips_1e5"].h})
    data = await _plot(
        state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK], t_start="1k"
    )
    assert data["marks_not_drawn"] == [
        {"key": "pm", "mark": "gain_margins", "reason": "outside_window"}
    ]
    bars = [m for m in _blob(data)["panels"][0]["marks"] if m["type"] == "bar"]
    assert [m["x"] for m in bars] == pytest.approx([1673], rel=2e-3)


def _wavering(crossings: int, start_db: float, step_db: float) -> np.ndarray:
    """A loop gain that crosses -180 degrees on half decades from 10^0.25 Hz:
    ``start_db`` at the first crossing and ``step_db`` more at each next."""
    at = (np.log10(_F) - 0.25) * 2
    phase = -180.0 + 20.0 * np.sin(np.pi * np.clip(at, -0.5, crossings - 0.5))
    return 10 ** ((start_db + step_db * at) / 20) * np.exp(1j * np.deg2rad(phase))


async def test_the_gain_margins_nearest_0_db_are_drawn_and_the_others_counted(
    state_no_sim: SessionState, work_dir: Path
):
    """Thirteen crossings, with margins of -8 to -20 dB, so the last is the farthest."""
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": _wavering(13, 8.0, 1.0)})
    data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK])
    listed = [m["margin_db"] for m in data["marks"][0]["value"]["gain_margins"]]
    assert listed == pytest.approx([float(m) for m in range(-8, -21, -1)], abs=0.02)
    spec = _blob(data)
    magnitude, phase = spec["panels"]
    bars = [m["y1"] for m in magnitude["marks"] if m["type"] == "bar"]
    assert bars == pytest.approx([float(gain) for gain in range(8, 20)], abs=0.02)
    assert len([m for m in phase["marks"] if m.get("field") == "gain_margins"]) == 12
    over = [r for r in data["marks_not_drawn"] if r["mark"] == "gain_margins"]
    assert over == [
        {
            "key": "pm",
            "mark": "gain_margins",
            "reason": "over_mark_limit",
            "detail": "1 of 13 gain margins are not drawn.",
        }
    ]
    (said,) = [o for o in data["observations"] if o["code"] == "gain_margins_not_drawn"]
    assert said["detail"].startswith("1 gain margin(s) are not drawn")


async def test_the_limit_counts_only_the_gain_margins_in_the_range_drawn(
    state_no_sim: SessionState, work_dir: Path
):
    """The nearest to 0 dB of the thirteen lies below the range, so the other
    twelve are all drawn."""
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": _wavering(13, 8.0, 1.0)})
    data = await _plot(
        state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK], t_start="3"
    )
    bars = [m["y1"] for m in _blob(data)["panels"][0]["marks"] if m["type"] == "bar"]
    assert bars == pytest.approx([float(gain) for gain in range(9, 21)], abs=0.02)
    reasons = {r["reason"] for r in data["marks_not_drawn"] if r["mark"] == "gain_margins"}
    assert reasons == {"outside_window"}


@pytest.mark.parametrize("t_end", [None, "9.8Meg"])
async def test_margins_of_both_signs_are_chosen_by_their_distance_from_0_db(
    state_no_sim: SessionState, work_dir: Path, t_end: str | None
):
    """Twenty crossings of a loop whose gain falls from 80 dB to -31 dB: those
    around its crossover say how near it is to oscillation."""
    phase = -180 + 40 * np.cos(2 * np.pi * np.log10(_F) * 10 / 7)
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": 1e4 / (1 + _F / 30) * np.exp(1j * np.deg2rad(phase))})
    data = await _plot(
        state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK], t_end=t_end
    )
    every = [
        (m["frequency_hz"], m["margin_db"]) for m in data["marks"][0]["value"]["gain_margins"]
    ]
    assert len(every) == 20 and every == sorted(every)
    # The gain falls along the sweep, so the nearest are one run of crossings.
    distance = [abs(margin) for _, margin in every]
    nearest = {most: every[at : at + most] for most, at in ((12, 8), (6, 13))}
    for most, kept in nearest.items():
        assert sorted(abs(margin) for _, margin in kept) == sorted(distance)[:most]
        assert min(margin for _, margin in kept) < 0 < max(margin for _, margin in kept)

    spec = _blob(data)
    bars = [(m["x"], -m["y1"]) for m in spec["panels"][0]["marks"] if m["type"] == "bar"]
    assert bars == nearest[12]
    margins, crossings = spec["legend"]["rows"][0]["cells"][2:4]
    assert margins == ", ".join(
        [f"{m:.1f} dB".replace("-", "−") for _, m in nearest[6]] + ["+14 more"]
    )
    assert crossings.split(", ") == [plot_look._hertz(f) for f, _ in nearest[6]] + ["+14 more"]
    (over,) = [r for r in data["marks_not_drawn"] if r["mark"] == "gain_margins"]
    assert over["detail"] == "8 of 20 gain margins are not drawn."


def test_of_two_gain_margins_as_far_from_0_db_the_lower_frequency_is_kept():
    margins = [(1.0, 9.0), (2.0, 3.0), (4.0, -3.0), (8.0, -1.0)]
    assert plot_look._nearest_0_db(margins, 2) == [(2.0, 3.0), (8.0, -1.0)]
    mirrored = [(f, -margin) for f, margin in margins]
    assert plot_look._nearest_0_db(mirrored, 2) == [(2.0, -3.0), (8.0, 1.0)]
    assert plot_look._nearest_0_db(margins, 4) == margins


async def test_the_table_lists_the_six_gain_margins_nearest_0_db_inside_the_picture(
    state_no_sim: SessionState, work_dir: Path
):
    """Seven crossings whose gain rises, so the last margin is the farthest from 0 dB."""
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": _wavering(7, 5.0, 1.0), "V(out)": LOOPS["both_positive"].h})
    signals = ["V(loop)", "V(out)"]
    data = await _plot(state_no_sim, path=str(raw), signals=signals, marks=[_MARK])
    spec = _blob(data)
    row, _ = spec["legend"]["rows"]
    assert row["cells"][2] == (
        "−5.0 dB, −6.0 dB, −7.0 dB, −8.0 dB, −9.0 dB, −10.0 dB, +1 more"
    )
    assert row["cells"][3] == (
        "1.778 Hz, 5.623 Hz, 17.78 Hz, 56.23 Hz, 177.8 Hz, 562.3 Hz, +1 more"
    )
    # The curve carries all seven.
    assert len([m for m in spec["panels"][0]["marks"] if m["type"] == "bar"]) == 7

    root = _svg(spec)
    texts = [t for t in _of_class(root, "text", "legend-cell") if "".join(t.itertext())]
    drawn = " ".join("".join(t.itertext()) for t in texts)
    assert all(part in drawn for part in row["cells"][2].split(", "))
    assert len(texts) > len(row["cells"]), "the premise: a cell wraps"
    width, height = (float(root.get(side, "nan").removesuffix("px")) for side in ("width", "height"))
    for text in texts:
        left, top, right, bottom = _box(text)
        assert left >= 0 and right <= width and top >= 0 and bottom <= height
    _assert_no_overlap(root)
    # The next row starts below the last line of the wrapped cells.
    following = _of_class(root, "text", "legend-label")[1]
    assert float(following.get("y", "nan")) > max(float(t.get("y", "nan")) for t in texts)


async def test_a_table_wider_than_the_picture_is_drawn_in_tables_below_each_other(
    state_no_sim: SessionState, work_dir: Path
):
    """Three recipes over two signals: twelve value columns."""
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": _wavering(13, 8.0, 1.0), "V(out)": LOOPS["both_positive"].h})
    signals = ["V(loop)", "V(out)"]
    marks = [_MARK, {**_MARK, "key": "again"}, {**_MARK, "key": "out", "signal": "V(out)"}]
    data = await _plot(state_no_sim, path=str(raw), signals=signals, marks=marks)
    # Two recipes read the one curve that is over the limit.
    (said,) = [o for o in data["observations"] if o["code"] == "gain_margins_not_drawn"]
    assert said["detail"].startswith("1 gain margin(s) are not drawn")

    spec = _blob(data)
    root = _svg(spec)
    width, height = (float(root.get(side, "nan")) for side in ("width", "height"))
    heads = _of_class(root, "text", "legend-head")
    assert ["".join(t.itertext()) for t in heads] == spec["legend"]["columns"]
    assert len({t.get("y") for t in heads}) == 3
    for text in [*heads, *_of_class(root, "text", "legend-cell")]:
        _, _, right, bottom = _box(text)
        assert right <= width and bottom <= height, "".join(text.itertext())
    _assert_no_overlap(root)
    # Every value is drawn, and a signal has no row in a table without its values.
    labels = ["".join(t.itertext()) for t in _of_class(root, "text", "legend-label")]
    assert labels == ["V(loop)", "V(out)", "V(loop)", "V(out)"]


async def test_a_gain_margin_outside_the_range_adds_no_reference_line(
    state_no_sim: SessionState, work_dir: Path
):
    """The phase passes +180 degrees below the range drawn, enters it at +20
    and is at -100 where the gain crosses 0 dB: only the -180 line is used."""
    phase = np.interp(np.log10(_F), [0, 0.5, 1.5, 3], [170, 190, 20, -100])
    raw = work_dir / "loop.raw"
    _write_ac(raw, {"V(loop)": 1e4 / _F * np.exp(1j * np.deg2rad(phase))})
    data = await _plot(
        state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_MARK], t_start="31.7"
    )
    (row,) = [r for r in data["marks_not_drawn"] if r["mark"] == "gain_margins"]
    assert row["reason"] == "outside_window"
    marks = _blob(data)["panels"][1]["marks"]
    assert [m["y"] for m in marks if m["type"] == "ref"] == [-180.0]


# ---------------------------------------------------------------------------
# The same loops as circuits, on every route
# ---------------------------------------------------------------------------

needs_ngspice = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")

_TURN = 2 * math.pi


def _deck(*stages: list[str]) -> str:
    """A chain from a 1 V AC source to node ``loop``: each stage's cards read
    node ``{i}`` and drive node ``{o}``."""
    nodes = ["in", *(f"n{k}" for k in range(1, len(stages))), "loop"]
    cards = [
        card.format(i=before, o=after, k=k)
        for k, (stage, before, after) in enumerate(zip(stages, nodes[:-1], nodes[1:], strict=True))
        for card in stage
    ]
    return "\n".join(
        [
            "* a loop gain built of stages",
            "V1 in 0 AC 1",
            *cards,
            ".save v(loop)",
            ".ac dec 200 1 10Meg",
            ".end",
            "",
        ]
    )


def _pole(hz: float, gain: str = "1") -> list[str]:
    """``gain/(1 + s/hz)``."""
    return [
        f"G{{k}} 0 {{o}} {{i}} 0 {gain}",
        "R{k} {o} 0 1",
        f"C{{k}} {{o}} 0 {1 / (_TURN * hz)!r}",
    ]


def _zero(hz: float) -> list[str]:
    """``1 + s/hz``."""
    return ["G{k} 0 {o} {i} 0 1", "R{k} {o} m{k} 1", f"L{{k}} m{{k}} 0 {1 / (_TURN * hz)!r}"]


def _integrator(hz: float, zero: bool = False) -> list[str]:
    """``hz/s``, or ``1 + hz/s``. A resistor gives the node its bias point,
    with its corner at 1e-7 Hz, seven decades below the sweep."""
    foot = "m{k}" if zero else "{o}"
    series = ["R{k} {o} m{k} 1"] if zero else []
    farads = 1 / (_TURN * hz)
    return [
        "G{k} 0 {o} {i} 0 1",
        *series,
        f"C{{k}} {foot} 0 {farads!r}",
        f"Rb{{k}} {foot} 0 {1 / (_TURN * 1e-7 * farads)!r}",
    ]


def _second_order(hz: float, q: float) -> list[str]:
    """``1/(1 + s/(q*hz) + (s/hz)^2)``."""
    w = _TURN * hz
    return [
        "E{k} e{k} 0 {i} 0 1",
        f"R{{k}} e{{k}} m{{k}} {1 / (q * w)!r}",
        f"L{{k}} m{{k}} {{o}} {1 / w**2!r}",
        "C{k} {o} 0 1",
    ]


def _two_dips_deck(gain: str) -> str:
    return _deck(_pole(100, gain), _zero(2e3), _pole(100), _zero(2e3), _pole(100), _pole(1e6))


_CIRCUITS = {
    "three_integrators": _deck(
        _integrator(1e3, zero=True), _integrator(1e3, zero=True), _integrator(1e4)
    ),
    "two_dips_1e3": _two_dips_deck("1000"),
    "peak": _deck(_integrator(5e3), _second_order(5e4, 30)),
}


@needs_ngspice
@pytest.mark.parametrize("name", list(_CIRCUITS))
async def test_a_simulated_loop_has_one_answer_on_every_route(
    name: str, state_no_sim: SessionState, work_dir: Path
):
    loop = LOOPS[name]
    deck = work_dir / f"{name}.cir"
    deck.write_text(_CIRCUITS[name], encoding="utf-8")
    raw = str(run_ngspice(deck, work_dir / "ran", text=False))
    source = {"path": raw, "dialect": "ngspice"}
    signal = "v(loop)"
    mark = {"key": "loop", "metric": "stability", "signal": signal}
    request = {
        "sources": [source],
        "include": _WHOLE,
        "recipes": [
            mark,
            {"key": "sum", "metric": "summary"},
            {
                **mark,
                "key": "spec",
                "field": "gain_margin_db",
                "spec": {"min": 6},
            },
        ],
    }
    answers: dict[str, dict[str, Any]] = {}
    for route in ROUTES.args[1]:
        data = await route(state_no_sim, request)
        answers[route.__name__] = _rows(data, "loop")[0]["value"]
        worst = min(loop.phase_margins, key=lambda margin: margin[1])
        (summary,) = _rows(data, "sum")
        assert summary["value"]["ac_bandwidth_metrics"]["unity_gain_freq"] == pytest.approx(
            worst[0], rel=2e-3
        )
        assert data["results"]["spec"]["spec"]["verdict"] == "fail"

    loaded = await load_raw_result(
        state=state_no_sim,
        raw_path=raw,
        job_id=None,
        run_index=0,
        case_id=None,
        dialect="ngspice",
    )
    arrays = prepare_ac_arrays(loaded.axis(), loaded.trace(signal))
    answers["function"] = dict(compute_stability_metrics(*arrays))
    chart = await _plot(state_no_sim, **source, signals=[signal], marks=[mark])
    answers["chart"] = chart["marks"][0]["value"]

    for route, value in answers.items():
        _assert_margins(value, loop, route)
        for field in ("phase_margins", "gain_margins", "phase_margin_worst_deg", "stability"):
            assert value[field] == answers["function"][field], (route, field)
    dots = [
        dot
        for dot in _of_class(_svg(_blob(chart)), "circle", "mark-dot")
        if dot.get("data-panel-kind") == "magnitude"
    ]
    assert [float(dot.get("data-x", "nan")) for dot in dots] == pytest.approx(
        [margin[0] for margin in (*loop.phase_margins, *loop.gain_margins)], rel=2e-3
    )


@needs_ngspice
async def test_each_case_of_a_gain_sweep_gets_the_word_of_its_own_margins(work_dir: Path):
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    state = SessionState.create(config, detect_simulators(config))
    deck = work_dir / "sweep.cir"
    title, rest = _two_dips_deck("{{K}}").split("\n", 1)
    deck.write_text(f"{title}\n.param K=1\n{rest}", encoding="utf-8")
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "gain-sweep",
            "circuits": [{"path": deck.name, "id": "loop"}],
            "variations": [{"kind": "assign", "assign": {"K": ["10", "1000", "1e5"]}}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert receipt["status"] == "completed", receipt
    data = await _through_tool(
        state,
        {
            "sources": [{"job_id": receipt["job_id"], "runs": "all"}],
            "include": _WHOLE,
            "recipes": [{"key": "loop", "metric": "stability", "signal": "v(loop)"}],
        },
    )
    rows = {row["assignments"]["K"]: row["value"] for row in _rows(data, "loop")}
    assert set(rows) == {"10", "1000", "1e5"}
    for gain, name in (("10", "two_dips_10"), ("1000", "two_dips_1e3"), ("1e5", "two_dips_1e5")):
        _assert_margins(rows[gain], LOOPS[name], gain)


# ---------------------------------------------------------------------------
# One place finds where a phase passes an angle
# ---------------------------------------------------------------------------


def test_only_the_phase_search_looks_for_one_level_of_a_phase():
    """``detect_crossings`` searches one level, so on a phase it misses the
    same angle a turn away. A linter rule holds other modules off it; within
    its own, these are its uses and the quantity each passes."""
    calls = {
        (scope, ast.unparse(node.args[1]))
        for scope, nodes in scopes(modules()["lib/ac_analysis.py"])
        for node in nodes
        if isinstance(node, ast.Call) and ast.unparse(node.func) == detect_crossings.__name__
    }
    assert calls == {
        ("phase_angle_crossings", "near_phase[start:]"),
        ("find_crossings_any_quantity", "values[mask]"),
        ("compute_filter_metrics", "mag_db"),
        ("compute_stability_metrics", "gain"),
        ("compute_resonances", "mag_db"),
    }
