"""Unit tests for pure waveform analysis primitives.

Synthetic arrays only — no I/O, no spicelib. Exercises analytical cases with
known answers and edge-case handling.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.lib.signal_analysis import (
    _interp_crossings,
    analyze_disturbance_response,
    analyze_edge,
    analyze_periodic,
    analyze_pulse_response,
    analyze_thd,
    analyze_timing_between,
    analyze_tone,
    compute_measurement_stats,
    compute_signal_stats,
    stat_envelope,
    summarize_trace,
    time_weighted_quantiles,
    window_and_clean,
)

# ---------------------------------------------------------------------------
# window_and_clean
# ---------------------------------------------------------------------------


class TestWindowAndClean:
    def test_full_window(self):
        t = np.linspace(0, 1, 100)
        y = np.sin(2 * np.pi * t)
        t_out, _y_out, dropped = window_and_clean(t, y, None, None)
        assert len(t_out) == 100
        assert dropped == 0

    def test_slice_window(self):
        t = np.linspace(0, 1, 101)
        y = np.zeros_like(t)
        t_out, _, _ = window_and_clean(t, y, 0.2, 0.8)
        assert t_out[0] >= 0.2 - 1e-12
        assert t_out[-1] <= 0.8 + 1e-12

    def test_strips_nan(self):
        t = np.linspace(0, 1, 100)
        y = np.zeros_like(t)
        y[::10] = np.nan
        _, y_out, dropped = window_and_clean(t, y, None, None)
        assert dropped == 10
        assert np.all(np.isfinite(y_out))

    def test_strips_inf(self):
        t = np.linspace(0, 1, 100)
        y = np.zeros_like(t)
        y[5] = np.inf
        y[7] = -np.inf
        _, y_out, dropped = window_and_clean(t, y, None, None)
        assert dropped == 2
        assert np.all(np.isfinite(y_out))

    def test_too_few_samples(self):
        with pytest.raises(ValueError, match="at least 3"):
            window_and_clean(np.array([0.0, 1.0]), np.array([0.0, 1.0]), None, None)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="different lengths"):
            window_and_clean(np.zeros(10), np.zeros(11), None, None)

    def test_non_monotonic_axis(self):
        t = np.array([0.0, 1.0, 0.5, 2.0])
        y = np.zeros_like(t)
        with pytest.raises(ValueError, match="monotonically"):
            window_and_clean(t, y, None, None)

    def test_window_out_of_range(self):
        t = np.linspace(0, 1, 100)
        y = np.zeros_like(t)
        with pytest.raises(ValueError, match="outside axis range"):
            window_and_clean(t, y, None, 5.0)

    def test_bound_a_few_ulps_past_axis_end_is_clamped(self):
        """SI-suffix parsing lands '1500u' a few ulps past an axis ending at
        1.5e-3; that must clamp, not reject with a self-contradicting
        "outside [0, 0.0015]" message."""
        t = np.linspace(0, 0.0015, 100)
        y = np.zeros_like(t)
        past_end = 0.0015 * (1 + 1e-15)  # last-ulp overshoot
        t_out, _, _ = window_and_clean(t, y, None, past_end)
        assert len(t_out) == 100
        just_under_start = -0.0015 * 1e-15
        t_out, _, _ = window_and_clean(t, y, just_under_start, None)
        assert len(t_out) == 100

    def test_inverted_window(self):
        t = np.linspace(0, 1, 100)
        y = np.zeros_like(t)
        with pytest.raises(ValueError, match="must be less than"):
            window_and_clean(t, y, 0.8, 0.2)

    def test_descending_axis_refused_by_default(self):
        # A strictly-decreasing axis is corruption for a time/frequency axis,
        # so it is refused unless the caller opts in.
        t = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
        y = t * 2.0
        with pytest.raises(ValueError, match="monotonically"):
            window_and_clean(t, y, None, None)

    def test_descending_axis_flipped_when_allowed(self):
        # A descending DC sweep (e.g. ``.dc V1 5 0 -1``) is a legitimate
        # ordering: allow_descending flips axis + wave together to ascending.
        t = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
        y = t * 2.0  # y tracks t so we can confirm the pairing survives the flip
        t_out, y_out, _ = window_and_clean(t, y, None, None, allow_descending=True)
        assert np.all(np.diff(t_out) >= 0)  # now ascending
        assert np.allclose(y_out, t_out * 2.0)  # axis/wave stayed paired
        assert t_out[0] == 0.0 and t_out[-1] == 5.0

    def test_descending_axis_flip_then_window(self):
        # Windowing after the flip uses ascending searchsorted correctly.
        t = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
        y = t.copy()
        t_out, y_out, _ = window_and_clean(t, y, 1.0, 4.0, allow_descending=True)
        assert t_out[0] >= 1.0 and t_out[-1] <= 4.0
        assert np.allclose(y_out, t_out)

    def test_scrambled_axis_refused_even_when_allowed(self):
        # allow_descending only rescues a strictly-decreasing axis, not a
        # genuinely non-monotonic (scrambled) one.
        t = np.array([0.0, 2.0, 1.0, 3.0])
        y = np.zeros_like(t)
        with pytest.raises(ValueError, match="monotonically"):
            window_and_clean(t, y, None, None, allow_descending=True)


# ---------------------------------------------------------------------------
# _interp_crossings
# ---------------------------------------------------------------------------


class TestInterpCrossings:
    def test_linear_ramp(self):
        t = np.linspace(0, 1, 1001)
        y = t  # crosses 0.5 at t=0.5
        cross = _interp_crossings(t, y, 0.5, "rising")
        assert len(cross) == 1
        assert cross[0] == pytest.approx(0.5, abs=1e-3)

    def test_falling_ignored_when_rising_requested(self):
        t = np.linspace(0, 1, 1001)
        y = 1.0 - t
        assert _interp_crossings(t, y, 0.5, "rising") == []
        falling = _interp_crossings(t, y, 0.5, "falling")
        assert len(falling) == 1

    def test_multiple_crossings(self):
        t = np.linspace(0, 1, 10001)
        y = np.sin(2 * np.pi * 3 * t)  # 3 cycles → 3 rising zero-crossings
        cross = _interp_crossings(t, y, 0.0, "rising")
        assert len(cross) == 3

    def test_exact_threshold_sample(self):
        # Sample lands exactly on threshold, then rises: still register
        t = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([-1.0, 0.0, 1.0, 2.0])
        cross = _interp_crossings(t, y, 0.0, "rising")
        assert len(cross) == 1
        assert cross[0] == pytest.approx(1.0, abs=1e-9)

    def test_no_crossing(self):
        t = np.linspace(0, 1, 100)
        y = np.full_like(t, 2.0)
        assert _interp_crossings(t, y, 5.0, "rising") == []

    def test_invalid_direction(self):
        with pytest.raises(ValueError, match="direction must be"):
            _interp_crossings(np.zeros(3), np.zeros(3), 0.0, "sideways")


# ---------------------------------------------------------------------------
# analyze_edge
# ---------------------------------------------------------------------------


def _linear_edge(
    t0: float,
    t1: float,
    v0: float,
    v1: float,
    n: int = 2001,
    pre_pad: float = 0.1,
    post_pad: float = 0.1,
):
    """Build a transient that sits at v0, linearly ramps v0→v1 over [t0,t1], then sits at v1."""
    total_start = t0 - pre_pad
    total_end = t1 + post_pad
    t = np.linspace(total_start, total_end, n)
    y = np.where(
        t <= t0,
        v0,
        np.where(t >= t1, v1, v0 + (v1 - v0) * (t - t0) / (t1 - t0)),
    )
    return t, y


class TestAnalyzeEdge:
    def test_ideal_rising_10_90(self):
        # Linear rise 0→1 over [1ms, 2ms] → 10-90% rise time = 0.8 ms
        # Slew rate (standard): threshold_delta / transition_time = 0.8V / 0.8ms = 1000 V/s
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        result = analyze_edge(t, y)
        assert result["is_rise_time"] is True
        assert result["transition_time"] == pytest.approx(0.8e-3, rel=1e-3)
        assert result["slew_rate"] == pytest.approx(1000.0, rel=1e-3)
        assert result["low_level"] == pytest.approx(0.0, abs=1e-6)
        assert result["high_level"] == pytest.approx(1.0, abs=1e-6)

    def test_ideal_falling(self):
        t, y = _linear_edge(1e-3, 2e-3, 1.0, 0.0)
        result = analyze_edge(t, y)
        assert result["is_rise_time"] is False
        assert result["edge_direction"] == "falling"
        assert result["transition_time"] == pytest.approx(0.8e-3, rel=1e-3)

    def test_20_80_thresholds(self):
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        result = analyze_edge(t, y, low_pct=20, high_pct=80)
        assert result["transition_time"] == pytest.approx(0.6e-3, rel=1e-3)

    def test_level_override_corrects_biased_auto(self):
        # Rise 0→1 over [1 ms, 2 ms] sampled the way an adaptive timestep
        # samples it: sparse on the flat rails, dense along the ramp. The
        # leading 10% of samples then reaches ~0.09 V up the ramp, so the auto
        # low level sits above the true 0 V rail and shortens the 10-90 time.
        # Overriding the rails restores the exact 0.8 ms.
        t = np.concatenate(
            [
                np.linspace(0.9e-3, 1e-3, 20, endpoint=False),
                np.linspace(1e-3, 2e-3, 2001),
                np.linspace(2e-3, 2.1e-3, 21)[1:],
            ]
        )
        y = np.clip((t - 1e-3) / 1e-3, 0.0, 1.0)
        auto = analyze_edge(t, y)
        assert auto["low_level"] > 0.03
        assert auto["transition_time"] < 0.78e-3
        result = analyze_edge(t, y, low_level=0.0, high_level=1.0)
        assert result["low_level"] == pytest.approx(0.0, abs=1e-9)
        assert result["high_level"] == pytest.approx(1.0, abs=1e-9)
        assert result["transition_time"] == pytest.approx(0.8e-3, rel=1e-6)

    def test_level_override_rejects_inverted(self):
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        with pytest.raises(ValueError, match="must exceed"):
            analyze_edge(t, y, low_level=1.0, high_level=0.0)

    def test_edge_at_window_start_warns_biased_levels(self):
        # Regression: an edge ramping from the very first sample makes the
        # leading-10% window straddle the transition, biasing the auto rail
        # estimate. analyze_edge must surface an advisory (it previously stayed
        # silent, unlike analyze_pulse_response). transition_time stays usable.
        t, y = _linear_edge(0.0, 1e-3, 0.0, 1.0, pre_pad=0.0, post_pad=5e-3)
        result = analyze_edge(t, y)
        assert any("biased" in w.lower() for w in result["warnings"])

    def test_clean_edge_has_no_bias_warning(self):
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        result = analyze_edge(t, y)
        assert not any("biased" in w.lower() for w in result["warnings"])

    def test_level_override_suppresses_bias_warning(self):
        # Explicit rails mean the user took control — no auto-bias advisory.
        t, y = _linear_edge(0.0, 1e-3, 0.0, 1.0, pre_pad=0.0, post_pad=5e-3)
        result = analyze_edge(t, y, low_level=0.0, high_level=1.0)
        assert not any("biased" in w.lower() for w in result["warnings"])

    def test_high_level_only_still_warns_biased_low_rail(self):
        # Partial-override case: a rising edge biased at the START feeds the LOW
        # rail. Pinning only high_level leaves the low rail auto, so the advisory
        # must still fire (a combined "both auto" gate would skip it).
        t, y = _linear_edge(0.0, 1e-3, 0.0, 1.0, pre_pad=0.0, post_pad=5e-3)
        result = analyze_edge(t, y, high_level=1.0)
        assert any("biased" in w.lower() for w in result["warnings"])

    def test_low_level_only_still_warns_biased_high_rail(self):
        # Mirror case: a rising edge biased at the END feeds the HIGH rail.
        # Pinning only low_level leaves the high rail auto → advisory must fire.
        t, y = _linear_edge(5e-3, 6e-3, 0.0, 1.0, pre_pad=5e-3, post_pad=0.0)
        result = analyze_edge(t, y, low_level=0.0)
        assert any("biased" in w.lower() for w in result["warnings"])

    def test_pinned_rail_suppresses_only_its_own_side(self):
        # Biased START + pinned low_level (the rail the start window feeds on a
        # rising edge) → that side is suppressed and, with a clean end, no warning.
        t, y = _linear_edge(0.0, 1e-3, 0.0, 1.0, pre_pad=0.0, post_pad=5e-3)
        result = analyze_edge(t, y, low_level=0.0)
        assert not any("biased" in w.lower() for w in result["warnings"])

    def test_no_edge_flat(self):
        t = np.linspace(0, 1, 1000)
        y = np.full_like(t, 5.0)
        with pytest.raises(ValueError, match="No edge detected"):
            analyze_edge(t, y)

    def test_invalid_thresholds(self):
        t, y = _linear_edge(0, 1, 0, 1)
        with pytest.raises(ValueError, match="low_pct < high_pct"):
            analyze_edge(t, y, low_pct=90, high_pct=10)

    def test_direction_mismatch_errors(self):
        # Pure rising edge: asking for falling finds no falling mid-crossings → error.
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        with pytest.raises(ValueError, match="No falling edge"):
            analyze_edge(t, y, edge="falling")

    def test_direction_mismatch_bipolar(self):
        # Signal rises then falls; requesting falling with bad auto should still
        # find the falling section — but our algorithm uses window endpoints
        # for level detection, so if ends are equal, it errors. This documents
        # that behavior.
        t = np.linspace(0, 2e-3, 2001)
        y = np.where(t < 1e-3, t / 1e-3, 2.0 - t / 1e-3)  # triangle 0→1→0
        with pytest.raises(ValueError, match="No edge detected"):
            analyze_edge(t, y)

    def test_full_pulse_no_false_direction_warning(self):
        # Regression: a window capturing a FULL pulse (rise to 12 then fall to
        # ~0) has its leading/trailing 10% on near-equal rails, so the
        # endpoint-derived direction is meaningless. With edge="rising"
        # explicitly requested and a clean rising edge present, analyze_edge
        # must NOT warn "window shows falling transition" — that endpoint
        # heuristic is a false positive here. (The net |end-start| is tiny vs
        # the peak-to-peak swing, which is what flags the full pulse.)
        t = np.linspace(0, 10e-3, 4001)
        y = np.piecewise(
            t,
            [
                t < 3e-3,
                (t >= 3e-3) & (t < 4e-3),
                (t >= 4e-3) & (t < 7e-3),
                (t >= 7e-3) & (t < 8e-3),
                t >= 8e-3,
            ],
            [
                0.5,
                lambda tt: 0.5 + (12.0 - 0.5) * (tt - 3e-3) / 1e-3,
                12.0,
                lambda tt: 12.0 - 12.0 * (tt - 7e-3) / 1e-3,
                0.0,
            ],
        )
        result = analyze_edge(t, y, edge="rising", low_level=0.0, high_level=12.0)
        assert result["edge_direction"] == "rising"
        assert not any("falling transition" in w for w in result["warnings"])

    def test_edge_index_out_of_range(self):
        t = np.linspace(0, 1, 1001)
        y = np.where(t < 0.5, 0.0, 1.0)
        with pytest.raises(ValueError, match="edge_index=5"):
            analyze_edge(t, y, edge_index=5)


# ---------------------------------------------------------------------------
# analyze_pulse_response
# ---------------------------------------------------------------------------


def _second_order_step(
    zeta: float,
    wn: float,
    t_end: float,
    n: int = 5001,
    final: float = 1.0,
    pre_pad: float | None = None,
):
    """Exact step response of an underdamped 2nd-order system 1/(s^2+2*zeta*wn*s+wn^2).

    Returns (t, y). Pre-pads with a flat 0 plateau so auto-level detection
    picks up initial=0 correctly. ``pre_pad`` defaults to ~10% of t_end.
    """
    if pre_pad is None:
        pre_pad = 0.1 * t_end
    n_pre = int(n * pre_pad / (pre_pad + t_end))
    n_step = n - n_pre
    t_pre = np.linspace(-pre_pad, 0, n_pre, endpoint=False) if n_pre > 0 else np.array([])
    t_step = np.linspace(0, t_end, n_step)
    if zeta < 1:
        wd = wn * math.sqrt(1 - zeta**2)
        phi = math.atan2(math.sqrt(1 - zeta**2), zeta)
        y_step = final * (
            1 - np.exp(-zeta * wn * t_step) / math.sqrt(1 - zeta**2) * np.sin(wd * t_step + phi)
        )
    elif zeta == 1:
        y_step = final * (1 - np.exp(-wn * t_step) * (1 + wn * t_step))
    else:
        r = math.sqrt(zeta**2 - 1)
        s1 = -wn * (zeta - r)
        s2 = -wn * (zeta + r)
        y_step = final * (1 + (s2 * np.exp(s1 * t_step) - s1 * np.exp(s2 * t_step)) / (s1 - s2))
    y_pre = np.zeros(n_pre)
    t = np.concatenate([t_pre, t_step])
    y = np.concatenate([y_pre, y_step])
    return t, y


# Converging reflection plateaus of the still-ringing-line fixtures: flat tail
# at the final level, in the settle band only for that last plateau.
_STAIRCASE_LEVELS = np.array([0.0, 5.0, 2.0, 4.5, 2.5, 4.2, 2.8, 4.109])


def _ringing_staircase() -> tuple[np.ndarray, np.ndarray]:
    """A still-ringing line frozen mid-oscillation: plateaus flipping every
    5 ns through converging levels. The tail is perfectly flat at the final
    level (defeating the trailing-noise gate) but the signal is inside the
    ±2% settle band only for that last plateau.

    Returns (t, y).
    """
    t = np.linspace(0, 40e-9, 2001)
    idx = np.minimum((t // 5e-9).astype(int), len(_STAIRCASE_LEVELS) - 1)
    return t, _STAIRCASE_LEVELS[idx]


class TestAnalyzePulseResponse:
    def test_underdamped_overshoot_matches_analytical(self):
        # Classic 2nd-order formula: Mp = exp(-pi*zeta / sqrt(1-zeta^2)) * 100
        zeta = 0.2
        wn = 2 * math.pi * 1000  # 1kHz natural
        expected_overshoot = math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2)) * 100
        t, y = _second_order_step(zeta, wn, t_end=20e-3, n=20001)
        result = analyze_pulse_response(t, y)
        assert result["direction"] == "rising"
        assert result["overshoot_pct"] == pytest.approx(expected_overshoot, rel=0.05)
        assert result["final_value"] == pytest.approx(1.0, abs=0.02)

    def test_overdamped_no_overshoot(self):
        t, y = _second_order_step(zeta=2.0, wn=2 * math.pi * 100, t_end=0.1)
        result = analyze_pulse_response(t, y)
        assert result["overshoot_pct"] == 0.0
        assert result["direction"] == "rising"

    def test_overshoot_with_pre_edge_ripple(self):
        # A tiny ripple on the pre-edge baseline used to make find_peaks'
        # FIRST local peak the ripple (non-positive in overshoot
        # coordinates), silently reporting 0.0% on a real ~52.7% overshoot.
        # The largest positive local peak must win, not the first one.
        zeta = 0.2
        wn = 2 * math.pi * 1000
        expected = math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2)) * 100
        t, y = _second_order_step(zeta, wn, t_end=20e-3, n=20001)
        y = y + np.where(t < 0, 0.002 * np.sin(2 * math.pi * 20e3 * t), 0.0)
        result = analyze_pulse_response(t, y)
        assert result["overshoot_pct"] == pytest.approx(expected, rel=0.05)
        assert result["peak_value"] == pytest.approx(1 + expected / 100, rel=0.02)

    def test_falling_step(self):
        # Invert a rising step to get a falling one
        t, y = _second_order_step(zeta=0.2, wn=2 * math.pi * 1000, t_end=20e-3)
        y_fall = 1.0 - y
        result = analyze_pulse_response(t, y_fall)
        assert result["direction"] == "falling"
        assert result["overshoot_pct"] is not None and result["overshoot_pct"] > 0

    def test_no_step(self):
        t = np.linspace(0, 1, 1000)
        y = np.full_like(t, 3.3)
        with pytest.raises(ValueError, match="No step detected"):
            analyze_pulse_response(t, y)

    def test_explicit_initial_final(self):
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        result = analyze_pulse_response(t, y, initial_value=0.0, final_value=1.0)
        assert result["initial_value"] == 0.0
        assert result["final_value"] == 1.0

    def test_never_settles(self):
        # A signal that keeps oscillating without decay
        t = np.linspace(0, 10e-3, 5001)
        y = 1.0 + 0.5 * np.sin(2 * np.pi * 1000 * t)
        # Provide explicit initial/final: initial=1.0, final=1.0 → no step, so
        # inject a fake initial
        with pytest.raises(ValueError, match="No step detected"):
            analyze_pulse_response(t, y)

    def test_settles(self):
        # Light ringing that dies within window; pad pre-step plateau.
        t_pre = np.linspace(-1e-3, 0, 500, endpoint=False)
        t_step = np.linspace(0, 10e-3, 5001)
        y_pre = np.zeros_like(t_pre)
        y_step = 1.0 - np.exp(-500 * t_step) * np.cos(2 * np.pi * 500 * t_step)
        t = np.concatenate([t_pre, t_step])
        y = np.concatenate([y_pre, y_step])
        result = analyze_pulse_response(t, y, band_pct=2.0)
        assert result["settling_time"] is not None
        assert 0 < result["settling_time"] < 11e-3

    def test_settling_time_interpolated_on_coarse_grid(self):
        # Step 0->1 into a 1st-order RC (tau=100 ns) sampled on a coarse grid
        # whose timestep (60 ns) is comparable to tau. The first IN-BAND sample
        # lands a whole timestep late; interpolating the band crossing recovers
        # the analytic settle time (tau*ln(50) for +/-2%), and the coarse local
        # timestep is surfaced as a warning. Window starts at the step (t[0]=0),
        # matching a real .tran run.
        tau = 100e-9
        t = np.arange(0.0, 2e-6, 60e-9)
        y = 1.0 - np.exp(-t / tau)
        result = analyze_pulse_response(t, y, initial_value=0.0, final_value=1.0, band_pct=2.0)
        analytic = tau * math.log(50)  # ~391.2 ns
        st = result["settling_time"]
        assert st is not None
        assert st == pytest.approx(analytic, rel=0.05)
        # ... and closer than the raw first-in-band sample (a full 60 ns step late).
        assert abs(st - analytic) < abs(420e-9 - analytic)
        assert any("coarse" in w.lower() for w in result["warnings"])

    def test_settling_time_fine_grid_no_coarse_warning(self):
        tau = 100e-9
        t = np.arange(0.0, 2e-6, 1e-9)
        y = 1.0 - np.exp(-t / tau)
        result = analyze_pulse_response(t, y, initial_value=0.0, final_value=1.0, band_pct=2.0)
        assert result["settling_time"] == pytest.approx(tau * math.log(50), rel=0.01)
        assert not any("coarse" in w.lower() for w in result["warnings"])

    def test_window_straddles_edge_falls_back_to_first_sample(self):
        """When the leading 10% straddles the input edge, the auto-detected
        initial_value is unreliable. Instead of refusing outright, the
        analysis falls back to y[0] (which IS the level at t_start) and
        emits a warning so the caller knows the auto-level was bypassed.
        """
        # No pre-pad: window starts at t=0 with the step right there.
        t, y = _second_order_step(zeta=0.2, wn=2 * math.pi * 1000, t_end=20e-3, pre_pad=0.0)
        result = analyze_pulse_response(t, y)
        assert result["initial_value"] == pytest.approx(float(y[0]), abs=1e-9)
        assert any("initial_value" in w for w in result["warnings"])

    def test_explicit_initial_bypasses_variance_check(self):
        """Variance check fires only on the auto path; explicit values are honored
        and produce no warning."""
        t, y = _second_order_step(zeta=0.2, wn=2 * math.pi * 1000, t_end=20e-3, pre_pad=0.0)
        # User accepts the responsibility by passing initial_value explicitly.
        result = analyze_pulse_response(t, y, initial_value=0.0)
        assert result["initial_value"] == 0.0
        assert result["overshoot_pct"] is not None and result["overshoot_pct"] > 0
        assert not any("initial_value" in w for w in result["warnings"])

    def test_unsettled_signal_falls_back_to_last_sample(self):
        """When the response hasn't settled by window end, the analysis
        falls back to y[-1] for final_value with a warning rather than
        raising."""
        t, y = _second_order_step(zeta=0.05, wn=2 * math.pi * 1000, t_end=2e-3, n=2001)
        result = analyze_pulse_response(t, y)
        assert result["final_value"] == pytest.approx(float(y[-1]), abs=1e-9)
        assert any("final_value" in w for w in result["warnings"])

    def test_both_ends_noisy_surfaces_warnings_not_raises(self):
        """When BOTH ends are inside the transient, the surfacer no longer
        hard-fails: it falls back to the boundary samples on both sides and
        surfaces a warning for each, returning a best-effort result the caller
        can judge."""
        # Tiny window placed entirely inside the ringing region.
        t = np.linspace(0.5e-3, 1.5e-3, 5001)
        wn = 2 * math.pi * 5000
        y = 1.0 - np.exp(-0.05 * wn * t) * np.cos(wn * t)
        result = analyze_pulse_response(t, y)
        # Both boundary-sample fallbacks fire and are surfaced.
        assert any("initial_value" in w for w in result["warnings"])
        assert any("final_value" in w for w in result["warnings"])
        # Machine-readable: the bootstrap is flagged, but metrics stay finite
        # (boundary-sample delta is real, not the full-pulse ~0 baseline).
        assert "levels_bootstrapped_from_boundary" in result["quality"]
        assert result["overshoot_pct"] is not None

    def test_ringing_tail_suppresses_false_settling_time(self):
        """On a still-ringing tail the auto final-value lands on a ripple sample,
        not the DC asymptote, so a settle band anchored to it can report a
        definite-looking (but false) settling_time. When the trailing window is
        too noisy to trust the final level, settling_time is suppressed rather
        than emitted."""
        # Heavily underdamped, cut off while still ringing (~0.5 ripple at end).
        t, y = _second_order_step(zeta=0.05, wn=2 * math.pi * 1000, t_end=2e-3, n=2001)
        auto = analyze_pulse_response(t, y)
        # Trailing window is noisy -> final bootstrapped -> settling untrustworthy.
        assert "levels_bootstrapped_from_boundary" in auto["quality"]
        assert auto["settling_time"] is None
        assert any("settling_time suppressed" in w for w in auto["warnings"])
        # A distinct flag marks this as UNKNOWN, not "never settled", so the tool
        # renderer can tell the two null states apart.
        assert "settling_final_value_from_noisy_tail" in auto["quality"]
        # Escape hatch: pinning final_value to the same boundary sample clears
        # end_noisy, so the metric that WAS being emitted comes back finite —
        # proving the auto path suppressed a real number, it didn't just fail.
        explicit = analyze_pulse_response(t, y, initial_value=0.0, final_value=float(y[-1]))
        assert explicit["settling_time"] is not None

    def test_flat_wrong_plateau_dwell_gate_suppresses_settling_time(self):
        """A ringing staircase paused FLAT on its last plateau passes the
        trailing-noise gate (end stddev ~0) yet enters the settle band only
        just before the window ends — the auto final value comes from that
        same short tail, so a settling_time anchored to it is
        indistinguishable from a still-ringing line. The dwell gate nulls it."""
        t, y = _ringing_staircase()
        auto = analyze_pulse_response(t, y)
        assert auto["settling_time"] is None
        assert "settling_dwell_near_window_end" in auto["quality"]
        assert any("final_value" in w for w in auto["warnings"])
        # Overshoot/undershoot stay — same policy as the noisy-tail suppression.
        assert auto["overshoot_pct"] is not None
        assert auto["undershoot_pct"] is not None

    def test_dwell_gate_escape_hatch_explicit_final_value(self):
        """An explicit final_value pins the asymptote independently of the
        tail, so the dwell gate does not fire and the (late but real) settle
        against that asymptote is returned."""
        t, y = _ringing_staircase()
        explicit = analyze_pulse_response(t, y, final_value=4.109)
        assert explicit["settling_time"] is not None
        assert "settling_dwell_near_window_end" not in explicit["quality"]

    def test_sparse_settled_tail_not_falsely_suppressed(self):
        """Adaptive .tran stepping leaves a genuinely settled flat tail with
        few samples, so the last-10%-of-SAMPLES slice can span most of the
        window. The dwell yardstick is a time fraction, not that slice — a
        signal settled for ~80% of the span keeps its settling_time even when
        nearly all samples sit in the transient."""
        t_dense = np.linspace(0.0, 0.3, 300, endpoint=False)
        y_dense = 1.0 - np.exp(-t_dense / 0.05)
        t_sparse = np.array([0.4, 0.55, 0.7, 0.85, 1.0])
        y_sparse = np.ones(5)
        t = np.concatenate([t_dense, t_sparse])
        y = np.concatenate([y_dense, y_sparse])
        auto = analyze_pulse_response(t, y)
        assert auto["settling_time"] is not None
        assert "settling_dwell_near_window_end" not in auto["quality"]
        assert not any("settling_time suppressed" in w for w in auto["warnings"])

    def test_compressed_staircase_still_suppressed(self):
        """Waveform compression can hand the same ringing staircase over as a
        handful of samples (one per plateau). The time-fraction yardstick
        still fires there — a sample-derived yardstick would be zero below 20
        samples and silently ship the false settling_time. The suppressed
        result also must not carry the interpolation-accuracy warning, which
        would describe a settling_time that is null in the output."""
        t = np.arange(8) * 5e-9
        auto = analyze_pulse_response(t, _STAIRCASE_LEVELS)
        assert auto["settling_time"] is None
        assert "settling_dwell_near_window_end" in auto["quality"]
        assert not any("interpolated across a coarse" in w for w in auto["warnings"])

    def test_invalid_tolerance(self):
        t, y = _linear_edge(1e-3, 2e-3, 0.0, 1.0)
        with pytest.raises(ValueError, match="must be positive"):
            analyze_pulse_response(t, y, band_pct=-1.0)

    @pytest.mark.parametrize("tolerance_pct", [2.0, 0.5])
    def test_first_order_settling_time_matches_analytic(self, tolerance_pct: float):
        # y = 1 - exp(-(t - t0)/tau) enters the ±p% band at tau*ln(100/p)
        # after the step. The window starts at the step edge t0 = 5 ms, not at
        # t = 0, and settling_time is measured from the window start.
        tau, t0 = 1e-4, 5e-3
        t = t0 + np.linspace(0.0, 10 * tau, 10001)
        y = 1.0 - np.exp(-(t - t0) / tau)
        result = analyze_pulse_response(
            t, y, initial_value=0.0, final_value=1.0, band_pct=tolerance_pct
        )
        assert result["settling_time"] == pytest.approx(
            tau * math.log(100 / tolerance_pct), rel=1e-6
        )


# ---------------------------------------------------------------------------
# analyze_timing_between
# ---------------------------------------------------------------------------


class TestAnalyzeTimingBetween:
    def test_known_delay(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 0.0, 1.0)
        yb = np.where(t < 0.5, 0.0, 1.0)
        result = analyze_timing_between(t, ya, yb)
        assert result["delay"] == pytest.approx(0.2, abs=1e-3)
        assert result["t_a"] == pytest.approx(0.3, abs=1e-3)
        assert result["t_b"] == pytest.approx(0.5, abs=1e-3)

    def test_signal_b_leads_negative_delay(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.5, 0.0, 1.0)
        yb = np.where(t < 0.3, 0.0, 1.0)
        result = analyze_timing_between(t, ya, yb)
        assert result["delay"] == pytest.approx(-0.2, abs=1e-3)

    def test_asymmetric_rails(self):
        # V_in 0-3V, V_out 0-1.8V, 50% each should still find the transitions
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 0.0, 3.0)
        yb = np.where(t < 0.4, 0.0, 1.8)
        result = analyze_timing_between(t, ya, yb)
        assert result["threshold_a_used"] == pytest.approx(1.5, abs=0.01)
        assert result["threshold_b_used"] == pytest.approx(0.9, abs=0.01)
        assert result["delay"] == pytest.approx(0.1, abs=1e-3)

    def test_no_crossing_a(self):
        t = np.linspace(0, 1, 1000)
        ya = np.full_like(t, 1.0)
        yb = np.where(t < 0.5, 0.0, 1.0)
        with pytest.raises(ValueError, match="constant"):
            analyze_timing_between(t, ya, yb)

    def test_explicit_absolute_threshold(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 0.0, 2.0)
        yb = np.where(t < 0.5, 0.0, 2.0)
        result = analyze_timing_between(t, ya, yb, threshold_a=1.0, threshold_b=1.0)
        assert result["threshold_a_used"] == 1.0
        assert result["threshold_b_used"] == 1.0

    def test_falling_direction(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 1.0, 0.0)
        yb = np.where(t < 0.5, 1.0, 0.0)
        result = analyze_timing_between(t, ya, yb, direction_a="falling", direction_b="falling")
        assert result["delay"] == pytest.approx(0.2, abs=1e-3)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="equal length"):
            analyze_timing_between(np.zeros(5), np.zeros(5), np.zeros(6))

    def test_all_edge_pairs_aggregate(self):
        """Dead-time audits need min/max over ALL edge pairs, not the first —
        here the second pair's delay (0.05) is smaller than the first's (0.1)."""
        t = np.linspace(0, 1, 100001)
        ya = ((t >= 0.1) & (t < 0.2)) | ((t >= 0.5) & (t < 0.6))
        yb = ((t >= 0.2) & (t < 0.3)) | ((t >= 0.65) & (t < 0.75))
        result = analyze_timing_between(t, ya.astype(float), yb.astype(float))
        # First-pair fields unchanged (rising edges at 0.1 → 0.2).
        assert result["delay"] == pytest.approx(0.1, abs=1e-3)
        # Aggregates over both pairs: (0.1→0.2)=0.1 and (0.5→0.65)=0.15.
        assert result["pair_count"] == 2
        assert result["delay_min"] == pytest.approx(0.1, abs=1e-3)
        assert result["delay_max"] == pytest.approx(0.15, abs=1e-3)
        assert result["delay_min_at"] == pytest.approx(0.1, abs=1e-3)
        assert result["delay_max_at"] == pytest.approx(0.5, abs=1e-3)
        assert result["delay_mean"] == pytest.approx(0.125, abs=1e-3)
        assert any("delay_min" in w for w in result["warnings"])

    def test_single_pair_aggregate_matches_first(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 0.0, 1.0)
        yb = np.where(t < 0.5, 0.0, 1.0)
        result = analyze_timing_between(t, ya, yb)
        assert result["pair_count"] == 1
        assert result["delay_min"] == pytest.approx(result["delay"], abs=1e-9)
        assert result["warnings"] == []

    def test_nth_selects_same_index_crossings(self):
        t = np.linspace(0, 1, 100001)
        ya = ((t >= 0.1) & (t < 0.2)) | ((t >= 0.5) & (t < 0.6))
        yb = ((t >= 0.2) & (t < 0.3)) | ((t >= 0.65) & (t < 0.75))
        result = analyze_timing_between(
            t,
            ya.astype(float),
            yb.astype(float),
            nth=2,
        )
        assert result["t_a"] == pytest.approx(0.5, abs=1e-3)
        assert result["t_b"] == pytest.approx(0.65, abs=1e-3)
        assert result["delay"] == pytest.approx(0.15, abs=1e-3)

    def test_nth_rejects_missing_crossing(self):
        t = np.linspace(0, 1, 10001)
        ya = np.where(t < 0.3, 0.0, 1.0)
        yb = np.where(t < 0.5, 0.0, 1.0)
        with pytest.raises(ValueError, match="nth=2 is unavailable"):
            analyze_timing_between(t, ya, yb, nth=2)

    def test_nth_rejects_crossing_missing_only_on_signal_b(self):
        # signal_a has two rising edges and signal_b one: the second pair
        # does not exist, which is the documented ValueError, not an IndexError.
        t = np.linspace(0, 1, 10001)
        ya = (((t >= 0.1) & (t < 0.2)) | ((t >= 0.5) & (t < 0.6))).astype(float)
        yb = np.where(t < 0.3, 0.0, 1.0)
        with pytest.raises(ValueError, match="nth=2 is unavailable"):
            analyze_timing_between(t, ya, yb, nth=2)


# ---------------------------------------------------------------------------
# analyze_periodic
# ---------------------------------------------------------------------------


class TestAnalyzePeriodic:
    def test_bimodal_edge_spacing_warns(self):
        # Ringing/glitches near the threshold add extra crossings, so some
        # periods are far shorter than the mean. The frequency would read ~2x;
        # surface the uneven spacing rather than silently report it.
        t = np.linspace(0, 1.2, 12001)
        y = np.zeros_like(t)
        for c in (0.05, 0.1, 0.5, 0.55, 1.0, 1.05):  # pairs -> short,long,short...
            y[(t >= c) & (t < c + 0.01)] = 1.0
        result = analyze_periodic(t, y, threshold=0.5)
        assert any("edge spacing" in w.lower() for w in result["warnings"])

    def test_square_wave_50_duty(self):
        freq = 1000.0
        period = 1.0 / freq
        t = np.linspace(0, 5 * period, 50001)  # 5 periods
        # Use sign to get a clean square wave
        y = np.where(np.sin(2 * np.pi * freq * t) >= 0, 1.0, 0.0)
        result = analyze_periodic(t, y)
        assert result["period"] == pytest.approx(period, rel=1e-3)
        assert result["frequency"] == pytest.approx(freq, rel=1e-3)
        assert result["duty_cycle_pct"] == pytest.approx(50.0, abs=0.5)

    def test_40_duty_cycle(self):
        freq = 1000.0
        period = 1.0 / freq
        t = np.linspace(0, 10 * period, 100001)
        phase = (t * freq) % 1.0
        y = np.where(phase < 0.4, 1.0, 0.0)
        result = analyze_periodic(t, y)
        assert result["duty_cycle_pct"] == pytest.approx(40.0, abs=1.0)

    def test_frequency_from_sine(self):
        freq = 500.0
        t = np.linspace(0, 10 / freq, 100001)
        y = np.sin(2 * np.pi * freq * t)
        result = analyze_periodic(t, y)
        assert result["frequency"] == pytest.approx(freq, rel=1e-3)

    def test_constant_signal_errors(self):
        t = np.linspace(0, 1, 1000)
        y = np.full_like(t, 2.5)
        with pytest.raises(ValueError, match="constant"):
            analyze_periodic(t, y)

    def test_too_few_periods(self):
        # Only half a period
        t = np.linspace(0, 0.5e-3, 1000)
        y = np.sin(2 * np.pi * 1000 * t)
        with pytest.raises(ValueError, match="rising edge"):
            analyze_periodic(t, y, min_periods=3)

    def test_threshold_out_of_range(self):
        freq = 1000.0
        t = np.linspace(0, 5 / freq, 5000)
        y = np.sin(2 * np.pi * freq * t)  # range [-1, 1]
        with pytest.raises(ValueError, match="strictly between"):
            analyze_periodic(t, y, threshold=5.0)

    def test_jitter_measurement(self):
        # Edge-to-edge intervals drawn from N(1 ms, 10 us); the signal is high
        # between edges 0-1, 2-3, ... so the rising edges are edges[0::2] and
        # jitter_rms is the population std of the periods between them.
        interval = 1e-3
        rng = np.random.default_rng(42)
        edges = np.cumsum(rng.normal(interval, interval * 0.01, 50))
        t = np.linspace(0, edges[-1] + interval, 200001)
        y = np.zeros_like(t)
        for i in range(0, len(edges) - 1, 2):
            y[(t >= edges[i]) & (t < edges[i + 1])] = 1.0
        injected_periods = np.diff(edges[0::2])
        result = analyze_periodic(t, y, min_periods=5)
        assert result["num_periods_measured"] == len(injected_periods)
        assert result["period"] == pytest.approx(np.mean(injected_periods), rel=1e-4)
        # Each recovered edge sits within half a sample (~0.13 us) of the
        # injected one, against an injected period spread of ~10 us.
        assert result["jitter_rms"] == pytest.approx(np.std(injected_periods), rel=0.01)


# ---------------------------------------------------------------------------
# compute_measurement_stats
# ---------------------------------------------------------------------------


class TestComputeMeasurementStats:
    def test_basic(self):
        meas = {"fc": [1000.0, 1100.0, 900.0, 1050.0, 950.0]}
        result = compute_measurement_stats(meas)
        entry = result["fc"]
        assert entry["valid_count"] == 5
        assert entry["failure_count"] == 0
        assert entry["min"] == 900.0
        assert entry["max"] == 1100.0
        assert entry["mean"] == pytest.approx(1000.0)
        assert entry["median"] == 1000.0
        assert entry["min_step_index"] == 2  # min at index 2
        assert entry["max_step_index"] == 1  # max at index 1

    def test_with_nulls_no_reason_comes_with(self):
        """A null with no reason is not a failure: it is counted under
        ``reason_not_given``."""
        meas = {"fc": [1000.0, None, 900.0, None, 1100.0]}
        result = compute_measurement_stats(meas)
        entry = result["fc"]
        assert entry["valid_count"] == 3
        assert entry["failure_count"] == 0
        assert entry["no_number"] == {"reason_not_given": 2}
        assert entry["min_step_index"] == 2
        assert entry["max_step_index"] == 4

    def test_all_printed_failed(self):
        meas = {"fc": [None, None, None]}
        result = compute_measurement_stats(meas, reasons={"fc": ["failed_measurements"] * 3})
        entry = result["fc"]
        assert entry["valid_count"] == 0
        assert entry["failure_count"] == 3
        assert entry["no_number"] == {}
        assert entry["min"] is None
        assert entry["histogram"] == []

    def test_single_value_no_histogram(self):
        meas = {"fc": [42.0]}
        result = compute_measurement_stats(meas)
        entry = result["fc"]
        assert entry["valid_count"] == 1
        assert entry["histogram"] == []  # too few for histogram

    def test_histogram_bins(self):
        meas = {"fc": [float(i) for i in range(100)]}
        result = compute_measurement_stats(meas, histogram_bins=5)
        entry = result["fc"]
        assert len(entry["histogram"]) == 5
        assert sum(bin_["count"] for bin_ in entry["histogram"]) == 100

    def test_histogram_bins_zero_skips(self):
        meas = {"fc": [1.0, 2.0, 3.0]}
        result = compute_measurement_stats(meas, histogram_bins=0)
        assert result["fc"]["histogram"] == []

    def test_select_single_measurement(self):
        meas = {"fc": [1.0, 2.0, 3.0], "vp": [10.0, 20.0, 30.0]}
        result = compute_measurement_stats(meas, measurement="fc")
        assert list(result.keys()) == ["fc"]

    def test_unknown_measurement(self):
        meas = {"fc": [1.0]}
        with pytest.raises(ValueError, match="not found"):
            compute_measurement_stats(meas, measurement="missing")

    def test_invalid_bins(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            compute_measurement_stats({"x": [1.0]}, histogram_bins=-1)

    def test_std_single_value_is_zero(self):
        meas = {"fc": [42.0]}
        result = compute_measurement_stats(meas)
        assert result["fc"]["std"] == 0.0

    def test_std_multi_value(self):
        meas = {"fc": [0.0, 10.0]}
        result = compute_measurement_stats(meas)
        # std with ddof=0 of [0, 10] is 5.0
        assert result["fc"]["std"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# compute_signal_stats
# ---------------------------------------------------------------------------


class TestComputeSignalStats:
    def test_dc_signal(self):
        t = np.linspace(0, 1e-3, 1001)
        y = np.full_like(t, 3.14)
        r = compute_signal_stats(t, y)
        assert r["mean"] == pytest.approx(3.14)
        assert r["rms"] == pytest.approx(3.14)
        assert r["std"] == pytest.approx(0.0, abs=1e-12)
        assert r["min"] == pytest.approx(3.14)
        assert r["max"] == pytest.approx(3.14)
        assert r["pk_pk"] == pytest.approx(0.0)
        assert r["abs_mean"] == pytest.approx(3.14)
        assert r["duration"] == pytest.approx(1e-3)
        assert r["num_samples"] == 1001

    def test_t_at_min_t_at_max_locate_extrema(self):
        t = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ... 1.0
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, -2.0, 3.0, 4.0])
        r = compute_signal_stats(t, y)
        assert r["max"] == pytest.approx(5.0)
        assert r["t_at_max"] == pytest.approx(0.5)  # index 5
        assert r["min"] == pytest.approx(-2.0)
        assert r["t_at_min"] == pytest.approx(0.8)  # index 8

    def test_sine_rms_is_amplitude_over_sqrt2(self):
        # Integer number of periods so window RMS equals the analytical value.
        freq = 1000.0
        periods = 10
        t = np.linspace(0, periods / freq, 100001)
        amp = 5.0
        y = amp * np.sin(2 * np.pi * freq * t)
        r = compute_signal_stats(t, y)
        assert r["mean"] == pytest.approx(0.0, abs=1e-3)
        assert r["rms"] == pytest.approx(amp / math.sqrt(2), rel=1e-4)
        assert r["std"] == pytest.approx(amp / math.sqrt(2), rel=1e-4)
        assert r["min"] == pytest.approx(-amp, rel=1e-4)
        assert r["max"] == pytest.approx(amp, rel=1e-4)
        assert r["pk_pk"] == pytest.approx(2 * amp, rel=1e-4)
        # Average rectified value of a sine is 2*amp/pi
        assert r["abs_mean"] == pytest.approx(2 * amp / math.pi, rel=1e-3)

    def test_sine_with_dc_offset(self):
        freq = 1000.0
        t = np.linspace(0, 10 / freq, 100001)
        amp, offset = 2.0, 3.0
        y = offset + amp * np.sin(2 * np.pi * freq * t)
        r = compute_signal_stats(t, y)
        assert r["mean"] == pytest.approx(offset, rel=1e-3)
        # RMS of offset+sine: sqrt(offset^2 + amp^2/2)
        expected_rms = math.sqrt(offset**2 + amp**2 / 2)
        assert r["rms"] == pytest.approx(expected_rms, rel=1e-4)
        # Std strips the DC component
        assert r["std"] == pytest.approx(amp / math.sqrt(2), rel=1e-3)

    def test_square_wave_rms(self):
        # Unit-amplitude square wave (0/1): RMS = sqrt(duty), mean = duty
        t = np.linspace(0, 1.0, 100001)
        duty = 0.3
        phase = (t * 10.0) % 1.0  # 10 periods
        y = np.where(phase < duty, 1.0, 0.0)
        r = compute_signal_stats(t, y)
        assert r["mean"] == pytest.approx(duty, rel=1e-2)
        assert r["rms"] == pytest.approx(math.sqrt(duty), rel=1e-2)

    def test_nonuniform_axis_trapezoidal(self):
        # Irregular sampling: RMS should still be amplitude / sqrt(2).
        rng = np.random.default_rng(0)
        freq = 100.0
        t = np.sort(rng.uniform(0, 10 / freq, size=20001))
        amp = 2.0
        y = amp * np.sin(2 * np.pi * freq * t)
        r = compute_signal_stats(t, y)
        assert r["rms"] == pytest.approx(amp / math.sqrt(2), rel=5e-3)

    def test_single_sample_falls_back(self):
        r = compute_signal_stats(np.array([0.5]), np.array([7.0]))
        assert r["duration"] == 0.0
        assert r["num_samples"] == 1
        assert r["mean"] == pytest.approx(7.0)
        assert r["rms"] == pytest.approx(7.0)
        assert r["std"] == pytest.approx(0.0)

    def test_zero_duration_falls_back(self):
        t = np.array([1.0, 1.0, 1.0])
        y = np.array([2.0, 4.0, 6.0])
        r = compute_signal_stats(t, y)
        assert r["duration"] == 0.0
        assert r["mean"] == pytest.approx(4.0)
        assert r["pk_pk"] == pytest.approx(4.0)

    def test_negative_values(self):
        t = np.linspace(0, 1.0, 1001)
        y = -np.ones_like(t)
        r = compute_signal_stats(t, y)
        assert r["mean"] == pytest.approx(-1.0)
        assert r["rms"] == pytest.approx(1.0)
        assert r["abs_mean"] == pytest.approx(1.0)
        assert r["min"] == pytest.approx(-1.0)
        assert r["max"] == pytest.approx(-1.0)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="different lengths"):
            compute_signal_stats(np.zeros(5), np.zeros(6))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no samples"):
            compute_signal_stats(np.array([]), np.array([]))


# ---------------------------------------------------------------------------
# summarize_trace
# ---------------------------------------------------------------------------


def _summarize(x: np.ndarray, y: np.ndarray, **kw: Any) -> dict[str, Any]:
    """summarize_trace's result as a plain dict, so a test can index any key."""
    return dict(summarize_trace(x, y, **kw))


class TestSummarizeTrace:
    """The per-trace facts plot_waveform returns beside its chart."""

    def test_time_axis_matches_compute_signal_stats(self):
        t = np.array([0.0, 1.0, 3.0, 4.0])  # non-uniform, like LTspice's timestep
        y = np.array([0.0, 2.0, 2.0, -1.0])
        want = compute_signal_stats(t, y)
        s = _summarize(t, y, time_weighted_mean=True)
        assert s["min"] == want["min"] and s["max"] == want["max"]
        assert s["x_at_min"] == want["t_at_min"] and s["x_at_max"] == want["t_at_max"]
        assert s["mean"] == pytest.approx(want["mean"])
        assert s["initial"] == 0.0 and s["final"] == -1.0
        assert "non_finite" not in s

    def test_sweep_axis_has_no_mean(self):
        s = _summarize(
            np.array([5.0, 4.0, 3.0]), np.array([1.0, 3.0, 2.0]), time_weighted_mean=False
        )
        assert "mean" not in s
        assert s["x_at_max"] == 4.0

    def test_non_finite_samples_are_counted_and_left_out(self):
        t = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([1.0, np.nan, 3.0, np.inf])
        s = _summarize(t, y, time_weighted_mean=True)
        assert s["non_finite"] == 2
        assert s["min"] == 1.0 and s["max"] == 3.0 and s["x_at_max"] == 2.0
        # The mean integrates the finite samples, as the signal_stats recipe does.
        assert s["mean"] == pytest.approx(2.0)
        assert s["initial"] == 1.0
        assert s["final"] is None  # the last sample itself is not finite

    def test_no_finite_sample_gives_nulls_not_nan(self):
        s = _summarize(np.array([0.0, 1.0]), np.array([np.nan, np.nan]), time_weighted_mean=True)
        assert s["non_finite"] == 2
        for key in ("min", "max", "x_at_min", "x_at_max", "mean", "initial", "final"):
            assert s[key] is None

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="different lengths"):
            summarize_trace(np.zeros(3), np.zeros(4), time_weighted_mean=False)


# ---------------------------------------------------------------------------
# time_weighted_quantiles
# ---------------------------------------------------------------------------


class TestTimeWeightedQuantiles:
    """Quantiles of the piecewise-linear signal over time, not over samples."""

    def test_non_uniform_steps_weight_by_time_not_by_sample(self):
        # y = t on [0, 1] is exactly piecewise linear, so the fraction of the
        # window it spends at or below v is v and its p-quantile is p. The
        # samples crowd toward t = 0 (the cube of a uniform grid), the way
        # LTspice crowds them around an edge, so the sample median is 0.125.
        t = np.linspace(0.0, 1.0, 2001) ** 3
        y = t.copy()
        levels = [0.01, 0.25, 0.5, 0.9, 0.99]
        r = time_weighted_quantiles(t, y, levels)
        assert r["levels"] == levels
        assert r["values"] == pytest.approx(levels, abs=1e-12)
        assert np.percentile(y, 50) == pytest.approx(0.125, rel=1e-3)
        assert r["values"][2] - np.percentile(y, 50) > 0.37

    def test_densely_sampled_edge_does_not_pull_the_tails_in(self):
        # Low for half the window, a 1 us edge carrying 1000 samples, then high
        # for the rest. Time puts about half the weight on each rail; the
        # samples put most of theirs on the edge.
        edge_t = np.linspace(0.5, 0.5 + 1e-6, 1001)
        t = np.concatenate(([0.0], edge_t, [1.0]))
        y = np.concatenate(([0.0], np.linspace(0.0, 1.0, 1001), [1.0]))
        r = time_weighted_quantiles(t, y, [0.1, 0.25, 0.75, 0.9])
        assert r["values"] == pytest.approx([0.0, 0.0, 1.0, 1.0], abs=1e-9)
        sample = np.percentile(y, [10, 25, 75, 90])
        assert sample == pytest.approx([0.1, 0.25, 0.75, 0.9], abs=2e-3)

    def test_sine_matches_the_arcsine_distribution_on_a_random_grid(self):
        # Over whole periods the fraction of time A*sin spends at or below v is
        # 1/2 + asin(v/A)/pi, so its p-quantile is -A*cos(pi*p).
        rng = np.random.default_rng(1)
        amp = 2.0
        t = np.sort(np.concatenate(([0.0, 1.0], rng.uniform(0.0, 1.0, 40000))))
        y = amp * np.sin(2 * np.pi * 5 * t)
        levels = [0.01, 0.1, 0.5, 0.9, 0.99]
        r = time_weighted_quantiles(t, y, levels)
        expected = [-amp * math.cos(math.pi * p) for p in levels]
        assert r["values"] == pytest.approx(expected, abs=2e-3)

    def test_flat_segments_are_atoms_and_a_level_between_them_lands_on_one(self):
        # 30% of the window at 1, 70% at 0, the jump between them taking no
        # time: every quantile is one of the two rails, never a value between.
        t = np.array([0.0, 0.3, 0.3, 1.0])
        y = np.array([1.0, 1.0, 0.0, 0.0])
        r = time_weighted_quantiles(t, y, [0.0, 0.5, 0.69, 0.71, 1.0])
        assert r["values"] == [0.0, 0.0, 0.0, 1.0, 1.0]

    def test_a_sample_holding_no_time_carries_no_weight(self):
        # A spike on a repeated time point: the sample max is 9, but the signal
        # spends no time above 0, so even the 1.0 quantile is 0.
        t = np.array([0.0, 1.0, 1.0, 1.0, 2.0])
        y = np.array([0.0, 0.0, 9.0, 0.0, 0.0])
        r = time_weighted_quantiles(t, y, [1.0])
        assert r["values"] == [0.0]

    def test_extreme_levels_are_the_extremes_the_signal_holds_for_time(self):
        t = np.linspace(0.0, 1.0, 101)
        y = np.sin(2 * np.pi * t)
        r = time_weighted_quantiles(t, y, [0.0, 1.0])
        assert r["values"] == [float(y.min()), float(y.max())]

    def test_values_follow_the_level_order_given(self):
        t = np.linspace(0.0, 1.0, 11)
        r = time_weighted_quantiles(t, t, [0.9, 0.1, 0.5])
        assert r["levels"] == [0.9, 0.1, 0.5]
        assert r["values"] == pytest.approx([0.9, 0.1, 0.5], abs=1e-12)

    def test_non_finite_samples_are_dropped_counted_and_bridged(self):
        t = np.linspace(0.0, 1.0, 101)
        y = t.copy()
        y[[10, 40, 41, 70]] = [np.nan, np.inf, -np.inf, np.nan]
        r = time_weighted_quantiles(t, y, [0.25, 0.75])
        assert r["dropped_nonfinite"] == 4
        assert r["num_samples"] == 97
        # A straight line bridged across the gaps is still the same line.
        assert r["values"] == pytest.approx([0.25, 0.75], abs=1e-12)

    def test_window_bounds_select_the_span(self):
        t = np.linspace(0.0, 2.0, 201)
        y = np.where(t < 1.0, 0.0, 5.0)
        r = time_weighted_quantiles(t, y, [0.01, 0.99], t_start=1.2, t_end=2.0)
        assert r["values"] == pytest.approx([5.0, 5.0])
        assert r["t_start"] == pytest.approx(1.2)
        assert r["t_end"] == pytest.approx(2.0)
        assert r["duration"] == pytest.approx(0.8)

    def test_negated_compressed_time_markers_read_as_their_magnitude(self):
        # LTspice may store a compressed transient's time value negated;
        # spicelib reads a time axis through abs(). An array taken straight
        # from the stored data carries the signs and must read the same.
        t = np.linspace(0.0, 1.0, 101) ** 2
        y = np.sqrt(t)
        stored = t.copy()
        stored[[3, 17, 18, 60]] *= -1.0
        folded = time_weighted_quantiles(stored, y, [0.1, 0.5, 0.9])
        plain = time_weighted_quantiles(t, y, [0.1, 0.5, 0.9])
        assert folded["values"] == plain["values"]
        assert folded["t_start"] == 0.0

    def test_an_increasing_negative_axis_is_left_as_it_is(self):
        # Time shifted to put an edge at 0 is negative and in order: that is
        # not a stored marker, and folding it would scramble the signal.
        t = np.linspace(-1.0, 1.0, 201)
        r = time_weighted_quantiles(t, t, [0.25, 0.75])
        assert r["values"] == pytest.approx([-0.5, 0.5], abs=1e-12)
        assert r["t_start"] == pytest.approx(-1.0)

    def test_a_window_with_no_duration_is_refused(self):
        with pytest.raises(ValueError, match="no time"):
            time_weighted_quantiles(np.ones(4), np.arange(4.0), [0.5])

    @pytest.mark.parametrize("levels", [[], [-0.01], [1.5], [float("nan")]])
    def test_levels_outside_the_unit_interval_are_refused(self, levels):
        t = np.linspace(0.0, 1.0, 11)
        with pytest.raises(ValueError, match="level"):
            time_weighted_quantiles(t, t, levels)

    def test_complex_input_is_refused(self):
        t = np.linspace(0.0, 1.0, 11)
        with pytest.raises(ValueError, match="real"):
            time_weighted_quantiles(t, t + 1j, [0.5])


class TestPulseResponseDoubleTransition:
    """pulse_response surfaces (no longer refuses) windows with both rising AND
    falling edges — the overshoot baseline is tiny, so it warns and returns the
    number rather than hard-failing, letting the caller judge the absurd value."""

    def test_full_pulse_window_nulls_metrics_with_quality_flag(self):
        # Window contains a 0→1→0 pulse: peak-to-peak is 1, but start and
        # end levels are within rounding of each other. abs_delta is above
        # _LEVEL_EPSILON but tiny relative to the swing — so overshoot/
        # undershoot/settling divide by a ~0 baseline and are undefined.
        t = np.linspace(0, 1, 200)
        # Start at exactly 0; pulse to 1.0 from t=0.2..0.6; return to 1e-3
        # so |final - initial| = 1e-3 (above EPSILON) but pk_pk = 1.0.
        y = np.where(t < 0.2, 0.0, np.where(t < 0.6, 1.0, 1e-3))
        result = analyze_pulse_response(t, y)
        # Machine-readable: undefined metrics are null, not a huge number.
        assert result["overshoot_pct"] is None
        assert result["undershoot_pct"] is None
        assert result["settling_time"] is None
        assert "net_step_small_vs_swing" in result["quality"]
        assert any("full pulse" in w for w in result["warnings"])
        # Real samples stay valid.
        assert result["peak_value"] == pytest.approx(1.0)

    def test_accepts_clean_step(self):
        # Single rising edge with stable start AND stable end — no double-
        # transition, no full-pulse flag, real metrics.
        t = np.linspace(0, 1, 200)
        y = np.where(t < 0.3, 0.0, 1.0)
        out = analyze_pulse_response(t, y)
        assert out["direction"] == "rising"
        assert out["overshoot_pct"] == 0
        assert out["quality"] == []
        assert not any("full pulse" in w for w in out["warnings"])


# ---------------------------------------------------------------------------
# stat_envelope
# ---------------------------------------------------------------------------


class TestStatEnvelope:
    def test_spike_survives_bucketing(self):
        # A single tall sample must show up as the max of exactly one bucket —
        # an envelope keeps raw extrema, it never averages a narrow spike away.
        t = np.linspace(0, 1, 1000)
        y = np.zeros_like(t)
        spike_idx = 437
        y[spike_idx] = 5.0
        env = stat_envelope(t, y, 10)
        maxes = [b["max"] for b in env["buckets"]]
        spike_buckets = [m for m in maxes if m == pytest.approx(5.0)]
        assert len(spike_buckets) == 1
        # Every other bucket's max stays at the baseline.
        others = [m for m in maxes if m != pytest.approx(5.0)]
        assert all(m == pytest.approx(0.0, abs=1e-12) for m in others)

    def test_single_bucket_matches_compute_signal_stats(self):
        t = np.linspace(0, 1, 1000)
        y = np.sin(2 * np.pi * 3 * t)
        env = stat_envelope(t, y, 1)
        assert len(env["buckets"]) == 1
        bucket = env["buckets"][0]
        stats = compute_signal_stats(t, y)
        assert bucket["min"] == pytest.approx(stats["min"])
        assert bucket["max"] == pytest.approx(stats["max"])
        assert bucket["mean"] == pytest.approx(stats["mean"])
        assert bucket["rms"] == pytest.approx(stats["rms"])

    def test_crest_factor_none_on_zero_rms(self):
        t = np.linspace(0, 1, 1000)
        y = np.zeros_like(t)
        env = stat_envelope(t, y, 1)
        assert env["buckets"][0]["crest_factor"] is None

    def test_crest_factor_on_nonzero_signal(self):
        t = np.linspace(0, 1, 1000)
        y = 2.0 + np.sin(2 * np.pi * 5 * t)
        env = stat_envelope(t, y, 1)
        bucket = env["buckets"][0]
        peak = max(abs(bucket["min"]), abs(bucket["max"]))
        assert bucket["crest_factor"] == pytest.approx(peak / bucket["rms"])

    def test_bucket_cap_not_decimated_when_buckets_exceed_points(self):
        t = np.linspace(0, 1, 1000)
        y = np.sin(2 * np.pi * 3 * t)
        env = stat_envelope(t[:50], y[:50], 1000)
        assert env["bucket_count"] <= 50
        assert env["decimated"] is False

    def test_coarse_request_is_decimated(self):
        t = np.linspace(0, 1, 1000)
        y = np.sin(2 * np.pi * 3 * t)
        env = stat_envelope(t, y, 10)
        assert env["decimated"] is True

    def test_equal_time_tiling(self):
        t = np.linspace(0, 1, 1000)
        y = np.sin(2 * np.pi * 3 * t)
        env = stat_envelope(t, y, 10)
        buckets = env["buckets"]
        starts = [b["x_start"] for b in buckets]
        ends = [b["x_end"] for b in buckets]
        # Strictly ascending bucket boundaries.
        assert all(b > a for a, b in itertools.pairwise(starts))
        assert all(b > a for a, b in itertools.pairwise(ends))
        assert buckets[0]["x_start"] == pytest.approx(float(t[0]))
        assert buckets[-1]["x_end"] == pytest.approx(float(t[-1]))

    def test_invalid_n_buckets(self):
        t = np.linspace(0, 1, 1000)
        y = np.zeros_like(t)
        with pytest.raises(ValueError, match="n_buckets must be >= 1"):
            stat_envelope(t, y, 0)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="different lengths"):
            stat_envelope(np.zeros(10), np.zeros(11), 5)

    def test_large_input_is_linear_not_quadratic(self):
        # Complexity regression: stat_envelope is O(samples + buckets) (np.bincount
        # + contiguous slices). Under the old O(samples * buckets) implementation —
        # an ``idx == b`` full-length mask rebuilt per bucket — this 1e6-sample /
        # 1e4-bucket call would do ~1e10 operations and effectively hang. Completing
        # quickly AND correctly is the guard; no brittle wall-clock assertion.
        n_samples = 1_000_000
        t = np.linspace(0, 1, n_samples)
        y = np.zeros(n_samples)
        y[500_000] = 7.0  # single narrow spike
        env = stat_envelope(t, y, 10_000)
        assert env["point_count"] == n_samples
        assert 1 <= env["bucket_count"] <= 10_000
        assert env["decimated"] is True
        # The spike survives decimation — envelope keeps raw extrema, never averages
        # a narrow spike away.
        assert max(b["max"] for b in env["buckets"]) == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# analyze_thd
# ---------------------------------------------------------------------------


class TestAnalyzeThd:
    """THD/THD+N from a windowed FFT. Coherent sampling makes the synthetic
    cases exact, so the assertions can be tight."""

    def test_coherent_sampling_is_exact(self):
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.02, 1.0 / fs)  # 20 full cycles
        y = (
            np.sin(2 * np.pi * f0 * t)
            + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.05 * np.sin(2 * np.pi * 3 * f0 * t)
        )
        r = analyze_thd(t, y, fundamental=f0, n_harmonics=5)
        assert r["coherent"] is True
        assert r["fundamental_source"] == "given"
        assert r["fundamental_hz"] == pytest.approx(f0, rel=1e-6)
        assert r["thd_ratio"] == pytest.approx(math.sqrt(0.1**2 + 0.05**2), rel=1e-3)
        by_n = {h["n"]: h for h in r["harmonics"]}
        assert by_n[2]["db_rel"] == pytest.approx(20 * math.log10(0.1), abs=0.05)
        assert by_n[3]["db_rel"] == pytest.approx(20 * math.log10(0.05), abs=0.05)
        # No higher harmonics present -> they read as ~ -inf / negligible.
        assert by_n[4]["magnitude"] < 1e-6

    def test_harmonic_magnitude_is_amplitude_not_raw_bin(self):
        """`magnitude` must be the sinusoid amplitude in signal units — a raw
        rfft bin is N/2 times larger (0.1 V read as ~819 at n_fft=16384)."""
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.02, 1.0 / fs)
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, fundamental=f0, n_harmonics=3)
        by_n = {h["n"]: h for h in r["harmonics"]}
        assert by_n[2]["magnitude"] == pytest.approx(0.1, rel=1e-3)

    def test_hann_magnitude_is_amplitude_too(self):
        """The Hann path root-sum-squares the ±2-bin lobe, whose RSS is
        sqrt(1.5)x the amplitude for a bin-centered tone — the calibration
        must divide that back out so `magnitude` stays a sinusoid amplitude."""
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.02, 1.0 / fs)
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, fundamental=f0, window="hann", n_harmonics=3)
        by_n = {h["n"]: h for h in r["harmonics"]}
        assert by_n[2]["magnitude"] == pytest.approx(0.1, rel=0.02)

    def test_autodetect_fundamental_and_few_cycle_warning(self):
        f0, fs = 500.0, 100_000.0
        t = np.arange(0.0, 0.004, 1.0 / fs)  # 2 cycles -> few-cycle warning
        y = np.sin(2 * np.pi * f0 * t) + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, n_harmonics=3)
        assert r["fundamental_source"] == "detected"
        assert r["fundamental_hz"] == pytest.approx(f0, rel=0.05)
        assert any("auto-detected" in w for w in r["warnings"])
        assert any("cycle" in w for w in r["warnings"])

    def test_hann_window_flags_leakage_and_stays_close(self):
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.0205, 1.0 / fs)  # non-integer cycles
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, fundamental=f0, window="hann", n_harmonics=3)
        assert r["coherent"] is False
        assert any("leakage" in w.lower() for w in r["warnings"])
        # Hann + peak-search still recovers THD within a few percent.
        assert r["thd_ratio"] == pytest.approx(0.1, rel=0.05)

    def test_sub_one_cycle_window_refused(self):
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.0005, 1.0 / fs)  # half a cycle
        y = np.sin(2 * np.pi * f0 * t)
        with pytest.raises(ValueError, match="cycles"):
            analyze_thd(t, y, fundamental=f0)

    def test_autodetect_many_cycles_stays_accurate(self):
        # Regression: a coarse argmax fundamental (resolution ~1/span) made the
        # coherent window a non-integer number of cycles and THD wrong by ~2x.
        # Sub-bin (parabolic) refinement keeps auto-detect accurate.
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.0173, 1.0 / fs)  # 17.3 cycles — non-integer span
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, n_harmonics=3)  # auto-detect
        assert r["fundamental_source"] == "detected"
        assert r["fundamental_hz"] == pytest.approx(1000.0, rel=0.01)
        assert r["thd_ratio"] == pytest.approx(0.1, rel=0.1)

    def test_imprecise_fundamental_downgrades_and_warns(self):
        # A given fundamental that doesn't divide the window into integer cycles
        # spreads the tone across bins; the coherent/exact claim must drop and a
        # leakage warning must fire rather than report a wrong THD as exact.
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.02, 1.0 / fs)
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, fundamental=1037.0, n_harmonics=3)  # wrong fundamental
        assert r["coherent"] is False
        assert any("did not land" in w or "leakage" in w.lower() for w in r["warnings"])

    def test_downsample_resample_warns_aliasing(self):
        # When the FFT-length cap forces n_fft below the window's sample count we
        # down-sample, and content above the new Nyquist folds in. Surface it.
        f0, fs = 100.0, 100_000.0
        t = np.arange(0.0, 0.1, 1.0 / fs)  # 10000 samples, 10 cycles
        y = np.sin(2 * np.pi * f0 * t)
        r = analyze_thd(t, y, fundamental=f0, n_harmonics=3, max_fft=512)
        assert any("alias" in w.lower() for w in r["warnings"])

    def test_window_of_whole_cycles_uses_every_cycle(self):
        # Samples at both ends of exactly 20 periods: the span is 20/f0, so the
        # coherent record holds all 20 cycles.
        f0 = 1000.0
        t = np.linspace(0.0, 20 / f0, 4001)
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        r = analyze_thd(t, y, fundamental=f0, n_harmonics=3)
        assert r["n_cycles"] == 20.0
        assert r["coherent"] is True
        assert r["thd_ratio"] == pytest.approx(0.1, rel=1e-3)

    @pytest.mark.parametrize("offset", [0.0, 2.5])
    def test_hann_thd_n_equals_thd_without_noise(self, offset: float):
        # Only harmonic distortion, no noise: THD+N must equal THD. The guard
        # bins around the fundamental keep its own Hann lobe out of the sum,
        # and a DC offset is neither: unremoved, it would leak into bin 1 and
        # count as noise.
        f0, fs = 1000.0, 200_000.0
        t = np.arange(0.0, 0.02, 1.0 / fs)
        y = np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t) + offset
        r = analyze_thd(t, y, fundamental=f0, window="hann", n_harmonics=3)
        # The residual is the linear-interpolation resample (~3e-4 relative).
        assert r["thd_ratio"] == pytest.approx(0.1, rel=1e-3)
        assert r["thd_n_ratio"] == pytest.approx(0.1, rel=1e-3)

    def test_fundamental_past_the_end_of_the_spectrum_is_refused(self):
        # 16 samples over 15/16 s: the Hann spectrum's last bin is 8 cycles per
        # window. 9.6 Hz is 9 cycles, one bin past the end, so there is no bin
        # to read it from and it must be refused rather than read off an
        # aliased neighbour.
        t = np.arange(16) / 16.0
        y = np.sin(2 * np.pi * 9.6 * t)
        with pytest.raises(ValueError, match="zero magnitude"):
            analyze_thd(t, y, fundamental=9.6, window="hann")


# ---------------------------------------------------------------------------
# analyze_tone
# ---------------------------------------------------------------------------


def _clustered_grid(f: float, t0: float, n_periods: int) -> np.ndarray:
    """SPICE-shaped sampling: every period packs 1000 samples into its first
    eighth, as a simulator does around an edge, and spreads 100 over the rest,
    so a sample stands for 70 times less time in the cluster than outside it."""
    period = 1.0 / f
    pieces = []
    for k in range(n_periods):
        start = t0 + k * period
        pieces.append(start + np.linspace(0.0, period / 8, 1000, endpoint=False))
        pieces.append(start + np.linspace(period / 8, period, 100, endpoint=False))
    return np.concatenate([*pieces, [t0 + n_periods * period]])


def _sine(t: np.ndarray, f: float, amplitude: float, phase_deg: float) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * f * t + np.radians(phase_deg))


class TestAnalyzeTone:
    """One frequency's amplitude and phase over whole periods, weighted by time."""

    F = 1000.0

    def test_a_clustered_grid_is_weighted_by_time(self):
        t = _clustered_grid(self.F, 0.37e-3, 12)
        y = 0.5 + _sine(t, self.F, 0.37, 33.0) + _sine(t, 3 * self.F, 0.08, -57.3)
        r = analyze_tone(t, y, self.F)
        assert r["amplitude"] == pytest.approx(0.37, rel=1e-3)
        assert r["phase_deg"] == pytest.approx(33.0, abs=0.02)
        assert r["dc"] == pytest.approx(0.5, abs=1e-4)
        assert r["warnings"] == []
        # The grid is one that tells weighting apart: the same whole periods
        # projected sample by sample, as np.mean over the samples does, read
        # an amplitude more than twice too large and a phase 90 degrees off.
        inside = t < r["t_end"]
        w = 2 * np.pi * self.F
        s = 2 * np.mean(y[inside] * np.sin(w * t[inside]))
        c = 2 * np.mean(y[inside] * np.cos(w * t[inside]))
        assert abs(math.hypot(s, c) / 0.37 - 1) > 1.0
        assert abs(math.degrees(math.atan2(c, s)) - 33.0) > 60.0

    def test_the_window_is_the_whole_periods_from_its_first_sample(self):
        t = np.linspace(0.25e-3, 10.85e-3, 20001)  # 10.6 periods
        y = 2.0 + _sine(t, self.F, 1.0, 10.0) + _sine(t, 2 * self.F, 0.5, 0.0)
        r = analyze_tone(t, y, self.F)
        assert r["n_cycles"] == 10
        assert r["t_start"] == pytest.approx(0.25e-3)
        assert r["t_end"] == pytest.approx(10.25e-3)
        # Whole periods make the projection blind to the DC and the harmonic.
        assert r["amplitude"] == pytest.approx(1.0, rel=1e-5)
        assert r["dc"] == pytest.approx(2.0, abs=1e-5)

    @pytest.mark.parametrize(
        ("signal", "phase"),
        [
            (lambda w, t: np.sin(w * t), 0.0),
            (lambda w, t: np.cos(w * t), 90.0),
            (lambda w, t: -np.cos(w * t), -90.0),
            (lambda w, t: -np.sin(w * t), 180.0),
        ],
    )
    def test_phase_is_that_of_a_sine_in_degrees(self, signal, phase: float):
        t = np.linspace(0.0, 5e-3, 5001)
        r = analyze_tone(t, signal(2 * np.pi * self.F, t), self.F)
        assert r["phase_deg"] == pytest.approx(phase, abs=1e-6)

    @pytest.mark.parametrize("t0", [0.0, 0.123e-3, 0.5e-3, 731.4e-3])
    def test_phase_is_referred_to_time_zero_not_to_the_window(self, t0: float):
        t = _clustered_grid(self.F, t0, 4)
        r = analyze_tone(t, _sine(t, self.F, 1.0, -48.0), self.F)
        assert r["phase_deg"] == pytest.approx(-48.0, abs=0.02)

    def test_components_are_the_sine_and_cosine_coefficients(self):
        t = _clustered_grid(self.F, 0.2e-3, 6)
        w = 2 * np.pi * self.F
        r = analyze_tone(t, 0.3 * np.sin(w * t) - 0.4 * np.cos(w * t), self.F)
        assert r["sin_component"] == pytest.approx(0.3, abs=1e-3)
        assert r["cos_component"] == pytest.approx(-0.4, abs=1e-3)
        assert r["amplitude"] == pytest.approx(0.5, rel=1e-3)
        assert r["phase_deg"] == pytest.approx(math.degrees(math.atan2(-0.4, 0.3)), abs=0.02)

    def test_agrees_with_thd_on_the_same_window(self):
        # One resample and one window serve both, so a harmonic's amplitude
        # reads the same through either.
        t = _clustered_grid(self.F, 0.1e-3, 8)
        y = _sine(t, self.F, 1.0, 0.0) + _sine(t, 2 * self.F, 0.1, 25.0)
        thd = analyze_thd(t, y, fundamental=self.F, n_harmonics=2)
        (second,) = thd["harmonics"]
        tone = analyze_tone(t, y, 2 * self.F)
        assert tone["amplitude"] == pytest.approx(second["magnitude"], rel=1e-3)

    def test_a_step_too_wide_for_straight_lines_is_named(self):
        # Ten samples a period: straight lines between them keep sinc(0.1)**2
        # of the amplitude, the loss the warning states.
        t = np.linspace(0.0, 10e-3, 101)
        r = analyze_tone(t, np.sin(2 * np.pi * self.F * t), self.F)
        expected = float(np.sinc(0.1)) ** 2
        assert r["amplitude"] == pytest.approx(expected, rel=1e-4)
        (warning,) = r["warnings"]
        assert "0.1 of a period" in warning
        assert f"{(1 - expected) * 100:.2g}% low" in warning
        dense = np.linspace(0.0, 10e-3, 321)
        assert analyze_tone(dense, np.sin(2 * np.pi * self.F * dense), self.F)["warnings"] == []

    def test_less_than_one_period_is_refused(self):
        t = np.linspace(0.0, 0.9e-3, 900)
        with pytest.raises(ValueError, match="whole-period"):
            analyze_tone(t, np.sin(2 * np.pi * self.F * t), self.F)

    @pytest.mark.parametrize("frequency", [0.0, -1.0, math.inf, math.nan])
    def test_a_frequency_that_is_not_positive_and_finite_is_refused(self, frequency: float):
        t = np.linspace(0.0, 5e-3, 501)
        with pytest.raises(ValueError, match="frequency"):
            analyze_tone(t, np.sin(2 * np.pi * self.F * t), frequency)

    def test_a_capped_grid_warns_and_one_too_coarse_is_refused(self):
        t = np.linspace(0.0, 10e-3, 5001)
        y = np.sin(2 * np.pi * self.F * t)
        capped = analyze_tone(t, y, self.F, max_fft=1024)
        assert any("alias" in warning for warning in capped["warnings"])
        assert capped["amplitude"] == pytest.approx(1.0, rel=1e-3)
        with pytest.raises(ValueError, match="do not fit"):
            analyze_tone(t, y, self.F, max_fft=16)


class TestDisturbanceResponse:
    """A disturbance read from the level before its event: the deviation from
    that level, and the times, counted from the event, at which the signal
    last leaves a band around the final level and around the level before.
    Every expected value is worked out by hand from the record."""

    @staticmethod
    def _dip(center=1.5e-3, half=0.5e-3, depth=0.1, base=3.3):
        # Triangular dip from `base`, reaching base-depth at `center`,
        # fully recovered outside [center-half, center+half].
        t = np.linspace(0, 5e-3, 5001)
        tri = np.clip(1 - np.abs(t - center) / half, 0, 1)
        return t, base - depth * tri

    def test_a_disturbance_that_returns(self):
        t, y = self._dip()
        r = analyze_disturbance_response(t, y, event_time=1e-3, band=0.033)
        assert r["event_time"] == 1e-3
        assert r["level_before"] == pytest.approx(3.3, abs=1e-12)
        assert r["final_value"] == pytest.approx(3.3, abs=1e-12)
        assert r["deviation"] == pytest.approx(0.1, abs=1e-12)
        assert r["undershoot"] == pytest.approx(0.1, abs=1e-12)
        assert r["overshoot"] == pytest.approx(0.0, abs=1e-12)
        assert r["deviation_time"] == pytest.approx(1.5e-3, abs=1e-12)
        assert r["band"] == 0.033
        assert r["band_pct"] is None and r["band_of"] is None
        # The triangle is back within 0.033 of 3.3 at 0.33 of its depth,
        # 1.835 ms into the record: 0.835 ms after the event.
        assert r["recovery_time"] == pytest.approx(0.835e-3, rel=1e-9)
        assert r["settling_time"] == pytest.approx(0.835e-3, rel=1e-9)
        assert r["quality"] == []

    def test_the_default_band_is_two_percent_of_the_deviation(self):
        t, y = self._dip()
        r = analyze_disturbance_response(t, y, event_time=1e-3)
        assert r["band"] == pytest.approx(0.002, rel=1e-9)
        assert (r["band_pct"], r["band_of"]) == (2.0, "deviation")
        # Within 0.002 of 3.3 again at 0.02 of the depth: 1.99 ms.
        assert r["settling_time"] == pytest.approx(0.99e-3, rel=1e-9)

    def test_a_rise_is_a_deviation(self):
        t, y = self._dip(depth=-0.05)
        r = analyze_disturbance_response(t, y, event_time=1e-3, band=0.01)
        assert r["overshoot"] == pytest.approx(0.05, abs=1e-12)
        assert r["undershoot"] == 0.0
        assert r["deviation"] == pytest.approx(0.05, abs=1e-12)
        assert r["deviation_time"] == pytest.approx(1.5e-3, abs=1e-12)

    def test_levels_are_weighted_by_time(self):
        """Few samples before the event, a thousand in the 1 us edge, three
        after: the final level of [190 us, 200 us] is 0.9, where a mean of the
        last tenth of the samples is pulled up by the edge's."""
        t = np.concatenate(
            [[0, 50e-6, 100e-6], 100e-6 + np.arange(1, 1001) * 1e-9, [150e-6, 200e-6]]
        )
        y = np.interp(t, [0, 100e-6, 101e-6], [1.0, 1.0, 0.9])
        r = analyze_disturbance_response(t, y, event_time=100e-6)
        assert r["level_before"] == pytest.approx(1.0, abs=1e-12)
        assert r["final_value"] == pytest.approx(0.9, abs=1e-12)
        assert r["deviation"] == pytest.approx(0.1, abs=1e-12)
        # Inside 0.9 + 0.002 from 0.02 us before the edge ends.
        assert r["settling_time"] == pytest.approx(0.98e-6, rel=1e-6)
        assert r["recovery_time"] is None
        assert "not_in_band_at_end" in r["quality"]

    def test_no_deviation(self):
        t = np.linspace(0, 1e-3, 1001)
        r = analyze_disturbance_response(t, np.full_like(t, 1.8), event_time=0.5e-3)
        assert r["deviation"] == 0.0
        assert r["settling_time"] is None and r["recovery_time"] is None
        assert r["quality"] == ["no_deviation"]

    def test_a_band_of_the_final_level(self):
        t, y = self._dip()
        r = analyze_disturbance_response(t, y, event_time=1e-3, band_pct=1, band_of="final_value")
        assert r["band"] == pytest.approx(0.033, rel=1e-9)
        assert r["recovery_time"] == pytest.approx(0.835e-3, rel=1e-9)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"band": 0.01, "band_pct": 1}, "give `band` or `band_pct`, not both"),
            ({"band": 0.01, "band_of": "final_value"}, "`band_of` applies to `band_pct` only"),
            ({"band_of": "step"}, "band_of 'step' applies to mode 'step'"),
            ({"band": -1}, "band must be positive"),
        ],
    )
    def test_a_band_that_cannot_be_read_is_refused(self, kwargs, message):
        t, y = self._dip()
        with pytest.raises(ValueError, match=re.escape(message)):
            analyze_disturbance_response(t, y, event_time=1e-3, **kwargs)

    def test_a_percent_of_a_final_level_of_zero_is_refused(self):
        t = np.linspace(0, 1e-3, 1001)
        y = np.interp(t, [0, 0.5e-3, 0.6e-3], [1.0, 1.0, 0.0])
        with pytest.raises(
            ValueError, match="the final value is 0, so a percent of it is no band"
        ):
            analyze_disturbance_response(
                t, y, event_time=0.5e-3, band_pct=1, band_of="final_value"
            )

    def test_an_event_at_the_window_start_is_refused(self):
        t, y = self._dip()
        with pytest.raises(ValueError, match=r"at or after the event at 0 s; start the window"):
            analyze_disturbance_response(t, y, event_time=0.0)

    def test_an_event_before_the_window_is_refused(self):
        t, y = self._dip()
        with pytest.raises(ValueError, match=r"event_time -0.001 s is outside the window"):
            analyze_disturbance_response(t, y, event_time=-1e-3)

    def test_a_tail_that_still_rings_gives_no_settling_time(self):
        """A 100 kHz ring decaying with a 109 us time constant: inside the
        0.05 band from about 75 us after the event, but still about 0.04 in
        amplitude over the last 10 us, a spread near 0.03, above a tenth of the
        0.2 deviation."""
        t = np.linspace(0, 200e-6, 20001)
        after = np.clip(t - 100e-6, 0, None)
        y = np.where(
            t < 100e-6,
            1.0,
            0.9 + 0.1 * np.exp(-after / 109e-6) * np.cos(2 * np.pi * 100e3 * after),
        )
        r = analyze_disturbance_response(t, y, event_time=100e-6, band=0.05)
        assert r["settling_time"] is None
        assert "settling_final_value_from_noisy_tail" in r["quality"]

    def test_a_window_that_ends_just_after_settling_gives_no_settling_time(self):
        """The record ends at 2.2 us; the recovery ramp reaches 0.948 at 1.96 us,
        0.24 us before the end: under 1.5 trailing tenths (0.315 us) of the span
        after the event."""
        t = np.arange(0, 22001) * 1e-10
        y = np.interp(t, [0, 0.1e-6, 1e-6, 2e-6], [1.0, 1.0, 0.9, 0.95])
        r = analyze_disturbance_response(t, y, event_time=0.1e-6)
        assert r["deviation"] == pytest.approx(0.1, abs=1e-12)
        assert r["settling_time"] is None
        assert "settling_dwell_near_window_end" in r["quality"]

    def test_a_level_before_that_still_ramps_is_flagged(self):
        t = np.linspace(0, 200e-6, 20001)
        ramping = np.interp(t, [0, 100e-6, 101e-6], [0.0, 1.0, 0.8])
        r = analyze_disturbance_response(t, ramping, event_time=100e-6)
        # The mean of the ramp over [90 us, 100 us]; its spread there, 0.1/sqrt(12),
        # is above a tenth of the 0.15 deviation.
        assert r["level_before"] == pytest.approx(0.95, abs=1e-9)
        assert r["deviation"] == pytest.approx(0.15, abs=1e-9)
        assert "level_before_not_settled" in r["quality"]
        assert any("9e-05 s to 0.0001 s" in w for w in r["warnings"])
        flat = np.interp(t, [0, 100e-6, 101e-6], [1.0, 1.0, 0.8])
        r = analyze_disturbance_response(t, flat, event_time=100e-6)
        assert "level_before_not_settled" not in r["quality"]


class TestPulseResponseFromAnEvent:
    """A step read from an event: the initial level is the level before it and
    the settling time counts from it."""

    def test_settling_counts_from_the_event(self):
        t = np.linspace(0, 10e-3, 10001)
        y = np.interp(t, [0, 2e-3, 3e-3], [0.0, 0.0, 1.0])
        r = analyze_pulse_response(t, y, event_time=2e-3)
        assert r["event_time"] == 2e-3
        assert r["initial_value"] == pytest.approx(0.0, abs=1e-12)
        assert r["final_value"] == pytest.approx(1.0, abs=1e-12)
        assert (r["band"], r["band_pct"], r["band_of"]) == (pytest.approx(0.02), 2.0, "step")
        # 0.98 of the way up the 1 ms ramp: 0.98 ms after the event.
        assert r["settling_time"] == pytest.approx(0.98e-3, rel=1e-9)

    def test_no_event_counts_from_the_first_sample(self):
        t = np.linspace(0, 10e-3, 10001)
        y = np.interp(t, [0, 2e-3, 3e-3], [0.0, 0.0, 1.0])
        r = analyze_pulse_response(t, y)
        assert r["event_time"] == 0.0
        assert r["settling_time"] == pytest.approx(2.98e-3, rel=1e-9)

    def test_an_absolute_band_and_a_band_of_the_final_level(self):
        t = np.linspace(0, 10e-3, 10001)
        y = np.interp(t, [0, 2e-3, 3e-3], [0.0, 0.0, 2.0])
        r = analyze_pulse_response(t, y, event_time=2e-3, band=0.1)
        assert (r["band"], r["band_pct"], r["band_of"]) == (0.1, None, None)
        assert r["settling_time"] == pytest.approx(0.95e-3, rel=1e-9)
        r = analyze_pulse_response(t, y, event_time=2e-3, band_pct=10, band_of="final_value")
        assert r["band"] == pytest.approx(0.2, rel=1e-12)
        assert r["settling_time"] == pytest.approx(0.9e-3, rel=1e-9)

    def test_a_percent_of_a_final_level_of_zero_is_refused(self):
        t = np.linspace(0, 10e-3, 10001)
        y = np.interp(t, [0, 2e-3, 3e-3], [1.0, 1.0, 0.0])
        with pytest.raises(
            ValueError, match="the final value is 0, so a percent of it is no band"
        ):
            analyze_pulse_response(t, y, event_time=2e-3, band_pct=1, band_of="final_value")
