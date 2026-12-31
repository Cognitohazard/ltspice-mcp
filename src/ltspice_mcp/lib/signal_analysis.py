"""Pure-function signal-analysis primitives for transient .raw data.

Takes numpy arrays in, returns dicts of Python floats / None. No I/O, no
spicelib dependencies. Raises ``ValueError`` with user-facing messages on
domain errors — the tool layer re-raises these as ``ResultError``.

Depends on numpy, plus scipy.signal.find_peaks imported at the call sites
(scipy costs ~0.5 s to import; a session that never detects peaks never pays).

These primitives operate on real-valued transient data only. The tool layer
rejects AC analysis before calling in.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NotRequired, TypedDict

import numpy as np

from ltspice_mcp.lib.format import held_to_cap
from ltspice_mcp.lib.log_types import FAILED, measurement_named
from ltspice_mcp.lib.result_kinds import AxisScale

_LEVEL_EPSILON = 1e-12

CrossingDirection = Literal["rising", "falling"]


class EdgeMetricsOutput(TypedDict):
    """Return shape of :func:`analyze_edge`."""

    transition_time: float
    slew_rate: float
    low_level: float
    high_level: float
    t_low_crossing: float
    t_high_crossing: float
    t_mid_crossing: float
    edge_direction: CrossingDirection
    is_rise_time: bool
    low_pct: float
    high_pct: float
    num_edges_in_window: int
    warnings: list[str]


BandOf = Literal["step", "deviation", "final_value"]


class PulseResponseOutput(TypedDict):
    """Return shape of :func:`analyze_pulse_response`.

    ``overshoot_pct``/``undershoot_pct``/``settling_time`` are ``None`` when the
    window is degenerate enough that they are *undefined* (when the net step is
    tiny next to the window's swing, they divide by a near-zero baseline) — a
    machine-readable "not available" rather than an authoritative-looking nonsense
    number.

    ``settling_time`` counts from ``event_time``: the event passed, or the first
    sample when none is. ``band`` is the half-width of the settling band in signal
    units; ``band_pct`` and ``band_of`` say what it is a percent of, and are
    ``None`` for a band given in signal units.

    ``quality`` carries machine-readable codes a consumer can gate on without
    parsing the free-text ``warnings`` (e.g. ``net_step_small_vs_swing``,
    ``levels_bootstrapped_from_boundary``). Each code names an *input condition or
    computation-provenance fact*, never a result verdict — see
    ``lib/result_observations.py``.
    """

    direction: CrossingDirection
    event_time: float
    initial_value: float
    final_value: float
    peak_value: float
    peak_time: float
    overshoot_pct: float | None
    undershoot_pct: float | None
    settling_time: float | None
    band: float
    band_pct: float | None
    band_of: BandOf | None
    quality: list[str]
    warnings: list[str]


class DisturbanceResponseOutput(TypedDict):
    """Return shape of :func:`analyze_disturbance_response`.

    How far a signal departs, after an event, from the level it held before the
    event, and when it comes to rest. ``level_before`` and ``final_value`` are
    means weighted by time over the last tenth of the span before the event and
    of the span after it. ``undershoot``/``overshoot`` are the departures below
    and above ``level_before`` from the event on, each ``>= 0``, and
    ``deviation`` the larger, at ``deviation_time``. ``min_value``/``max_value``
    are the raw extremes from the event on.

    ``settling_time`` counts from ``event_time`` to the last exit from
    ``final_value ± band``; ``recovery_time`` to the last exit from
    ``level_before ± band``. Each is ``None`` when the signal never leaves its
    band after the event (``deviation_inside_band``), is still outside it at the
    end (``not_in_band_at_end``), or a gate in ``quality`` left it out.
    """

    event_time: float
    level_before: float
    final_value: float
    deviation: float
    undershoot: float
    overshoot: float
    deviation_time: float
    min_value: float
    min_time: float
    max_value: float
    max_time: float
    recovery_time: float | None
    settling_time: float | None
    band: float
    band_pct: float | None
    band_of: BandOf | None
    quality: list[str]
    warnings: list[str]


class TimingBetweenOutput(TypedDict):
    """Return shape of :func:`analyze_timing_between`.

    ``t_a``/``t_b``/``delay`` describe the selected same-index crossing of
    each signal (the first by default, and the only pairing that can go
    negative when b leads a). The ``pair_*``/``delay_*`` fields aggregate
    over ALL sequential edge pairs — what dead-time / minimum off-time
    audits over a pulse train need.
    """

    t_a: float
    t_b: float
    delay: float
    threshold_a_used: float
    threshold_b_used: float
    direction_a: CrossingDirection
    direction_b: CrossingDirection
    num_crossings_a: int
    num_crossings_b: int
    pair_count: int
    delay_min: float | None
    delay_max: float | None
    delay_mean: float | None
    delay_min_at: float | None
    delay_max_at: float | None
    warnings: list[str]


class PeriodicMetricsOutput(TypedDict):
    """Return shape of :func:`analyze_periodic`."""

    period: float
    frequency: float
    jitter_rms: float
    duty_cycle_pct: float | None
    pulse_width_high: float | None
    pulse_width_low: float | None
    num_rising_edges: int
    num_falling_edges: int
    num_periods_measured: int
    threshold_used: float
    warnings: list[str]


class SignalStatsOutput(TypedDict):
    """Return shape of :func:`compute_signal_stats`. Transient-only."""

    t_start: float
    t_end: float
    duration: float
    num_samples: int
    mean: float
    rms: float
    std: float
    abs_mean: float
    min: float
    max: float
    pk_pk: float
    t_at_min: float
    t_at_max: float


class TimeWeightedQuantilesOutput(TypedDict):
    """Return shape of :func:`time_weighted_quantiles`. Transient-only.

    ``values[i]`` is the quantile at ``levels[i]``, in the order the levels
    were given. ``dropped_nonfinite`` counts the NaN/inf samples removed before
    weighting; the signal is bridged linearly across each gap they leave.
    """

    levels: list[float]
    values: list[float]
    t_start: float
    t_end: float
    duration: float
    num_samples: int
    dropped_nonfinite: int


class WaveformBucket(TypedDict):
    """One equal-time bucket of a decimated waveform envelope."""

    x_start: float
    x_end: float
    min: float
    max: float
    mean: float
    rms: float
    pk_pk: float
    crest_factor: float | None
    num_samples: int


class StatEnvelopeOutput(TypedDict):
    """Return shape of :func:`stat_envelope`."""

    buckets: list[WaveformBucket]
    point_count: int
    bucket_count: int
    x_start: float
    x_end: float
    decimated: bool


class HistogramBin(TypedDict):
    """One bin in a ``.MEAS`` value histogram."""

    bin_start: float
    bin_end: float
    count: int


class MeasurementStatsEntry(TypedDict):
    """Per-measurement aggregate stats in :func:`compute_measurement_stats`.

    ``total_count`` is ``valid_count`` plus ``failure_count`` plus every count
    in ``no_number``."""

    total_count: int
    valid_count: int
    failure_count: int
    no_number: dict[str, int]
    min: float | None
    max: float | None
    mean: float | None
    median: float | None
    std: float | None
    p10: float | None
    p90: float | None
    min_step_index: int | None
    max_step_index: int | None
    histogram: list[HistogramBin]


#: Points of an axis :func:`window_span` reads at a time, so a window over a
#: long axis holds no copy of it.
_WINDOW_CHUNK = 1 << 20


class UnorderedAxisError(ValueError):
    """An axis whose values decrease somewhere, which no window can be read from."""


def window_span(
    axis: np.ndarray,
    start: float | None,
    end: float | None,
    *,
    coordinate: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[int, int]:
    """``[lo, hi)``, the points of ``axis`` whose value lies in ``[start, end]``.

    The one rule for which points a window of an axis keeps: every point at or
    after ``start`` and at or before ``end``, an open end keeping all on its
    side, and nothing interpolated at a bound. The values must not decrease
    (``searchsorted`` reads a decreasing axis wrongly), and ``start`` must be
    less than ``end``: a decrease raises :class:`UnorderedAxisError`, the
    bounds ``ValueError``. An empty span is returned, not raised.
    ``coordinate`` maps stored values to the ones the window is in (a
    transient's deck time), a block at a time.

    A read's or an export's window keeps the stored points, in their order,
    and only selects them. A measurement's window is :func:`window_and_clean`,
    which differs on purpose: it reads a downward sweep reversed, moves a
    bound a few ulps past an axis end onto it, refuses one beyond the axis,
    and needs three points to measure (``tests/test_axis_window.py`` pins the
    difference).
    """
    if start is None and end is None:
        return 0, int(axis.size)
    if start is not None and end is not None and start >= end:
        raise ValueError(f"t_start ({start:g}) must be < t_end ({end:g}).")
    lo = hi = 0
    previous: float | None = None
    for offset in range(0, int(axis.size), _WINDOW_CHUNK):
        block = axis[offset : offset + _WINDOW_CHUNK]
        values = np.real(block) if coordinate is None else coordinate(block)
        # Across blocks as within one: a difference, so two infinities do not
        # pass; their difference is not a number, which is the refusal.
        with np.errstate(invalid="ignore"):
            unordered = not bool(np.all(np.diff(values) >= 0)) or (
                previous is not None and not values[0] - previous >= 0
            )
        if unordered:
            raise UnorderedAxisError(
                "Cannot apply a [t_start, t_end] window to a non-monotonic axis "
                "(e.g. a descending sweep)"
            )
        previous = float(values[-1])
        # The axis does not decrease, so each block's count below a bound adds up.
        if start is not None:
            lo += int(np.searchsorted(values, start, "left"))
        hi += values.size if end is None else int(np.searchsorted(values, end, "right"))
    return lo, hi


def widened(samples: np.ndarray) -> np.ndarray:
    """``samples`` in the precision an analysis computes in: 64 bits.

    LTspice stores a transient trace in 32 bits. numpy computes on such an
    array in 32 bits, and rounds a Python number it is combined with (a mean, a
    threshold) to 32 bits too, so a small ripple on a large level loses its
    digits. A trace is therefore widened where it enters an analysis: by
    :func:`window_and_clean`, which every windowed recipe reads through, by
    ``services.Signal`` before it subtracts a pair, and by each function a
    script may hand stored samples to directly, here or, where only a real
    signal has a meaning, with ``np.asarray(y, dtype=float)``. Samples already
    in 64 bits are returned as they are, not copied; complex samples stay
    complex.
    """
    values = np.asarray(samples)
    return values.astype(np.result_type(values, np.float64), copy=False)


def window_and_clean(
    t: np.ndarray,
    y: np.ndarray,
    t_start: float | None,
    t_end: float | None,
    *,
    allow_descending: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Slice to ``[t_start, t_end]`` and strip non-finite samples.

    Returns ``(t_clean, y_clean, dropped_nonfinite)``, the samples in 64 bits
    (:func:`widened`; only the window's, so a stored result is never widened
    whole). Requires at least 3 samples after cleaning.

    ``allow_descending`` is for sweep axes (DC/noise) where a strictly
    decreasing axis is a legitimate ordering (e.g. ``.dc V1 5 0 -0.1``), not
    corruption: the axis and wave are flipped to ascending together so the
    windowing below stays correct. It stays off for time/frequency axes, where
    a non-monotonic axis means a corrupt result and must be refused.

    A measurement's window, not :func:`window_span`, the window a read or an
    export keeps stored points by, in their order: a measurement reads a
    downward sweep reversed, needs three points, and takes a bound a few ulps
    past an axis end as the end, where a read only selects
    (``tests/test_axis_window.py`` pins the difference).
    """
    if len(t) != len(y):
        raise ValueError(f"Axis and wave have different lengths: {len(t)} vs {len(y)}")
    if len(t) < 3:
        raise ValueError(f"Signal has only {len(t)} samples; need at least 3")
    dt = np.diff(t)
    if not np.all(dt >= 0):
        if allow_descending and np.all(dt <= 0):
            t = t[::-1]
            y = y[::-1]
        else:
            raise ValueError("Time axis is not monotonically non-decreasing; cannot analyze")

    axis_min = float(t[0])
    axis_max = float(t[-1])

    if t_start is not None and t_end is not None and t_start >= t_end:
        raise ValueError(f"t_start ({t_start:.6g}) must be less than t_end ({t_end:.6g})")

    # SI-suffix parsing can land a bound a few ulps past the axis end ('1500u'
    # parses to 1.5000000000000002e-3 against an axis ending at 1.5e-3); a
    # strict check then rejects it with a self-contradicting "t_end=0.0015 is
    # outside axis range [0, 0.0015]". Clamp near-miss bounds instead.
    tol = 1e-9 * max(abs(axis_min), abs(axis_max), axis_max - axis_min)

    def _clamp_bound(value: float | None, name: str) -> float | None:
        if value is None:
            return None
        if axis_min - tol <= value <= axis_max + tol:
            return min(max(value, axis_min), axis_max)
        raise ValueError(
            f"{name}={value:.6g} is outside axis range [{axis_min:.6g}, {axis_max:.6g}]"
        )

    t_start = _clamp_bound(t_start, "t_start")
    t_end = _clamp_bound(t_end, "t_end")

    i0 = 0 if t_start is None else int(np.searchsorted(t, t_start, side="left"))
    i1 = len(t) if t_end is None else int(np.searchsorted(t, t_end, side="right"))

    t_win = t[i0:i1]
    y_win = y[i0:i1]

    mask = np.isfinite(t_win) & np.isfinite(y_win)
    dropped = int(len(y_win) - int(mask.sum()))
    t_clean = widened(t_win[mask])
    y_clean = widened(y_win[mask])

    if len(t_clean) < 3:
        raise ValueError(
            f"Window [{t_start}, {t_end}] has {len(t_clean)} valid samples "
            f"after cleaning; need at least 3. Axis range: "
            f"[{axis_min:.6g}, {axis_max:.6g}]"
        )

    return t_clean, y_clean, dropped


def level_crossings(
    x: np.ndarray, y: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where ``y`` crosses ``level`` between its samples, by linear
    interpolation along ``x`` (a time axis, or the logarithm of a frequency).

    Returns, crossing by crossing in sample order, the index of the sample
    each one follows, its interpolated ``x``, and whether ``y`` rises through
    it. A crossing is a strict change of sign of ``y - level`` between two
    samples, or a sample exactly on the level that the next sample leaves, so
    a sample on the level is one crossing, never two. The one rule for every
    crossing a recipe reports.
    """
    d = y - level
    # Strict sign change between consecutive samples
    sign_change = (d[:-1] * d[1:]) < 0
    # A sample sitting exactly on the level "exits" on the next sample
    touch_exit = (d[:-1] == 0) & (d[1:] != 0)
    idx = np.flatnonzero(sign_change | touch_exit)
    y0 = y[idx]
    y1 = y[idx + 1]
    denom = y1 - y0
    # frac = 0 where denom == 0 (can only happen for touch_exit with y0==y1==level,
    # which is filtered above; guard anyway)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(denom != 0, (level - y0) / denom, 0.0)
    return idx, x[idx] + frac * (x[idx + 1] - x[idx]), y1 > y0


def _interp_crossings(
    t: np.ndarray, y: np.ndarray, threshold: float, direction: str
) -> list[float]:
    """Sub-sample-accurate threshold crossings via linear interpolation
    (:func:`level_crossings`).

    ``direction`` is ``"rising"``, ``"falling"``, or ``"any"``. Returns crossing
    times in increasing order. Handles sample values that exactly equal the
    threshold by treating them as crossings only if the next sample is on the
    opposite side.
    """
    if direction not in ("rising", "falling", "any"):
        raise ValueError(f"direction must be 'rising', 'falling', or 'any', got {direction!r}")
    _idx, tc, rising_mask = level_crossings(t, y, threshold)
    if direction == "rising":
        tc = tc[rising_mask]
    elif direction == "falling":
        tc = tc[~rising_mask]

    return [float(x) for x in tc]


def _tail_windows(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (first 10% slice, last 10% slice) of a 1-D signal."""
    tail_n = max(1, len(y) // 10)
    return y[:tail_n], y[-tail_n:]


def _estimate_levels(y: np.ndarray) -> tuple[float, float]:
    """Return (start_level, end_level) averaged over first/last 10% of samples.

    Using the ends rather than global min/max makes the estimate resistant to
    overshoot/undershoot ringing in the transition region.
    """
    head, tail = _tail_windows(y)
    return float(np.mean(head)), float(np.mean(tail))


def _level_stability(y: np.ndarray) -> tuple[float, float]:
    """Stddev of the first/last 10% of samples. High stddev signals that
    the auto-level estimate is unreliable (window straddles an edge, or
    response hasn't settled).
    """
    head, tail = _tail_windows(y)
    return float(np.std(head)), float(np.std(tail))


# Level-stability gate: a leading/trailing-window stddev above this fraction
# of |final - initial| means the window straddles the transition, so the auto
# rail it bootstraps is unreliable. 0.10 = 10% — generous enough to allow small
# ripple, tight enough to catch a window straddling the edge. Shared by the edge
# bias advisory (analyze_edge) and the pulse-response bootstrap gate
# (analyze_pulse_response); both feed it the same _level_stability() stddev.
# This is the STDDEV-vs-step gate — kept distinct from _FULL_PULSE_DELTA_FRACTION
# below (step-vs-swing), so tuning one can't silently move the other even though
# they currently share the 10% value.
_AUTO_LEVEL_VARIANCE_THRESHOLD = 0.10

# Full-pulse reject: on the auto-level path, if the net |final - initial| step
# is smaller than this fraction of the window's peak-to-peak swing, the window
# almost certainly captured a full pulse (rise AND fall) rather than one
# monotonic edge — overshoot_pct would explode against the tiny net delta.
# Same 10% magnitude as the stddev gate above but a SEPARATE meaning; named
# separately so the two gates stay independently tunable.
_FULL_PULSE_DELTA_FRACTION = 0.10

# Minimum in-band dwell before the window end, in units of the NOMINAL
# trailing-window length (10% of the analyzed time span), for an auto-derived
# final value to support a settling_time. A tail can be perfectly flat (passing
# the noise gate) yet be nothing more than the last plateau of a still-ringing
# waveform; when the settle-band entry sits that close to the window end, the
# number is unsupported. The yardstick is a time fraction, NOT the
# last-10%-of-samples slice `_tail_windows` uses for level statistics: adaptive
# .tran stepping makes settled flat tails sparse, so the sample slice's time
# span can swell toward the whole window (which would suppress every genuine
# settle) or collapse to zero on short runs (which would never suppress). A
# time fraction is invariant to sample density. Measured bounds on uniform
# fixtures (where the two yardsticks coincide): a ringing staircase paused on
# its final plateau reaches ~1.25 trailing windows of dwell, while a genuine
# auto-settle sits at ~1.8; 1.5 splits them.
_SETTLE_MIN_DWELL_TAILS = 1.5

# The nominal trailing-window fraction of the analyzed time span — the
# time-domain twin of `_tail_windows`' last-10%-of-samples slice.
_SETTLE_DWELL_TAIL_FRACTION = 0.10


def _is_full_pulse(pk_pk: float, abs_delta: float) -> bool:
    """True if the net step is tiny vs the window's peak-to-peak swing — i.e. the
    window captured a full pulse (rise AND fall), not one monotonic edge, so its
    endpoint-derived direction/levels are meaningless."""
    return pk_pk > _LEVEL_EPSILON and abs_delta < _FULL_PULSE_DELTA_FRACTION * pk_pk


def analyze_edge(
    t: np.ndarray,
    y: np.ndarray,
    *,
    edge: str = "auto",
    edge_index: int = 0,
    low_pct: float = 10.0,
    high_pct: float = 90.0,
    low_level: float | None = None,
    high_level: float | None = None,
) -> EdgeMetricsOutput:
    """Compute transition time (rise or fall) and slew rate for one edge.

    Levels are estimated from the first/last 10% of the window (NOT global
    min/max — this keeps overshoot/undershoot out of the level estimate).
    Crossings are sub-sample-accurate via linear interpolation.

    ``low_level`` / ``high_level`` override the auto-detected rail levels with
    absolute values. Use them when the auto estimate is biased — e.g. a
    rise-from-rail where samples cluster in the fast early ramp pull the
    first-10% mean off zero. Direction is still inferred from the
    signal, not the overrides.
    """
    if len(t) < 3:
        raise ValueError("Need at least 3 samples to analyze an edge")
    if not (0 <= low_pct < high_pct <= 100):
        raise ValueError(
            f"Thresholds must satisfy 0 <= low_pct < high_pct <= 100, "
            f"got low_pct={low_pct}, high_pct={high_pct}"
        )
    if edge not in ("auto", "rising", "falling"):
        raise ValueError(f"edge must be 'auto', 'rising', or 'falling', got {edge!r}")

    t, y = widened(t), widened(y)
    warnings: list[str] = []
    start_level, end_level = _estimate_levels(y)

    if abs(end_level - start_level) < _LEVEL_EPSILON:
        raise ValueError(
            f"No edge detected — signal level is constant "
            f"(start={start_level:.6g}, end={end_level:.6g}). "
            "Widen the window or check the signal."
        )

    detected_direction = "rising" if end_level > start_level else "falling"
    resolved_low = min(start_level, end_level) if low_level is None else float(low_level)
    resolved_high = max(start_level, end_level) if high_level is None else float(high_level)
    if resolved_high <= resolved_low:
        raise ValueError(
            f"high_level ({resolved_high:.6g}) must exceed low_level ({resolved_low:.6g})"
        )

    # Auto-level bias advisory (mirrors analyze_pulse_response's per-rail
    # stability gate). A leading/trailing 10% window that straddles the
    # transition — e.g. an edge sitting at a window edge — biases the auto
    # rail estimate it feeds; that shifts low_thresh/high_thresh and so
    # propagates into transition_time/slew_rate, not just the reported levels.
    # Each rail is overridable independently, so the advisory is gated
    # per-rail: warn only when the rail a noisy window feeds is still
    # auto-detected. The window→rail mapping flips with direction — on a
    # rising edge the start window sets the low rail and the end window the
    # high rail; on a falling edge it's reversed. A combined "both auto" gate
    # would silently skip one-sided overrides.
    #
    # Severity is intentionally asymmetric vs analyze_pulse_response, which
    # hard-fails on the same gate: a biased rail only shifts transition_time/slew
    # slightly here (still a usable number), whereas a biased pulse baseline makes
    # overshoot_pct explode against a tiny net delta — garbage, not a caveat. So
    # the edge path warns-and-continues; the pulse path raises.
    abs_delta = abs(end_level - start_level)
    start_std, end_std = _level_stability(y)
    threshold = _AUTO_LEVEL_VARIANCE_THRESHOLD * abs_delta
    start_rail_auto = (low_level if detected_direction == "rising" else high_level) is None
    end_rail_auto = (high_level if detected_direction == "rising" else low_level) is None
    if start_std > threshold and start_rail_auto:
        warnings.append(
            f"Leading-10% stddev ({start_std:.3g}) high vs |end-start| "
            f"({abs_delta:.3g}); the auto rail it sets may be biased (edge near "
            "window start?) — transition_time/slew inherit it. Pass an explicit "
            "level for that rail to suppress."
        )
    if end_std > threshold and end_rail_auto:
        warnings.append(
            f"Trailing-10% stddev ({end_std:.3g}) high vs |end-start| "
            f"({abs_delta:.3g}); the auto rail it sets may be biased (edge near "
            "window end?) — transition_time/slew inherit it. Pass an explicit "
            "level for that rail to suppress."
        )

    if edge == "auto":
        direction = detected_direction
    else:
        direction = edge
        # The endpoint-derived direction is only meaningful for a single
        # monotonic edge. When the window captures a full pulse (rise AND fall),
        # the net |end-start| is tiny vs the peak-to-peak swing, start/end land
        # on the same rail, and detected_direction is noise — don't contradict
        # an explicitly requested edge with it. The requested direction is
        # honored below; if that edge truly isn't present, the crossing search
        # raises a clear "No <dir> edge found" error.
        full_pulse = _is_full_pulse(float(np.ptp(y)), abs_delta)
        if direction != detected_direction and not full_pulse:
            warnings.append(
                f"Requested {edge} edge but window shows {detected_direction} "
                f"transition (start={start_level:.6g}, end={end_level:.6g})"
            )

    level_range = resolved_high - resolved_low
    mid_level = resolved_low + 0.5 * level_range
    low_thresh = resolved_low + (low_pct / 100.0) * level_range
    high_thresh = resolved_low + (high_pct / 100.0) * level_range

    mid_crossings = _interp_crossings(t, y, mid_level, direction=direction)
    if not mid_crossings:
        raise ValueError(f"No {direction} edge found in window at mid-level {mid_level:.6g}")
    if edge_index < 0 or edge_index >= len(mid_crossings):
        raise ValueError(
            f"edge_index={edge_index} out of range; found {len(mid_crossings)} {direction} edge(s)"
        )
    if len(mid_crossings) > 1:
        warnings.append(
            f"Found {len(mid_crossings)} {direction} edges in window; "
            f"using edge_index={edge_index} at t={mid_crossings[edge_index]:.6g}"
        )

    chosen_mid_t = mid_crossings[edge_index]

    low_crossings = _interp_crossings(t, y, low_thresh, direction=direction)
    high_crossings = _interp_crossings(t, y, high_thresh, direction=direction)
    if not low_crossings or not high_crossings:
        raise ValueError(
            f"Could not find {low_pct}% and {high_pct}% crossings near edge at "
            f"t={chosen_mid_t:.6g} (low_thresh={low_thresh:.6g}, "
            f"high_thresh={high_thresh:.6g})"
        )

    t_low = min(low_crossings, key=lambda x: abs(x - chosen_mid_t))
    t_high = min(high_crossings, key=lambda x: abs(x - chosen_mid_t))
    transition_time = abs(t_high - t_low)

    if transition_time < 1e-18:
        raise ValueError(
            f"Transition time effectively zero ({transition_time:.3e}); "
            "check sample density near edge"
        )

    # Slew rate uses the threshold-to-threshold voltage delta (not the full
    # level range) — standard 10-90 slew rate is ΔV_80% / Δt_10-90%.
    threshold_delta = high_thresh - low_thresh
    slew_rate = threshold_delta / transition_time

    return {
        "transition_time": float(transition_time),
        "slew_rate": float(slew_rate),
        "low_level": float(resolved_low),
        "high_level": float(resolved_high),
        "t_low_crossing": float(t_low),
        "t_high_crossing": float(t_high),
        "t_mid_crossing": float(chosen_mid_t),
        "edge_direction": direction,
        "is_rise_time": direction == "rising",
        "low_pct": float(low_pct),
        "high_pct": float(high_pct),
        "num_edges_in_window": len(mid_crossings),
        "warnings": warnings,
    }


def _largest_positive_peak(signal: np.ndarray) -> int | None:
    """Index of the largest positive local peak of ``signal``, or None.

    The LARGEST positive peak, not the first one find_peaks returns: with
    pre-edge ripple inside the window, the first local peak is the ripple
    (usually non-positive in over/undershoot coordinates), which silently
    reported 0% on a genuinely overshooting edge. find_peaks is still the
    gate — it excludes window endpoints, so a still-rising signal cut
    mid-transition doesn't count as overshoot.
    """
    from scipy.signal import find_peaks  # deferred: scipy costs ~0.5 s at import

    peaks, _ = find_peaks(signal)
    positive = [int(p) for p in peaks if signal[p] > 0]
    if not positive:
        return None
    return max(positive, key=lambda p: float(signal[p]))


def _level_over(t: np.ndarray, y: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """The mean and the spread (standard deviation) of ``y`` over ``[a, b]``,
    each weighted by time.

    The samples are joined by straight lines and integrated by the trapezoid
    rule, so a sample counts for the time it covers: a level read off an
    adaptive record is not pulled toward the dense samples of an edge. Needs
    ``t[0] <= a < b <= t[-1]``.
    """
    inside = (t > a) & (t < b)
    tt = np.concatenate(([a], t[inside], [b]))
    yy = np.interp(tt, t, y)
    return _mean_and_spread(tt, yy)


def _level_spans(t: np.ndarray, t_e: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """The spans the level before an event at ``t_e`` and the final level are
    read over: the last tenth by time of ``[t[0], t_e]`` and of ``[t_e, t[-1]]``."""
    first, last = float(t[0]), float(t[-1])
    before = (t_e - _SETTLE_DWELL_TAIL_FRACTION * (t_e - first), t_e)
    after = (last - _SETTLE_DWELL_TAIL_FRACTION * (last - t_e), last)
    return before, after


def event_at_window_start(window_start: float, event_time: float) -> ValueError:
    """The refusal for an event with no sample before it to read a level from."""
    return ValueError(
        f"the window starts at {window_start:g} s, at or after the event at {event_time:g} s; "
        f"start the window (or the saved record) before {event_time:g} s"
    )


def checked_event(t: np.ndarray, event_time: float) -> float:
    """``event_time`` as a float, refused unless samples lie on both sides of it."""
    t_e = float(event_time)
    first, last = float(t[0]), float(t[-1])
    if not first <= t_e < last:
        raise ValueError(
            f"event_time {t_e:g} s is outside the window, which runs from {first:g} s to "
            f"{last:g} s; pass a time after its start and before its end, or widen the window."
        )
    if t_e == first:
        raise event_at_window_start(first, t_e)
    return t_e


def _unsettled(spread: float, reference: float) -> bool:
    """The gate on a level: its spread over the span it is read from is high
    against the size of what it measures (a step, a deviation), so the span
    straddles an edge or is still ringing. Shared by the levels of both modes."""
    return spread > _AUTO_LEVEL_VARIANCE_THRESHOLD * reference


_BAND_OF_BY_MODE: dict[str, tuple[BandOf, BandOf]] = {
    "step": ("step", "final_value"),
    "disturbance": ("deviation", "final_value"),
}


def _band_spec(
    band: float | None, band_pct: float | None, band_of: str | None, mode: str
) -> tuple[float | None, float | None, BandOf | None]:
    """The band a caller asked for, as ``(band, band_pct, band_of)``: an
    absolute band with the other two ``None``, or a percent (2 by default) of
    what ``band_of`` names (the mode's first choice by default). A request
    that names no band, or two, is refused with the fix."""
    if band is not None and band_pct is not None:
        raise ValueError("give `band` or `band_pct`, not both")
    if band is not None:
        if band_of is not None:
            raise ValueError("`band_of` applies to `band_pct` only")
        if not band > 0:
            raise ValueError(f"band must be positive, got {band}")
        return float(band), None, None
    pct = 2.0 if band_pct is None else float(band_pct)
    if not pct > 0:
        raise ValueError(f"band_pct must be positive, got {band_pct}")
    choices = _BAND_OF_BY_MODE[mode]
    if band_of is None:
        return None, pct, choices[0]
    if band_of not in choices:
        other = next((m for m, names in _BAND_OF_BY_MODE.items() if band_of in names), None)
        where = f"band_of {band_of!r} applies to mode {other!r}; " if other else ""
        raise ValueError(f"{where}mode {mode!r} takes band_of {choices[0]!r} or {choices[1]!r}")
    return None, pct, band_of


def _band_width(
    spec: tuple[float | None, float | None, BandOf | None], reference: float, final_value: float
) -> float:
    """The half-width of the band ``spec`` names, in signal units. ``reference``
    is what a percent of the mode's own measure is taken of (the step, the
    deviation)."""
    band, pct, of = spec
    if band is not None:
        return band
    assert pct is not None
    if of == "final_value":
        if abs(final_value) <= _LEVEL_EPSILON:
            raise ValueError(
                "the final value is 0, so a percent of it is no band; give `band` in signal units"
            )
        return pct / 100.0 * abs(final_value)
    return pct / 100.0 * reference


def _band_text(tol: float, spec: tuple[float | None, float | None, BandOf | None]) -> str:
    _, pct, of = spec
    of_text = {"step": "the step", "deviation": "the deviation", "final_value": "the final value"}
    return f"±{tol:.3g}" + (f" ({pct:g}% of {of_text[of]})" if pct is not None and of else "")


def _settle_gates(
    settling_time: float | None,
    *,
    tail_noisy: bool,
    check_dwell: bool,
    span: float,
    band_text: str,
    remedy: str,
) -> tuple[float | None, list[str], list[str]]:
    """Leave out a settling time the final level cannot support, with the code
    of the gate that left it out. Shared by both modes.

    A trailing window too noisy to trust as the settled level (``tail_noisy``:
    still ringing, or the window ends mid-transition) gives a band anchored to an
    unknown asymptote, so a settling time against it is a false number.

    A quiet tail is not enough (``check_dwell``): a still-ringing waveform paused
    on its last plateau has a flat trailing window yet enters the band only
    moments before the window ends, and the final level comes from that same
    short tail. A minimum dwell in the band before the end is required.
    ``settling_time`` and ``span`` count from the event.
    """
    quality: list[str] = []
    warnings: list[str] = []
    if settling_time is None:
        return None, quality, warnings
    if tail_noisy:
        # Distinct flag so the renderer shows this null as UNKNOWN, not "never
        # settled" — names the condition (final value taken from a noisy tail),
        # not a verdict.
        quality.append("settling_final_value_from_noisy_tail")
        warnings.append(
            "settling_time suppressed: the trailing window is too noisy to establish "
            "the final value (still ringing, or the window ends mid-transition), so a "
            f"band anchored to it is unreliable. {remedy}"
        )
        return None, quality, warnings
    if check_dwell and span > 0:
        # Nominal trailing window as a time fraction — sampling-invariant where
        # the last-10%-of-samples slice is not (see _SETTLE_MIN_DWELL_TAILS).
        tail_len = _SETTLE_DWELL_TAIL_FRACTION * span
        dwell = span - settling_time
        if dwell < _SETTLE_MIN_DWELL_TAILS * tail_len:
            quality.append("settling_dwell_near_window_end")
            warnings.append(
                f"settling_time suppressed: the signal entered the {band_text} band "
                f"only ~{dwell / tail_len:.2g}x the trailing window before the end, and "
                "the final value comes from that same short tail — indistinguishable "
                f"from a still-ringing waveform paused on a plateau. {remedy}"
            )
            return None, quality, warnings
    return settling_time, quality, warnings


def _level_before_gate(
    spread: float, reference: float, span: tuple[float, float]
) -> tuple[list[str], list[str]]:
    """The settling gate applied to the level before the event: the values stand,
    and the reply says the level was read off a signal still moving."""
    if not _unsettled(spread, reference):
        return [], []
    return ["level_before_not_settled"], [
        f"The signal was not settled before the event: its spread over {span[0]:g} s to "
        f"{span[1]:g} s, where level_before is read, is {spread:.3g}, high against the "
        f"{reference:.3g} measured from it. Start the window where the signal is at rest, "
        "or let the record settle longer before the event."
    ]


def _coarse_interpolation_warning(name: str, time: float, bracket_dt: float) -> str | None:
    if time > 0 and bracket_dt > 0.1 * time:
        return (
            f"{name} interpolated across a coarse local timestep "
            f"(Δt≈{bracket_dt / time * 100:.0f}% of the {name}); "
            "accuracy is bounded by the run's resolution there"
        )
    return None


def analyze_pulse_response(
    t: np.ndarray,
    y: np.ndarray,
    *,
    initial_value: float | None = None,
    final_value: float | None = None,
    event_time: float | None = None,
    band: float | None = None,
    band_pct: float | None = None,
    band_of: BandOf | None = None,
) -> PulseResponseOutput:
    """Compute overshoot, undershoot, settling time for a step response.

    - With ``event_time``, ``initial_value`` defaults to the level before it and
      ``final_value`` to the final level (each a mean weighted by time over the
      last tenth of the span before and after the event), and only samples from
      the event on are measured. Without it the event is the first sample and
      the levels are the means of the first/last 10% of the window's samples.
    - Overshoot = max excursion beyond ``final_value`` in the step direction.
    - Undershoot = max excursion beyond ``initial_value`` opposite the step direction.
    - ``overshoot_pct = 0`` means overdamped (measured, not unknown).
    - The settling band is ``band`` in signal units, or ``band_pct`` (2 by
      default) percent of the step (``band_of="step"``) or of the final value
      (``band_of="final_value"``).
    - ``settling_time`` counts from the event; ``None`` means never settled
      within the window.
    """
    if len(t) < 3:
        raise ValueError("Need at least 3 samples")
    spec = _band_spec(band, band_pct, band_of, "step")
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    warnings: list[str] = []
    quality: list[str] = []
    if event_time is None:
        t_e = float(t[0])
        start_level, end_level = _estimate_levels(y)
        start_std, end_std = _level_stability(y)
        before_span = None
    else:
        t_e = checked_event(t, event_time)
        before_span, after_span = _level_spans(t, t_e)
        start_level, start_std = _level_over(t, y, *before_span)
        end_level, end_std = _level_over(t, y, *after_span)
        after = t >= t_e
        t, y = t[after], y[after]
        if len(t) < 3:
            raise ValueError("Need at least 3 samples at or after event_time")
    iv = float(initial_value) if initial_value is not None else start_level
    fv = float(final_value) if final_value is not None else end_level

    delta = fv - iv
    if abs(delta) < _LEVEL_EPSILON:
        raise ValueError(
            f"No step detected: |final - initial| = {abs(delta):.3e} "
            f"(initial={iv:.6g}, final={fv:.6g}). Widen the window or pass "
            "explicit initial_value/final_value."
        )

    # Auto-level estimate gating: when a leading/trailing window is too noisy to
    # bootstrap a rail, fall back to the boundary sample (y[0] / y[-1]) on that
    # side and surface a warning rather than refusing. Surfacer, not judger — we
    # return a usable best-effort number plus the caveat and let the caller judge,
    # rather than hard-failing when both ends are noisy (the old behaviour). When
    # both are noisy both fall-backs fire and both warnings are emitted; the
    # genuine "no step exists" guards below still raise, because that's a fact,
    # not a judgement. A level before an event is not replaced: it is read from
    # before the event, where y[0] is no better, and the reply says so instead.
    abs_delta = abs(delta)
    start_noisy = initial_value is None and _unsettled(start_std, abs_delta)
    end_noisy = final_value is None and _unsettled(end_std, abs_delta)
    if start_noisy and before_span is not None:
        gate_quality, gate_warnings = _level_before_gate(start_std, abs_delta, before_span)
        quality += gate_quality
        warnings += gate_warnings
    elif start_noisy:
        iv = float(y[0])
        delta = fv - iv
        abs_delta = abs(delta)
        warnings.append(
            f"Leading-10% stddev ({start_std:.3g}) high vs |final-initial| "
            f"({abs_delta:.3g}); using y[0]={iv:.6g} as initial_value. "
            "Pass an explicit initial_value to suppress."
        )
    if end_noisy:
        fv = float(y[-1])
        delta = fv - iv
        abs_delta = abs(delta)
        warnings.append(
            f"Trailing-10% stddev ({end_std:.3g}) high vs |final-initial| "
            f"({abs_delta:.3g}); using y[-1]={fv:.6g} as final_value. "
            "Response may not be fully settled."
        )
    if (start_noisy and before_span is None) or end_noisy:
        # A rail was bootstrapped from a boundary sample rather than a stable
        # mean — finite and usable, but rougher. Machine-readable so a consumer
        # can weight it without parsing the warning text.
        quality.append("levels_bootstrapped_from_boundary")
    if abs_delta < _LEVEL_EPSILON:
        raise ValueError(
            f"After fallback, |final - initial| collapsed to {abs_delta:.3e}; "
            "widen the window or pass explicit initial_value/final_value."
        )

    # After the auto-level logic settles, a window that captures a full pulse
    # (rise AND fall) has a peak-to-peak swing that dwarfs the net initial→final
    # delta, so overshoot_pct is computed against a tiny baseline and balloons
    # (peak / |tiny delta| → millions of percent). Surfacer, not judger: surface
    # the condition with its evidence and still return the number, rather than
    # refusing — the caller (often an LLM that recognises an absurd overshoot)
    # judges. Only on the auto-level path; explicit levels mean the caller
    # deliberately chose the baseline.
    if initial_value is None and final_value is None:
        y_pk_pk = float(np.ptp(y))
        if _is_full_pulse(y_pk_pk, abs_delta):
            # The net step is a near-zero baseline, so overshoot/undershoot/
            # settling divide by ~0 and are *undefined*, not merely suspect. The
            # code names the observable condition (net step small vs the window's
            # swing — typically a full pulse), NOT a verdict; the return nulls
            # those metrics rather than emitting an authoritative-looking number.
            quality.append("net_step_small_vs_swing")
            warnings.append(
                f"Window peak-to-peak swing ({y_pk_pk:.3g}) dwarfs the net "
                f"|final - initial| ({abs_delta:.3g}) — the window appears to capture "
                f"a full pulse (rise AND fall), so overshoot/undershoot/settling are "
                f"undefined (returned as null). Narrow t_start/t_end to one transition, "
                f"or pass explicit initial_value/final_value, if this isn't intended."
            )

    direction = "rising" if delta > 0 else "falling"

    if direction == "rising":
        overshoot_signal = y - fv
        undershoot_signal = iv - y
    else:
        overshoot_signal = fv - y
        undershoot_signal = y - iv

    over_idx = _largest_positive_peak(overshoot_signal)
    if over_idx is not None:
        peak_idx = over_idx
        overshoot_pct = float(overshoot_signal[peak_idx] / abs_delta * 100.0)
    else:
        peak_idx = int(np.argmax(y) if direction == "rising" else np.argmin(y))
        overshoot_pct = 0.0

    peak_value = float(y[peak_idx])
    peak_time = float(t[peak_idx])

    under_idx = _largest_positive_peak(undershoot_signal)
    undershoot_pct = (
        float(undershoot_signal[under_idx] / abs_delta * 100.0) if under_idx is not None else 0.0
    )

    tol = _band_width(spec, abs_delta, fv)
    band_text = _band_text(tol, spec)
    # Shared last-band-exit crossing (interpolated between the last out-of-band
    # sample and the first in-band one, so a coarse adaptive tail doesn't land
    # the time a full timestep late). Same helper the disturbance times use, so
    # the edge handling stays single-sourced.
    settling_time, bracket_dt = _band_exit_time(t, y, fv, tol, t_e)
    # Deferred until after the suppression gates: a warning describing the
    # interpolation accuracy of a settling_time must not ship when that
    # settling_time is nulled in the output.
    interp_warning: str | None = None
    if settling_time == 0.0 and bracket_dt is None:
        warnings.append(
            f"Signal is already within the {band_text} band at the event; "
            "settling_time=0 (the window may start after settling)"
        )
    elif settling_time is None:
        warnings.append(f"Signal did not settle within the {band_text} band by end of window")
    elif bracket_dt is not None:
        interp_warning = _coarse_interpolation_warning("settling_time", settling_time, bracket_dt)

    # The gates on the final level. Overshoot/undershoot stay (bounded error vs
    # an outright wrong "settled at T"); an explicit final_value — which clears
    # end_noisy and the dwell check — measures against a known asymptote. The
    # dwell check is on the auto-final path only, and not where the metrics are
    # undefined anyway.
    metrics_undefined = "net_step_small_vs_swing" in quality
    settling_time, gate_quality, gate_warnings = _settle_gates(
        settling_time,
        tail_noisy=end_noisy,
        check_dwell=final_value is None and not metrics_undefined,
        span=float(t[-1]) - t_e,
        band_text=band_text,
        remedy=(
            "Pass an explicit final_value to measure settling against a known "
            "asymptote, or extend the simulation window."
        ),
    )
    quality += gate_quality
    warnings += gate_warnings

    # A full-pulse window makes overshoot/undershoot/settling undefined (computed
    # against a ~0 baseline) — return null, not a nonsense magnitude. peak_value /
    # peak_time / levels stay valid (they're real samples). The escape hatch is
    # intact: the flag only fires on the auto-level path, so explicit
    # initial_value/final_value bypasses it and returns real metrics.
    if settling_time is not None and not metrics_undefined and interp_warning:
        warnings.append(interp_warning)
    return {
        "direction": direction,
        "event_time": t_e,
        "initial_value": iv,
        "final_value": fv,
        "peak_value": peak_value,
        "peak_time": peak_time,
        "overshoot_pct": None if metrics_undefined else float(overshoot_pct),
        "undershoot_pct": None if metrics_undefined else float(undershoot_pct),
        "settling_time": None if metrics_undefined else settling_time,
        "band": float(tol),
        "band_pct": spec[1],
        "band_of": spec[2],
        "quality": quality,
        "warnings": warnings,
    }


def _band_exit_time(
    t: np.ndarray, y: np.ndarray, center: float, tol: float, t_ref: float
) -> tuple[float | None, float | None]:
    """Time from ``t_ref`` of the LAST exit from the band ``[center ± tol]``,
    searched over the samples at or after ``t_ref``.

    Interpolates the crossing between the last out-of-band sample and the first
    in-band one, so a coarse adaptive tail doesn't land the time a full timestep
    late. Returns ``(time_from_t_ref, bracket_dt)``; ``(0.0, None)`` when the
    signal never leaves the band, ``(None, None)`` when it is still outside at
    the final sample.
    """
    start = int(np.searchsorted(t, t_ref, side="left"))
    t, y = t[start:], y[start:]
    outside_idx = np.where(np.abs(y - center) > tol)[0]
    if len(outside_idx) == 0:
        return 0.0, None
    if outside_idx[-1] == len(y) - 1:
        return None, None
    k = int(outside_idx[-1])
    tk, tk1 = float(t[k]), float(t[k + 1])
    y0, y1 = float(y[k]), float(y[k + 1])
    boundary = center + tol if y0 > center else center - tol
    frac = (boundary - y0) / (y1 - y0) if y1 != y0 else 1.0
    frac = min(max(frac, 0.0), 1.0)
    bracket_dt = tk1 - tk
    return tk + frac * bracket_dt - float(t_ref), bracket_dt


def analyze_disturbance_response(
    t: np.ndarray,
    y: np.ndarray,
    *,
    event_time: float | None = None,
    band: float | None = None,
    band_pct: float | None = None,
    band_of: BandOf | None = None,
) -> DisturbanceResponseOutput:
    """How far ``y`` departs after an event from the level it held before it,
    and how long after the event it comes to rest.

    ``event_time`` defaults to the first sample, which leaves no level before
    it and is refused: pass the time of the event. The band is ``band`` in
    signal units, or ``band_pct`` (2 by default) percent of the deviation
    (``band_of="deviation"``) or of the final value (``"final_value"``).
    See :class:`DisturbanceResponseOutput` for what each field reads.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 3:
        raise ValueError("Disturbance response needs at least 3 samples in the window.")
    spec = _band_spec(band, band_pct, band_of, "disturbance")
    t_e = checked_event(t, float(t[0]) if event_time is None else event_time)
    before_span, after_span = _level_spans(t, t_e)
    level_before, before_spread = _level_over(t, y, *before_span)
    final_value, final_spread = _level_over(t, y, *after_span)

    after = t >= t_e
    t_after, y_after = t[after], y[after]
    min_idx = int(np.argmin(y_after))
    max_idx = int(np.argmax(y_after))
    min_value = float(y_after[min_idx])
    max_value = float(y_after[max_idx])
    undershoot = max(0.0, level_before - min_value)
    overshoot = max(0.0, max_value - level_before)
    deviation = max(undershoot, overshoot)
    deviation_idx = min_idx if undershoot >= overshoot else max_idx

    quality: list[str] = []
    warnings: list[str] = []
    tol = _band_width(spec, deviation, final_value)
    times: dict[str, float | None] = {"recovery_time": None, "settling_time": None}
    if spec[2] == "deviation" and deviation <= _LEVEL_EPSILON:
        quality.append("no_deviation")
        warnings.append(
            "The signal does not depart from level_before after the event, so a band "
            "of the deviation is 0 and no times are given; pass `band` in signal units."
        )
    else:
        gate_quality, gate_warnings = _level_before_gate(before_spread, deviation, before_span)
        quality += gate_quality
        warnings += gate_warnings
        band_text = _band_text(tol, spec)
        for name, center, around in (
            ("recovery_time", level_before, "level_before"),
            ("settling_time", final_value, "final_value"),
        ):
            time, bracket_dt = _band_exit_time(t, y, center, tol, t_e)
            if time is None:
                quality.append("not_in_band_at_end")
                warnings.append(
                    f"The signal is outside {around} {band_text} at the end of the window, "
                    f"so {name} is left out; extend the simulation window or widen the band."
                )
            elif bracket_dt is None:
                quality.append("deviation_inside_band")
                warnings.append(
                    f"The signal stays within {around} {band_text} after the event, so "
                    f"{name} is left out; a narrower band times the departure."
                )
            else:
                times[name] = time
                coarse = _coarse_interpolation_warning(name, time, bracket_dt)
                if coarse is not None:
                    warnings.append(coarse)
        settling_time, gate_quality, gate_warnings = _settle_gates(
            times["settling_time"],
            tail_noisy=_unsettled(final_spread, deviation),
            check_dwell=True,
            span=float(t[-1]) - t_e,
            band_text=band_text,
            remedy="Extend the simulation window so the signal rests longer before its end.",
        )
        times["settling_time"] = settling_time
        quality += gate_quality
        warnings += gate_warnings

    return {
        "event_time": t_e,
        "level_before": level_before,
        "final_value": final_value,
        "deviation": float(deviation),
        "undershoot": float(undershoot),
        "overshoot": float(overshoot),
        "deviation_time": float(t_after[deviation_idx]),
        "min_value": min_value,
        "min_time": float(t_after[min_idx]),
        "max_value": max_value,
        "max_time": float(t_after[max_idx]),
        "recovery_time": times["recovery_time"],
        "settling_time": times["settling_time"],
        "band": float(tol),
        "band_pct": spec[1],
        "band_of": spec[2],
        "quality": list(dict.fromkeys(quality)),
        "warnings": warnings,
    }


def analyze_timing_between(
    t: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    *,
    threshold_a: float | None = None,
    threshold_b: float | None = None,
    threshold_pct: float = 50.0,
    direction_a: str = "rising",
    direction_b: str = "rising",
    nth: int = 1,
) -> TimingBetweenOutput:
    """Time delay between selected threshold crossings on a shared axis.

    Thresholds are per-signal (default 50% of each signal's own range in the
    window) — intentional for asymmetric CMOS where V_in and V_out have
    different rails.
    """
    if len(ya) != len(yb) or len(ya) != len(t):
        raise ValueError(
            f"All three arrays must have equal length; got "
            f"len(t)={len(t)}, len(ya)={len(ya)}, len(yb)={len(yb)}"
        )
    if len(t) < 3:
        raise ValueError("Need at least 3 samples")
    if direction_a not in ("rising", "falling"):
        raise ValueError(f"direction_a must be 'rising' or 'falling', got {direction_a!r}")
    if direction_b not in ("rising", "falling"):
        raise ValueError(f"direction_b must be 'rising' or 'falling', got {direction_b!r}")
    if not (0 <= threshold_pct <= 100):
        raise ValueError(f"threshold_pct must be in [0, 100], got {threshold_pct}")
    if nth < 1:
        raise ValueError(f"nth must be >= 1, got {nth}")
    t, ya, yb = widened(t), widened(ya), widened(yb)

    def _auto_threshold(y: np.ndarray, name: str) -> float:
        lo = float(np.min(y))
        hi = float(np.max(y))
        if abs(hi - lo) < _LEVEL_EPSILON:
            raise ValueError(
                f"Signal {name} is constant in window (min={lo:.6g}, max={hi:.6g}); "
                "cannot place automatic threshold. Provide an explicit threshold."
            )
        return lo + (threshold_pct / 100.0) * (hi - lo)

    thresh_a = float(threshold_a) if threshold_a is not None else _auto_threshold(ya, "a")
    thresh_b = float(threshold_b) if threshold_b is not None else _auto_threshold(yb, "b")

    crossings_a = _interp_crossings(t, ya, thresh_a, direction=direction_a)
    crossings_b = _interp_crossings(t, yb, thresh_b, direction=direction_b)

    index = nth - 1
    if index >= len(crossings_a) or index >= len(crossings_b):
        raise ValueError(
            f"nth={nth} is unavailable: found {len(crossings_a)} {direction_a} "
            f"crossing(s) of signal_a and {len(crossings_b)} {direction_b} "
            "crossing(s) of signal_b"
        )

    t_a = crossings_a[index]
    t_b = crossings_b[index]

    # All-edges pairing: each A crossing consumes the first unused B crossing
    # at or after it. A pulse train's dead-time / minimum-off audit needs the
    # min/max over ALL pairs — the first pair alone says nothing about the
    # worst edge.
    pairs: list[tuple[float, float]] = []
    j = 0
    for ta_edge in crossings_a:
        while j < len(crossings_b) and crossings_b[j] < ta_edge:
            j += 1
        if j == len(crossings_b):
            break
        pairs.append((ta_edge, crossings_b[j]))
        j += 1
    delays = [tb_edge - ta_edge for ta_edge, tb_edge in pairs]

    warnings: list[str] = []
    if len(crossings_a) > 1 or len(crossings_b) > 1:
        warnings.append(
            f"signal_a has {len(crossings_a)} {direction_a} and signal_b "
            f"{len(crossings_b)} {direction_b} crossing(s) in window; "
            f"t_a/t_b/delay use crossing {nth} of each — read delay_min/delay_max "
            "for the aggregate over all edge pairs"
        )

    delay_min = delay_max = delay_mean = delay_min_at = delay_max_at = None
    if delays:
        min_i = int(np.argmin(delays))
        max_i = int(np.argmax(delays))
        delay_min = float(delays[min_i])
        delay_max = float(delays[max_i])
        delay_mean = float(np.mean(delays))
        delay_min_at = float(pairs[min_i][0])
        delay_max_at = float(pairs[max_i][0])
    return {
        "t_a": float(t_a),
        "t_b": float(t_b),
        "delay": float(t_b - t_a),
        "threshold_a_used": float(thresh_a),
        "threshold_b_used": float(thresh_b),
        "direction_a": direction_a,
        "direction_b": direction_b,
        "num_crossings_a": len(crossings_a),
        "num_crossings_b": len(crossings_b),
        "pair_count": len(pairs),
        "delay_min": delay_min,
        "delay_max": delay_max,
        "delay_mean": delay_mean,
        "delay_min_at": delay_min_at,
        "delay_max_at": delay_max_at,
        "warnings": warnings,
    }


def analyze_periodic(
    t: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float | None = None,
    min_periods: int = 2,
) -> PeriodicMetricsOutput:
    """Period, frequency, duty cycle, jitter for an oscillating signal.

    Uses threshold crossings (default = midpoint of window min/max). For
    drifting or DC-offset signals, set an explicit threshold — the auto
    midpoint moves with the drift.
    """
    if len(t) < 3:
        raise ValueError("Need at least 3 samples")
    if min_periods < 1:
        raise ValueError(f"min_periods must be >= 1, got {min_periods}")
    t, y = widened(t), widened(y)

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if abs(y_max - y_min) < _LEVEL_EPSILON:
        raise ValueError(
            f"Signal is constant in window (min={y_min:.6g}, max={y_max:.6g}); "
            "no periodic behavior to analyze"
        )

    thresh = (y_min + y_max) / 2.0 if threshold is None else float(threshold)
    if thresh <= y_min or thresh >= y_max:
        raise ValueError(
            f"threshold={thresh:.6g} must be strictly between signal min "
            f"({y_min:.6g}) and max ({y_max:.6g})"
        )

    rising = _interp_crossings(t, y, thresh, direction="rising")
    falling = _interp_crossings(t, y, thresh, direction="falling")

    warnings: list[str] = []
    if len(rising) < min_periods + 1:
        raise ValueError(
            f"Only {len(rising)} rising edge(s) found; need at least "
            f"{min_periods + 1} for {min_periods} period(s). Widen the window "
            f"or adjust threshold (currently {thresh:.6g})."
        )

    rising_arr = np.asarray(rising)
    periods = np.diff(rising_arr)
    period_mean = float(np.mean(periods))
    period_std = float(np.std(periods, ddof=0)) if len(periods) > 1 else 0.0
    if period_mean <= 0:
        # Only possible when the time axis carries duplicate or non-monotonic
        # samples (crossings at identical timestamps). Every metric below —
        # not just frequency — is meaningless on such an axis, so fail loudly
        # instead of emitting NaN/garbage numbers that contradict the
        # declared all-finite result shape.
        raise ValueError(
            "Rising-edge spacing is zero or negative — the windowed time axis "
            "contains duplicate or non-monotonic timestamps, so no period can "
            "be measured. Check the window bounds and the source data."
        )
    frequency = 1.0 / period_mean

    # Ringing or glitches near the threshold add extra crossings per cycle, so
    # the edge count — and thus the reported frequency — can be ~2x the true
    # switching rate. When some periods are far shorter than the mean the spacing
    # is bimodal; surface that rather than auto-correct (the user retargets the
    # threshold or windows past the transient).
    if len(periods) >= 3 and period_mean > 0 and float(np.min(periods)) < 0.5 * period_mean:
        warnings.append(
            f"Uneven edge spacing (shortest period {float(np.min(periods)):.3g}s vs mean "
            f"{period_mean:.3g}s): ringing or glitches near the threshold may be adding "
            "crossings, so frequency/duty may be ~2x the true switching rate. Set an "
            "explicit threshold away from the ring, or window past the startup transient."
        )

    duty_cycles: list[float] = []
    high_widths: list[float] = []
    low_widths: list[float] = []
    if falling:
        falling_arr = np.asarray(falling)
        for i in range(len(rising_arr) - 1):
            t_rise = rising_arr[i]
            t_next_rise = rising_arr[i + 1]
            mask = (falling_arr > t_rise) & (falling_arr < t_next_rise)
            between = falling_arr[mask]
            if len(between) == 0:
                continue
            if len(between) > 1:
                # Multiple falling edges per period = non-monotonic within period
                # (e.g. ringy square wave). Use the first.
                pass
            t_fall = float(between[0])
            high = t_fall - t_rise
            low = t_next_rise - t_fall
            period = t_next_rise - t_rise
            if period > 0:
                duty_cycles.append(high / period)
                high_widths.append(high)
                low_widths.append(low)
    else:
        warnings.append("No falling edges found at threshold; duty cycle undefined")

    if duty_cycles:
        duty_pct: float | None = float(np.mean(duty_cycles)) * 100.0
        high_width_mean: float | None = float(np.mean(high_widths))
        low_width_mean: float | None = float(np.mean(low_widths))
    else:
        duty_pct = None
        high_width_mean = None
        low_width_mean = None
        if falling:
            warnings.append(
                "Could not pair rising/falling edges into full periods; duty cycle undefined"
            )

    return {
        "period": period_mean,
        "frequency": frequency,
        "jitter_rms": period_std,
        "duty_cycle_pct": duty_pct,
        "pulse_width_high": high_width_mean,
        "pulse_width_low": low_width_mean,
        "num_rising_edges": len(rising),
        "num_falling_edges": len(falling),
        "num_periods_measured": len(periods),
        "threshold_used": float(thresh),
        "warnings": warnings,
    }


class HarmonicEntry(TypedDict):
    """One harmonic in :func:`analyze_thd`.

    ``magnitude`` is the harmonic's sinusoid amplitude in the signal's own
    units (2/sum(window)-scaled one-sided spectrum), not a raw FFT bin.
    """

    n: int
    frequency: float
    magnitude: float
    db_rel: float


class ThdOutput(TypedDict):
    """Return shape of :func:`analyze_thd`.

    ``signal`` is not set by :func:`analyze_thd` itself — the tool layer adds it
    before returning — but it is declared here so the published output schema
    covers every key the ``thd`` tool emits.
    """

    signal: NotRequired[str]
    # Native unit of the signal (V, A, …), added by the tool layer. The
    # per-harmonic ``magnitude`` and the fundamental amplitude are in this unit;
    # the ratios/percentages/dB are dimensionless.
    unit: NotRequired[str]
    fundamental_hz: float
    fundamental_source: Literal["given", "detected"]
    thd_ratio: float
    thd_pct: float
    thd_db: float
    thd_n_ratio: float
    thd_n_pct: float
    harmonics: list[HarmonicEntry]
    n_harmonics_used: int
    window: str
    coherent: bool
    n_cycles: float
    n_fft: int
    fs_hz: float
    warnings: list[str]


def _next_pow2(n: int) -> int:
    return 1 << max(1, n - 1).bit_length()


def _detect_fundamental(t: np.ndarray, y: np.ndarray) -> float | None:
    """Fundamental frequency: the largest non-DC bin of a uniform-resample FFT,
    refined to sub-bin accuracy by quadratic interpolation around the peak.

    A bare argmax resolves the fundamental only to ~1/span Hz; the downstream
    coherent window built from it would then be a non-integer number of cycles
    and leak. Parabolic interpolation of the three bins around the peak pins the
    fundamental far more precisely, so the coherent path stays coherent.
    """
    n = _next_pow2(len(t))
    dt = (float(t[-1]) - float(t[0])) / n
    if dt <= 0:
        return None
    tu = np.linspace(float(t[0]), float(t[-1]), n, endpoint=False)
    yu = np.interp(tu, t, y)
    yu = yu - yu.mean()
    # Hann-window the detection FFT: a rectangular window leaks badly on a
    # non-integer-cycle record, biasing the parabolic peak fit; Hann's smooth
    # main lobe makes log-magnitude parabolic interpolation accurate to ~0.1%.
    spec = np.abs(np.fft.rfft(yu * np.hanning(n)))
    if spec.size < 2:
        return None
    freqs = np.fft.rfftfreq(n, d=dt)
    k = int(np.argmax(spec[1:]) + 1)
    bin_hz = float(freqs[1])
    if 1 <= k < spec.size - 1:
        # Quadratic interpolation on log-magnitude (Smith) for the sub-bin peak.
        a, b, c = (float(np.log(spec[k + d] + 1e-300)) for d in (-1, 0, 1))
        denom = a - 2.0 * b + c
        delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        return (k + delta) * bin_hz
    return float(freqs[k])


def _whole_periods(cycles: float) -> int:
    """The whole periods in a window spanning ``cycles`` of them. The small
    allowance keeps a window that is an exact number of periods, give or take
    rounding, at that number rather than one fewer."""
    return int(np.floor(cycles + 1e-9))


def _resample_uniform(
    t: np.ndarray, y: np.ndarray, t_end: float, *, max_fft: int, n_min: int = 0
) -> tuple[np.ndarray, list[str]]:
    """``y`` on a uniform grid over ``[t[0], t_end)``, by linear interpolation.

    This is how the spectral metrics weight SPICE's non-uniform timestep: each
    grid point reads the straight line between the two simulator samples around
    it, so a cluster of samples packed around an edge counts for the time it
    covers, not for how many samples it holds. The grid has at least as many
    points as the samples and at least ``n_min``, rounded up to a power of two
    and capped at ``max_fft``.

    Returns ``(yu, warnings)``. np.interp is plain linear interpolation with
    no anti-alias filter. It only adds points (no folding) while up-sampling,
    but if the cap forced the grid below the window's own sample count it is
    down-sampling, and content above the grid's Nyquist folds into low bins; the
    warning says so rather than leaving a silently aliased number.
    """
    n = min(_next_pow2(max(t.size, n_min)), max_fft)
    tu = np.linspace(float(t[0]), t_end, n, endpoint=False)
    warnings: list[str] = []
    if n < t.size:
        warnings.append(
            f"Resampled to {n} points from {t.size} samples (FFT length cap "
            f"{max_fft}); content above the resample Nyquist may alias into the "
            "spectrum. Raise max_fft or narrow the window."
        )
    return np.interp(tu, t, y), warnings


#: The highest harmonic a THD sums, the fundamental counted as the first. A
#: larger count is summed to it, and the warnings say so.
THD_HARMONICS_CAP = 50


def analyze_thd(
    t: np.ndarray,
    y: np.ndarray,
    *,
    fundamental: float | None = None,
    n_harmonics: int = 7,
    window: Literal["coherent", "hann"] = "coherent",
    max_fft: int = 1 << 18,
) -> ThdOutput:
    """Total harmonic distortion of a periodic transient signal via FFT.

    Defaults to COHERENT sampling: the record is trimmed to an integer number of
    fundamental periods and a rectangular window is used, so every harmonic lands
    exactly on an FFT bin — no spectral leakage, THD is exact. ``window='hann'``
    instead analyzes the full window with a Hann taper (use when the fundamental
    can't fit an integer number of cycles); the result is then approximate and a
    leakage warning is emitted.

    Every condition the number depends on is surfaced: the fundamental (and
    whether it was given or detected), the window kind, whether sampling was
    coherent, the cycles analyzed, the FFT length and sample rate, and the
    per-harmonic levels. THD = sqrt(Σ harmonic²) / fundamental; THD+N folds in
    all non-fundamental energy (noise included). SPICE's non-uniform timestep is
    resampled onto a uniform grid first (reported as ``fs_hz``).
    """
    if t.shape != y.shape:
        raise ValueError(f"t/y length mismatch: {t.size} vs {y.size}")
    if t.size < 8:
        raise ValueError(f"Need at least 8 samples for an FFT; got {t.size}")
    if n_harmonics < 1:
        raise ValueError(f"n_harmonics must be at least 1; got {n_harmonics}")
    if window not in ("coherent", "hann"):
        raise ValueError(f"window must be 'coherent' or 'hann'; got {window!r}")

    warnings: list[str] = []
    n_harmonics, held = held_to_cap("n_harmonics", n_harmonics, THD_HARMONICS_CAP)
    if held is not None:
        warnings.append(held)
    span = float(t[-1]) - float(t[0])
    if span <= 0:
        raise ValueError("Time window has zero span.")

    if fundamental is not None:
        if fundamental <= 0:
            raise ValueError(f"fundamental must be > 0; got {fundamental}")
        f0 = float(fundamental)
        f0_source: Literal["given", "detected"] = "given"
    else:
        det = _detect_fundamental(t, y)
        if det is None or det <= 0:
            raise ValueError(
                "Could not detect a fundamental frequency; pass fundamental= "
                "(the signal may be aperiodic or too short)."
            )
        f0 = det
        f0_source = "detected"
        warnings.append(
            f"Fundamental auto-detected as {f0:g} Hz (largest FFT bin); pass "
            "fundamental= if that is wrong."
        )

    cycles_avail = f0 * span

    n_cyc = 0  # set in the coherent branch; the coherence guard only reads it there
    if window == "coherent":
        n_cyc = _whole_periods(cycles_avail)
        if n_cyc < 1:
            raise ValueError(
                f"Window spans {cycles_avail:.3g} fundamental cycles (< 1); cannot "
                "sample coherently. Widen [t_start, t_end] or use window='hann'."
            )
        t_end = float(t[0]) + n_cyc / f0
        yu, resample_warnings = _resample_uniform(
            t, y, t_end, max_fft=max_fft, n_min=4 * n_harmonics * n_cyc + 1
        )
        n_fft = yu.size
        win = np.ones(n_fft)
        coherent = True
        n_cycles = float(n_cyc)
        window_label = "coherent (rectangular)"
        fs = n_fft / (n_cyc / f0)
    else:
        yu, resample_warnings = _resample_uniform(t, y, float(t[-1]), max_fft=max_fft)
        n_fft = yu.size
        win = np.hanning(n_fft)
        coherent = False
        n_cycles = cycles_avail
        window_label = "hann"
        fs = n_fft / span
        warnings.append(
            "Hann window: harmonics may straddle bins (spectral leakage), so THD "
            "is approximate. Use window='coherent' for an exact result."
        )
    warnings.extend(resample_warnings)

    yu = yu - yu.mean()
    # Scale to amplitude units (2/sum(win) = one-sided amplitude with window
    # coherent-gain correction; for the rectangular window this is 2/N). Raw
    # rfft bins are N/2 times the sinusoid amplitude — reporting them as
    # per-harmonic "magnitude" mislabels an 0.1 V harmonic as ~819 V at
    # n_fft=16384. Ratios (THD, db_rel) are unaffected by the common factor.
    spec = np.abs(np.fft.rfft(yu * win)) * (2.0 / float(np.sum(win)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    nyq = fs / 2.0
    # Root-sum-squaring a windowed tone's main lobe overcounts its amplitude:
    # the coherent-gain scaling above already calibrates the PEAK bin, so the
    # half-height Hann neighbours add another sqrt(1.5) on top. By Parseval a
    # tone's lobe energy in these units is (amplitude * sqrt(N*sum(win^2)) /
    # sum(win))^2, so dividing a lobe RSS by this factor recovers the
    # amplitude (exactly 1 for the rectangular window).
    lobe_rss_norm = float(np.sqrt(n_fft * np.sum(win * win)) / np.sum(win))

    # Coherent sampling is only exact if the fundamental truly landed on its bin
    # (n_cyc). An imprecise f0 (e.g. auto-detected) makes the window a
    # non-integer number of cycles, spreading the fundamental into neighbouring
    # bins — single-bin reads are then wrong while still claiming exactness.
    # Detect that leakage and degrade to the leakage-tolerant peak-search
    # measurement (below) with a warning, instead of reporting a wrong THD as
    # coherent/exact.
    if coherent and 1 <= n_cyc < spec.size - 1:
        leak = max(float(spec[n_cyc - 1]), float(spec[n_cyc + 1]))
        peak_bin = n_cyc - 1 + int(np.argmax(spec[n_cyc - 1 : n_cyc + 2]))
        if peak_bin != n_cyc or (spec[n_cyc] > 0 and leak > 0.05 * float(spec[n_cyc])):
            coherent = False
            window_label = "near-coherent (residual leakage)"
            warnings.append(
                "Fundamental did not land exactly on an FFT bin (window is not an "
                "integer number of cycles — e.g. an imprecise fundamental); THD is "
                "approximate. Pass a precise fundamental= for an exact result."
            )

    def _bin_mag(target: float) -> tuple[float, float]:
        """(amplitude, frequency) near ``target`` Hz. Exact bin for coherent
        sampling; for a Hann window the energy spreads across the main lobe, so
        root-sum-square the ±2-bin lobe (the same width for every harmonic, so
        the THD ratio stays consistent), calibrate it back to amplitude via
        ``lobe_rss_norm``, and report the peak bin's frequency."""
        k = round(target / fs * n_fft)
        if k <= 0 or k >= spec.size:
            return 0.0, target
        if coherent:
            return float(spec[k]), float(freqs[k])
        lo = max(1, k - 2)
        hi = min(spec.size, k + 3)
        seg = spec[lo:hi]
        j = lo + int(np.argmax(seg))
        return float(np.sqrt(np.sum(seg**2)) / lobe_rss_norm), float(freqs[j])

    fund_mag, fund_freq = _bin_mag(f0)
    if fund_mag <= 0:
        raise ValueError(
            f"Fundamental at {f0:g} Hz has zero magnitude in the spectrum; the "
            "signal may be DC or the fundamental is wrong."
        )

    harmonics: list[HarmonicEntry] = []
    dropped = 0
    sum_sq = 0.0
    for h in range(2, n_harmonics + 1):
        fh = h * f0
        if fh >= nyq:
            dropped += 1
            continue
        mag, fr = _bin_mag(fh)
        sum_sq += mag * mag
        harmonics.append(
            {
                "n": h,
                "frequency": fr,
                "magnitude": mag,
                "db_rel": float(20.0 * np.log10(mag / fund_mag)) if mag > 0 else float("-inf"),
            }
        )
    if dropped:
        warnings.append(
            f"{dropped} requested harmonic(s) lie above Nyquist ({nyq:g} Hz) and "
            "were dropped; raise the sample density or lower n_harmonics."
        )

    thd_ratio = float(np.sqrt(sum_sq) / fund_mag)

    # THD+N: every non-DC, non-fundamental bin's energy relative to the
    # fundamental (Hann gets a ±2-bin guard around the fundamental for leakage).
    k_fund = round(f0 / fs * n_fft)
    mask = np.ones(spec.size, dtype=bool)
    mask[0] = False
    guard = 0 if coherent else 2
    mask[max(1, k_fund - guard) : k_fund + guard + 1] = False  # slice clamps past the end
    # Energy-over-energy ratio: the numerator is a per-bin RSS in raw spec
    # units, so undo the fundamental's lobe→amplitude calibration (a no-op on
    # the coherent/rectangular path, where lobe_rss_norm == 1).
    thd_n_ratio = float(np.sqrt(np.sum(spec[mask] ** 2)) / (fund_mag * lobe_rss_norm))

    if n_cycles < 3:
        warnings.append(
            f"Only {n_cycles:.3g} fundamental cycle(s) in the window; few-cycle "
            "estimates are unreliable — widen the window."
        )

    return {
        "fundamental_hz": fund_freq,
        "fundamental_source": f0_source,
        "thd_ratio": thd_ratio,
        "thd_pct": thd_ratio * 100.0,
        "thd_db": float(20.0 * np.log10(thd_ratio)) if thd_ratio > 0 else float("-inf"),
        "thd_n_ratio": thd_n_ratio,
        "thd_n_pct": thd_n_ratio * 100.0,
        "harmonics": harmonics,
        "n_harmonics_used": len(harmonics),
        "window": window_label,
        "coherent": coherent,
        "n_cycles": n_cycles,
        "n_fft": n_fft,
        "fs_hz": float(fs),
        "warnings": warnings,
    }


class ToneOutput(TypedDict):
    """Return shape of :func:`analyze_tone`.

    The window reads as ``dc + amplitude * sin(2*pi*frequency_hz*t + phase)``
    plus whatever is not at ``frequency_hz``, with ``t`` the run's own time
    axis: zero at the start of the simulation, not of the window, so the phase
    does not depend on where the window starts and two signals' phases
    subtract. ``sin_component`` and ``cos_component`` are the coefficients of
    ``sin(2*pi*frequency_hz*t)`` and ``cos(2*pi*frequency_hz*t)`` in that sum.

    ``signal`` and ``unit`` are added by the tool layer, as on :class:`ThdOutput`.
    """

    signal: NotRequired[str]
    unit: NotRequired[str]
    frequency_hz: float
    # Peak amplitude, in the signal's own unit.
    amplitude: float
    # Degrees in (-180, 180]: atan2(cos_component, sin_component).
    phase_deg: float
    sin_component: float
    cos_component: float
    # Mean over the analyzed window.
    dc: float
    # The analyzed window: the whole periods that fit from the first sample.
    t_start: float
    t_end: float
    n_cycles: int
    warnings: list[str]


#: The fewest grid points per period the tone projection resamples onto. On a
#: grid of N points over n whole periods, harmonic h of the tone lands on bin
#: h*n, which folds onto the measured bin n only if (h-1)*n or (h+1)*n is a
#: multiple of N; with N at least 64*n, no harmonic below the 63rd can.
_TONE_GRID_POINTS_PER_PERIOD = 64

#: Where a sampling step is wide enough to name. The samples are joined by
#: straight lines, and a sinusoid sampled every h and joined that way keeps
#: np.sinc(f*h)**2 of its amplitude: 1.3% low when every step is 1/16 period.
_TONE_WIDEST_STEP_PERIODS = 1 / 16


def analyze_tone(
    t: np.ndarray,
    y: np.ndarray,
    frequency: float,
    *,
    max_fft: int = 1 << 18,
) -> ToneOutput:
    """Amplitude and phase of one frequency in a transient signal.

    The window is trimmed to the whole periods of ``frequency`` that fit from
    its first sample, and the samples are resampled onto a uniform grid by
    linear interpolation, both exactly as :func:`analyze_thd`'s coherent path
    does; so a non-uniform SPICE timestep is weighted by time, and the
    projection onto ``frequency`` is orthogonal to DC and to every harmonic of
    it. See :class:`ToneOutput` for the phase convention.

    ``frequency`` must be the signal's own frequency, given rather than found:
    the phase is referred to time zero, so an error of df in the frequency
    moves it by 360*df*t_start degrees.
    """
    if t.shape != y.shape:
        raise ValueError(f"t/y length mismatch: {t.size} vs {y.size}")
    if t.size < 3:
        raise ValueError(f"Need at least 3 samples; got {t.size}")
    if not math.isfinite(frequency) or frequency <= 0:
        raise ValueError(f"frequency must be finite and > 0; got {frequency}")
    t_start = float(t[0])
    cycles = frequency * (float(t[-1]) - t_start)
    n_cyc = _whole_periods(cycles)
    if n_cyc < 1:
        raise ValueError(
            f"The window spans {cycles:.3g} periods of {frequency:g} Hz; "
            "a whole-period measurement needs at least one. Widen the window or "
            "start it earlier."
        )
    t_end = t_start + n_cyc / frequency
    yu, warnings = _resample_uniform(
        t, y, t_end, max_fft=max_fft, n_min=_TONE_GRID_POINTS_PER_PERIOD * n_cyc + 1
    )
    n = yu.size
    if n_cyc >= n // 2:
        raise ValueError(
            f"{n_cyc} periods of {frequency:g} Hz do not fit on a {n}-point resample "
            "grid (two points a period at the least); narrow the window or raise max_fft."
        )

    # The grid runs exactly n_cyc turns of the tone, so bin n_cyc is the tone and
    # bin 0 the mean; scaled to amplitude, yu reads dc + Re(c * e^{jw(t - t_start)}).
    spectrum = np.fft.rfft(yu)
    c = 2.0 * complex(spectrum[n_cyc]) / n
    # Refer it to t = 0. The rotation is the fractional turn at t_start, taken
    # before the multiply by 2*pi so a window many periods in loses no digits.
    c *= cmath.exp(-2j * math.pi * math.fmod(frequency * t_start, 1.0))
    cos_component = c.real
    sin_component = -c.imag
    phase_deg = math.degrees(math.atan2(cos_component, sin_component))
    if phase_deg == -180.0:  # atan2 gives -pi for a negative zero cosine part
        phase_deg = 180.0

    # Joining samples by straight lines reads a sinusoid low across a wide
    # step. The step that straddles t_end is part of the window too.
    widest = float(np.max(np.diff(t[: np.searchsorted(t, t_end) + 1]))) * frequency
    if widest > _TONE_WIDEST_STEP_PERIODS:
        loss_pct = (1.0 - float(np.sinc(min(widest, 1.0))) ** 2) * 100.0
        warnings.append(
            f"The widest sampling step in the window is {widest:.3g} of a period. "
            "Samples are joined by straight lines, which read a sinusoid's "
            f"amplitude low across steps that wide ({loss_pct:.2g}% low were every "
            "step that wide); a smaller .tran maximum timestep removes it."
        )

    return {
        "frequency_hz": float(frequency),
        "amplitude": abs(c),
        "phase_deg": phase_deg,
        "sin_component": sin_component,
        "cos_component": cos_component,
        "dc": float(spectrum[0].real) / n,
        "t_start": t_start,
        "t_end": t_end,
        "n_cycles": n_cyc,
        "warnings": warnings,
    }


def compute_signal_stats(
    t: np.ndarray,
    y: np.ndarray,
) -> SignalStatsOutput:
    """Time-weighted signal statistics over the window [t[0], t[-1]].

    Uses trapezoidal integration so non-uniform sample spacing is handled
    correctly (LTspice adaptively varies dt). For uniform axes the results
    match ``np.mean`` / ``sqrt(np.mean(y**2))``.

    Returns time-weighted ``mean``, ``rms``, ``std``, and ``abs_mean`` plus
    sample-space ``min`` / ``max`` / ``pk_pk`` and window metadata. If the
    window collapses to a single instant (``duration == 0``), falls back to
    unweighted statistics over the raw samples.
    """
    if len(t) != len(y):
        raise ValueError(f"Axis and wave have different lengths: {len(t)} vs {len(y)}")
    if len(t) < 1:
        raise ValueError("Signal has no samples")
    t, y = widened(t), widened(y)

    t_start = float(t[0])
    t_end = float(t[-1])
    duration = t_end - t_start

    y_min = float(np.min(y))
    y_max = float(np.max(y))
    # Named t_at_min/t_at_max (time OF the extremum) — t_min/t_max would read
    # as window bounds next to t_start/t_end.
    t_at_min = float(t[int(np.argmin(y))])
    t_at_max = float(t[int(np.argmax(y))])

    mean, std = _mean_and_spread(t, y)
    rms = float(np.sqrt(trapezoid_mean(t, y * y)))
    abs_mean = trapezoid_mean(t, np.abs(y))

    return {
        "t_start": t_start,
        "t_end": t_end,
        "duration": float(duration),
        "num_samples": len(t),
        "mean": mean,
        "rms": rms,
        "std": std,
        "abs_mean": abs_mean,
        "min": y_min,
        "max": y_max,
        "pk_pk": y_max - y_min,
        "t_at_min": t_at_min,
        "t_at_max": t_at_max,
    }


def trapezoid_mean(t: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal average of ``y`` over ``[t[0], t[-1]]``, which is correct on
    LTspice's adaptive timestep; the plain mean when the window is one instant."""
    duration = float(t[-1] - t[0])
    if duration > 0 and len(t) >= 2:
        return float(np.trapezoid(y, t) / duration)
    return float(np.mean(y))


def _mean_and_spread(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The mean of ``y`` over ``[t[0], t[-1]]`` and its spread (standard
    deviation), both by :func:`trapezoid_mean`.

    The spread is taken from the deviations from the mean, not as
    ``mean(y**2) - mean(y)**2``, whose two terms agree in nearly every digit
    when a small ripple sits on a large level.
    """
    mean = trapezoid_mean(t, y)
    return mean, math.sqrt(max(trapezoid_mean(t, (y - mean) ** 2), 0.0))


class TraceStats(TypedDict):
    """What :func:`summarize_trace` reports about one trace."""

    min: float | None
    max: float | None
    x_at_min: float | None
    x_at_max: float | None
    initial: float | None
    final: float | None
    mean: NotRequired[float | None]
    non_finite: NotRequired[int]


def summarize_trace(
    x: np.ndarray,
    y: np.ndarray,
    *,
    time_weighted_mean: bool,
) -> TraceStats:
    """Extremes, end values and (on a time axis) the mean of one plotted trace.

    Returns ``min``/``max`` with the axis value where each occurs
    (``x_at_min``/``x_at_max``), the first and last sample (``initial``/
    ``final``), and, when ``time_weighted_mean`` is set, the trapezoidal mean
    of :func:`trapezoid_mean`. The mean is left out for a sweep axis: an
    average over swept voltage or log-spaced frequency depends on the sweep, not
    the circuit.

    Non-finite samples are left out of every statistic, as
    :func:`window_and_clean` leaves them out of the ``signal_stats`` recipe, and
    counted in ``non_finite`` (present only when there are some). ``initial`` and
    ``final`` are the first and last samples themselves, so either is ``None``
    when that sample is not finite; every statistic is ``None`` when no sample
    is.
    """
    if len(x) != len(y):
        raise ValueError(f"Axis and wave have different lengths: {len(x)} vs {len(y)}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    n_bad = int(len(y) - np.count_nonzero(finite))
    xs, ys = (x[finite], y[finite]) if n_bad else (x, y)

    stats: TraceStats = {
        "min": None,
        "max": None,
        "x_at_min": None,
        "x_at_max": None,
        "initial": float(y[0]) if len(y) and finite[0] else None,
        "final": float(y[-1]) if len(y) and finite[-1] else None,
    }
    if len(ys):
        lo, hi = int(np.argmin(ys)), int(np.argmax(ys))
        stats.update(
            min=float(ys[lo]), max=float(ys[hi]), x_at_min=float(xs[lo]), x_at_max=float(xs[hi])
        )
    if time_weighted_mean:
        stats["mean"] = trapezoid_mean(xs, ys) if len(ys) else None
    if n_bad:
        stats["non_finite"] = n_bad
    return stats


def _unfold_compressed_time(t: np.ndarray) -> np.ndarray:
    """A stored LTspice time axis in the coordinates every reader uses.

    LTspice may store a compressed transient's time value negated, and
    spicelib's ``Axis.get_wave`` reads a ``time`` axis through ``abs()`` (so
    every server raw read, and ``raw_parser._deck_axis_value``, sees the
    magnitude). An array taken from the stored data directly still carries the
    signs and reads as out of order. The fold applies only when the axis is
    out of order and its magnitudes are not, so an increasing axis that is
    genuinely negative (time shifted to put an edge at 0) is left as it is.
    """
    if len(t) < 2 or not np.any(t < 0) or np.all(np.diff(t) >= 0):
        return t
    folded = np.abs(t)
    return folded if np.all(np.diff(folded) >= 0) else t


class _TimeMass:
    """The time a piecewise-linear signal spends at or below each breakpoint.

    Built from the positive-duration segments between consecutive samples. A
    flat segment holds its whole duration at one value, so it is kept as an
    atom (a sorted cumulative table); a sloped one spreads its duration evenly
    over ``[lo, hi]``. Every evaluation sums non-negative terms, never a
    running difference, so a near-flat segment's large density cannot cancel
    away the mass of its neighbours, and the sum is non-decreasing in the
    value, which the quantile search below relies on.
    """

    def __init__(self, t: np.ndarray, y: np.ndarray) -> None:
        dt = np.diff(t)
        held = dt > 0  # a repeated time point holds no time
        dt = dt[held]
        a = y[:-1][held]
        b = y[1:][held]
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        flat = hi == lo
        order = np.argsort(lo[flat], kind="stable")
        self._atom_values = lo[flat][order]
        self._atom_cumulative = np.concatenate(([0.0], np.cumsum(dt[flat][order])))
        sloped = ~flat
        self._ramp_dt = dt[sloped]
        self._ramp_lo = lo[sloped]
        self._ramp_span = hi[sloped] - lo[sloped]
        self._scratch = np.empty_like(self._ramp_lo)
        #: Ramp mass by breakpoint index. Every level's bisection starts from
        #: the same midpoints, and a bracket's ends were visited on the way.
        self._ramp_mass: dict[int, float] = {}
        ends = np.zeros(len(y), dtype=bool)
        ends[:-1] |= held
        ends[1:] |= held
        #: Candidate quantiles: the samples that end a held segment, sorted
        #: and unique (never empty: the caller has refused a window that holds
        #: no time). Between two neighbours the mass is linear in the value.
        self.breakpoints = np.unique(y[ends])
        #: The mass at the top breakpoint, computed the way every other
        #: evaluation is, so the 1.0 level compares against the exact total.
        self.total = self.at(len(self.breakpoints) - 1)

    def at(self, index: int, *, inclusive: bool = True) -> float:
        """Time at or below breakpoint ``index`` (strictly below for an atom
        there when not inclusive)."""
        v = self.breakpoints[index]
        side: Literal["left", "right"] = "right" if inclusive else "left"
        atoms = float(self._atom_cumulative[np.searchsorted(self._atom_values, v, side=side)])
        ramps = self._ramp_mass.get(index)
        if ramps is None:
            # Division, not a precomputed reciprocal: (hi - lo) / (hi - lo) is
            # exactly 1, so a value at the top of a ramp counts its whole
            # duration. One scratch buffer instead of a temporary per step.
            fraction = self._scratch
            np.subtract(v, self._ramp_lo, out=fraction)
            np.divide(fraction, self._ramp_span, out=fraction)
            np.clip(fraction, 0.0, 1.0, out=fraction)
            np.multiply(fraction, self._ramp_dt, out=fraction)
            ramps = self._ramp_mass[index] = float(fraction.sum())
        return atoms + ramps

    def quantile(self, level: float) -> float:
        """The smallest value the signal spends ``level`` of its time at or below.

        Level 0 is the lowest value the signal holds for any time: the
        smallest ``v`` whose mass is positive rather than merely reached.
        """
        target = level * self.total

        def reached(index: int) -> bool:
            mass = self.at(index)
            return mass > target if level == 0.0 else mass >= target

        # Smallest breakpoint index whose mass reaches the target; the top
        # breakpoint always does (its mass is the total).
        low, high = 0, len(self.breakpoints) - 1
        while low < high:
            mid = (low + high) // 2
            if reached(mid):
                high = mid
            else:
                low = mid + 1
        if low == 0:
            return float(self.breakpoints[0])
        below = float(self.breakpoints[low - 1])
        above = float(self.breakpoints[low])
        mass_below = self.at(low - 1)
        # Mass just under `above`: linear from `mass_below` up to here. When it
        # already passes the target the quantile is on that slope; otherwise
        # the target is met only by the atom sitting at `above`.
        mass_under = self.at(low, inclusive=False)
        if mass_under > target:
            step = (target - mass_below) / (mass_under - mass_below) * (above - below)
            return min(max(below + step, below), above)
        return above


def time_weighted_quantiles(
    t: np.ndarray,
    y: np.ndarray,
    levels: Sequence[float],
    t_start: float | None = None,
    t_end: float | None = None,
) -> TimeWeightedQuantilesOutput:
    """Quantiles of a transient signal weighted by time, not by sample.

    The signal is the straight line between consecutive samples, the same
    reading the trapezoidal ``mean``/``rms`` of :func:`compute_signal_stats`
    make. A level ``p`` in ``[0, 1]`` returns the smallest value ``v`` the
    signal spends at least a fraction ``p`` of ``[t_start, t_end]`` at or
    below, so ``levels=[0.01, 0.99]`` bound the value everywhere but the 1% of
    the window at each extreme. ``np.percentile`` over the samples answers a
    different question on LTspice data: the simulator shortens its step
    around every edge, so the samples crowd there and a sample percentile
    reads the edges.

    A segment where the signal is flat holds its duration at one value, so a
    level can land exactly on a rail rather than between rails. A sample on a
    repeated time point holds no time and carries no weight, so ``levels=[0,
    1]`` are the lowest and highest values the signal holds for any time;
    those equal the sample ``min``/``max`` unless the window has such a
    sample at an extreme.

    Windowing and cleaning go through :func:`window_and_clean` (non-finite
    samples are dropped and counted, at least 3 must remain). A time axis
    carrying LTspice's negated compressed-time markers, taken straight from
    the stored data, is read through ``abs()`` as spicelib reads it. Raises
    ``ValueError`` on a level outside ``[0, 1]``, on complex input, and on a
    window that spans no time.
    """
    wanted = [float(level) for level in levels]
    if not wanted:
        raise ValueError("No quantile levels given; pass at least one level in [0, 1]")
    for level in wanted:
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"Quantile level {level!r} is outside [0, 1]")
    if np.iscomplexobj(y):
        raise ValueError("Time-weighted quantiles need a real-valued signal, not complex data")
    axis = _unfold_compressed_time(np.asarray(t, dtype=float))
    t_clean, y_clean, dropped = window_and_clean(axis, np.asarray(y, dtype=float), t_start, t_end)
    duration = float(t_clean[-1] - t_clean[0])
    if not duration > 0:
        raise ValueError(
            "The window spans no time (every sample shares one instant); a "
            "time-weighted quantile is undefined there"
        )
    mass = _TimeMass(t_clean, y_clean)
    return {
        "levels": wanted,
        "values": [mass.quantile(level) for level in wanted],
        "t_start": float(t_clean[0]),
        "t_end": float(t_clean[-1]),
        "duration": duration,
        "num_samples": len(t_clean),
        "dropped_nonfinite": dropped,
    }


def _equal_time_buckets(t: np.ndarray, n_buckets: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Tile ``[t[0], t[-1]]`` into up to ``n_buckets`` equal-time buckets.

    Returns ``(edges, bounds, n)``: ``edges`` are the ``n + 1`` bucket boundaries
    and ``bounds`` are ``n + 1`` cumulative sample counts, so bucket ``b`` owns the
    contiguous slice ``[bounds[b]:bounds[b + 1]]`` of a sorted ``t`` (empty buckets
    have ``bounds[b] == bounds[b + 1]``). A degenerate span — or ``n == 1`` —
    collapses to one bucket holding every sample. Assumes a non-decreasing axis.
    """
    x_start = float(t[0])
    x_end = float(t[-1])
    n = min(n_buckets, len(t))
    if x_end <= x_start or n == 1:
        edges = np.array([x_start, x_end], dtype=float)
        idx = np.zeros(len(t), dtype=np.intp)
        n = 1
    else:
        edges = np.linspace(x_start, x_end, n + 1)
        # Bucket index = count of interior edges <= the sample (side="right" so a
        # sample landing exactly on an edge falls into the upper bucket).
        idx = np.searchsorted(edges[1:-1], t, side="right")
    # idx is non-decreasing (t and edges are sorted), so each bucket is a
    # CONTIGUOUS slice; cumulative bincount gives its bounds in O(samples + n).
    return (
        edges,
        np.concatenate(([0], np.cumsum(np.bincount(idx, minlength=n)))).astype(np.intp),
        n,
    )


def stat_envelope(t: np.ndarray, y: np.ndarray, n_buckets: int) -> StatEnvelopeOutput:
    """Decimate a real waveform into up to ``n_buckets`` equal-time buckets.

    Each bucket carries the raw sample ``min``/``max`` over its time slice — a
    narrow spike is never averaged away (the point of an envelope vs a plain
    downsample) — plus time-weighted trapezoidal ``mean``/``rms`` (via
    :func:`compute_signal_stats`, correct on LTspice's adaptive timestep) and
    ``pk_pk``/``crest_factor`` facts. Buckets tile ``[t[0], t[-1]]`` by equal
    time width so each maps to a comparable real interval (like a plot column);
    intervals with no samples are skipped, so ``bucket_count`` may be less than
    the requested count. ``crest_factor`` is ``peak/rms`` (peak =
    max(|min|, |max|)), or ``None`` when ``rms`` is ~0 — a meaningless ratio is
    omitted rather than reported. Assumes a monotonically non-decreasing axis
    (as produced by :func:`window_and_clean`).
    """
    if len(t) != len(y):
        raise ValueError(f"Axis and wave have different lengths: {len(t)} vs {len(y)}")
    if len(t) < 1:
        raise ValueError("Signal has no samples")
    if n_buckets < 1:
        raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")

    x_start = float(t[0])
    x_end = float(t[-1])
    edges, bounds, n = _equal_time_buckets(t, n_buckets)

    buckets: list[WaveformBucket] = []
    for b in range(n):
        lo = int(bounds[b])
        hi = int(bounds[b + 1])
        if hi == lo:
            continue
        core = compute_signal_stats(t[lo:hi], y[lo:hi])
        rms = core["rms"]
        peak = max(abs(core["min"]), abs(core["max"]))
        crest = float(peak / rms) if rms > _LEVEL_EPSILON else None
        buckets.append(
            {
                "x_start": float(edges[b]),
                "x_end": float(edges[b + 1]),
                "min": core["min"],
                "max": core["max"],
                "mean": core["mean"],
                "rms": rms,
                "pk_pk": core["pk_pk"],
                "crest_factor": crest,
                "num_samples": core["num_samples"],
            }
        )

    return {
        "buckets": buckets,
        "point_count": len(t),
        "bucket_count": len(buckets),
        "x_start": x_start,
        "x_end": x_end,
        "decimated": len(t) > len(buckets),
    }


def _equal_log_buckets(x: np.ndarray, n_buckets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile an ascending ``x`` into up to ``n_buckets`` spans of equal ratio.

    Returns the left edge, the right edge and the first sample of each
    non-empty bucket. A coordinate at or below zero has no place on a
    logarithmic axis: those samples share one bucket of their own, counted in
    ``n_buckets``, so their extremes are kept and, unless there is only one
    bucket, no positive sample is thinned with them.
    """
    n = max(1, min(n_buckets, len(x)))
    first_positive = int(np.searchsorted(x, 0.0, side="right"))
    positive = x[first_positive:]
    if n == 1 or not len(positive):
        return x[:1], x[-1:], np.zeros(1, dtype=np.intp)
    if first_positive:
        n -= 1
    edges = np.geomspace(positive[0], positive[-1], n + 1, dtype=float)
    # As _equal_time_buckets: a sample on an edge falls into the upper bucket.
    bucket, first = np.unique(
        np.searchsorted(edges[1:-1], positive, side="right"), return_index=True
    )
    left, right, starts = edges[bucket], edges[bucket + 1], first + first_positive
    if first_positive:
        left = np.concatenate((x[:1], left))
        right = np.concatenate((x[first_positive - 1 : first_positive], right))
        starts = np.concatenate(([0], starts))
    return left, right, starts


def downsample_minmax(
    x: np.ndarray, y: np.ndarray, target_points: int, scale: AxisScale
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample ``(x, y)`` to about ``target_points``, preserving min and max.

    Buckets the axis into spans equal in ``scale``, the scale the axis is drawn
    in (``result_kinds.axis_scale``), so each covers the same width of a chart:
    equal differences (:func:`_equal_time_buckets`) or equal ratios
    (:func:`_equal_log_buckets`). Equal differences of a frequency axis would
    leave its low decades a point or two. Emits two points per non-empty bucket
    — its ``min`` at the left edge and ``max`` at the right — so a narrow
    glitch's amplitude survives display decimation, losing only sub-bucket
    timing. Returns flat ``(x, y)`` arrays in axis order. Computes only
    per-bucket min/max via ``reduceat`` over the contiguous slices (not the full
    envelope stats). For an unbucketed view pass ``target_points`` >= the
    sample count.

    Used by ``plot_waveform`` to bound the points handed to the browser; the
    full-resolution data stays on disk (``export_waveform``).
    """
    xs, (ys,) = downsample_minmax_traces(x, [y], target_points, scale)
    return xs, ys


def downsample_minmax_traces(
    x: np.ndarray, traces: Sequence[np.ndarray], target_points: int, scale: AxisScale
) -> tuple[np.ndarray, list[np.ndarray]]:
    """:func:`downsample_minmax` for several traces on one axis, bucketed once.

    The points kept are the axis's buckets alone, so every trace is returned at
    the same ones.
    """
    if len(x) == 0:
        return np.empty(0, dtype=float), [np.empty(0, dtype=float) for _ in traces]
    # The buckets need an ascending axis; a high->low sweep (a .dc 5 0
    # or descending .noise) otherwise reads x_end <= x_start and collapses to a
    # single bucket — two output points for the whole curve. Flip to ascending,
    # bucket, then restore the caller's axis order.
    flipped = x.size > 1 and x[0] > x[-1]
    if flipped:
        x = x[::-1]
        traces = [y[::-1] for y in traces]
    n_buckets = max(1, target_points // 2)
    if scale == "log":
        left, right, block_starts = _equal_log_buckets(x, n_buckets)
    else:
        edges, bounds, _ = _equal_time_buckets(x, n_buckets)
        nonempty = bounds[1:] > bounds[:-1]
        left, right, block_starts = edges[:-1][nonempty], edges[1:][nonempty], bounds[:-1][nonempty]
    xs = np.empty(2 * len(block_starts), dtype=float)
    xs[0::2] = left
    xs[1::2] = right
    kept: list[np.ndarray] = []
    for y in traces:
        ys = np.empty_like(xs)
        ys[0::2] = np.minimum.reduceat(y, block_starts)
        ys[1::2] = np.maximum.reduceat(y, block_starts)
        kept.append(ys[::-1] if flipped else ys)
    return (xs[::-1] if flipped else xs), kept


#: What :func:`compute_measurement_stats` counts a step with no number under
#: when no reason comes with it.
NO_REASON_GIVEN = "reason_not_given"


def _count_no_number(
    values: Sequence[float | None], reasons: Sequence[str | None] | None
) -> tuple[int, dict[str, int]]:
    """The steps of ``values`` with no number, by the reason given for each:
    how many the simulator printed failed, and the rest by reason."""
    failed = 0
    other: dict[str, int] = {}
    for step, value in enumerate(values):
        if value is not None:
            continue
        reason = reasons[step] if reasons is not None and step < len(reasons) else None
        if reason == FAILED:
            failed += 1
        else:
            key = reason or NO_REASON_GIVEN
            other[key] = other.get(key, 0) + 1
    return failed, other


def compute_measurement_stats(
    measurements: Mapping[str, Sequence[float | None]],
    *,
    histogram_bins: int = 10,
    measurement: str | None = None,
    reasons: Mapping[str, Sequence[str | None]] | None = None,
) -> dict[str, MeasurementStatsEntry]:
    """Aggregate stats across all steps of a ``.MEAS`` result dict.

    A ``None`` entry has no number: it is counted, and left out of the
    statistics over the numbers. ``reasons`` gives, by name and step, why a
    step has none, as the log decoder answers it
    (:func:`~ltspice_mcp.lib.log_types.no_number_reasons`): ``failure_count``
    counts the steps whose reason is that the simulator printed the
    measurement failed, and ``no_number`` counts every other such step under
    its reason. A ``None`` no reason comes with is counted under
    :data:`NO_REASON_GIVEN`, never as a failure. If ``measurement`` is given,
    stats are computed for only that one, named in any case
    (:func:`~ltspice_mcp.lib.log_types.measurement_named`).
    """
    if histogram_bins < 0:
        raise ValueError(f"histogram_bins must be >= 0, got {histogram_bins}")

    names = list(measurements.keys())
    if measurement is not None:
        named = measurement_named(measurement, names)
        if named is None:
            raise ValueError(
                f"Measurement {measurement!r} not found. Available: "
                f"{', '.join(measurements.keys()) or '<none>'}"
            )
        names = [named]

    result: dict[str, MeasurementStatsEntry] = {}
    for name in names:
        values = measurements[name]
        total = len(values)
        valid = [v for v in values if v is not None]
        valid_count = len(valid)
        failure_count, no_number = _count_no_number(values, (reasons or {}).get(name))

        if valid_count == 0:
            result[name] = {
                "total_count": total,
                "valid_count": valid_count,
                "failure_count": failure_count,
                "no_number": no_number,
                "min": None,
                "max": None,
                "mean": None,
                "median": None,
                "std": None,
                "p10": None,
                "p90": None,
                "min_step_index": None,
                "max_step_index": None,
                "histogram": [],
            }
            continue

        arr = np.asarray(valid, dtype=float)
        e_min = float(np.min(arr))
        e_max = float(np.max(arr))

        # Neutral min/max, not best/worst: whether higher or lower is better is
        # the metric's polarity, which the aggregator can't know — the caller
        # judges. (Mirrors batch_results' max_case_run/min_case_run.)
        min_step: int | None = None
        max_step: int | None = None
        min_val: float | None = None
        max_val: float | None = None
        for i, v in enumerate(values):
            if v is None:
                continue
            if min_val is None or v < min_val:
                min_val = v
                min_step = i
            if max_val is None or v > max_val:
                max_val = v
                max_step = i

        histogram: list[HistogramBin] = []
        if histogram_bins > 0 and valid_count >= 2 and e_min < e_max:
            counts, edges = np.histogram(arr, bins=histogram_bins)
            histogram = [
                {
                    "bin_start": float(edges[i]),
                    "bin_end": float(edges[i + 1]),
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

        result[name] = {
            "total_count": total,
            "valid_count": valid_count,
            "failure_count": failure_count,
            "no_number": no_number,
            "min": e_min,
            "max": e_max,
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=0)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "min_step_index": min_step,
            "max_step_index": max_step,
            "histogram": histogram,
        }

    return result
