"""The numeric core behind every ``analyze_results`` recipe.

One function per recipe discriminant, each with the same shape::

    async def <metric>(source, recipe, step, state) -> MetricValue

``source`` is an explicit :class:`~ltspice_mcp.lib.services.AnalysisSource` —
the raw, its log, its deck, and the identity of the run they came from. It is
passed, never inherited: an earlier design injected the source through a
task-local and handed the reader a decoy path argument it was expected to
ignore, which made "which file did this number come from?" unanswerable from
the call site. :data:`METRICS` maps each recipe class to its function, and
``tools/analyze.py`` looks the recipe up there rather than branching on type.

The functions return plain dicts because the key set of a metric depends on
the data it read — ``signal_stats`` answers with different keys for a
transient, a DC sweep, an AC sweep and a noise run — so the wire shape is
declared by each tool's output contract rather than by a return annotation
that would have to be optional in every field. Non-finite scrubbing belongs to
the response edge, not here: a caller reading a metric in-process sees the
value the maths produced.
"""

from __future__ import annotations

import asyncio
import cmath
import contextlib
import math
import re
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, NoReturn, TypeAlias

import numpy as np

from ltspice_mcp.errors import (
    LTSpiceMCPError,
    NoAxisError,
    ResultError,
    ResultHoldsNoPointError,
    ResultHoldsNoSignalError,
)
from ltspice_mcp.lib import services
from ltspice_mcp.lib.ac_analysis import (
    HALF_POWER_DB,
    Quantity,
    SearchDirection,
    compute_filter_metrics,
    compute_resonances,
    compute_return_loss,
    compute_roll_off,
    compute_stability_metrics,  # noqa: TID251 - the stability recipe
    find_crossings_any_quantity,
    gain_at_frequencies,
    integrate_noise,
    prepare_ac_arrays,
)
from ltspice_mcp.lib.ac_structure import analyze_ac_structure
from ltspice_mcp.lib.continuation import Unfilled, inspect_call
from ltspice_mcp.lib.decoded_log import DecodedLog
from ltspice_mcp.lib.decoded_raw import DecodedPlot, DecodedRaw, declared_unit
from ltspice_mcp.lib.device_names import (
    AmbiguousName,
    ambiguous_detail,
    current_device,
    device_names,
    device_query,
    fold_name,
    owner_path,
    parse_device_param,
    path_text,
    writes_xvii_names,
)
from ltspice_mcp.lib.format import (
    format_spice_value,
    held_to_cap,
    parse_spice_value,
    same_value,
)
from ltspice_mcp.lib.log_conditions import decoded_run_diagnostics, reply_fields
from ltspice_mcp.lib.log_parser import (
    DEVICE_OP_TABLE_DIGITS,
    device_key,
    measurement_cards,
    printed_once_refusal,
    result_unreadable,
)
from ltspice_mcp.lib.log_types import (
    NO_NUMBER_REASONS,
    MeasurementsOutput,
    measurement_failed,
    measurement_named,
    measurements_printed,
    no_number_reasons,
    result_numbers,
)
from ltspice_mcp.lib.raw_parser import (
    build_simulation_summary,
    compute_ac_bandwidth_metrics,
    declared_type,
    detect_sim_type,
    extract_operating_point,
    get_step_count,
    is_ac_analysis,
    is_dc_analysis,
    is_noise_analysis,
    is_operating_point,
    is_transient_analysis,
    nearest_index,
    node_voltages,
    query_point_value,
    real_axis,
    safe_magnitude_db,
    sample_to_dict,
    trace_unit,
)
from ltspice_mcp.lib.recipes import (
    RECIPE_MODELS,
    AcStructureRecipe,
    BodeCrossingRecipe,
    BodeFilterRecipe,
    BodePointRecipe,
    BodeSlopeRecipe,
    EdgesRecipe,
    MeasurementsRecipe,
    NoiseIntegralRecipe,
    OperatingPointRecipe,
    PeriodicRecipe,
    PlotRecipe,
    Recipe,
    ResonanceRecipe,
    ReturnLossRecipe,
    SignalStatsRecipe,
    StabilityRecipe,
    SummaryRecipe,
    ThdRecipe,
    TimeStepsRecipe,
    TimingRecipe,
    ToneRecipe,
    TransientResponseRecipe,
    ValueRecipe,
    WaveformRecipe,
    Window,
    quantile_row,
)
from ltspice_mcp.lib.result_kinds import AC_SHAPED, kind_named
from ltspice_mcp.lib.result_observations import (
    deck_observation_inputs,
    deck_one_ac_frequency,
    relay_observations,
)
from ltspice_mcp.lib.signal_analysis import (
    THD_HARMONICS_CAP,
    BandOf,
    UnorderedAxisError,
    analyze_disturbance_response,  # noqa: TID251 - the transient_response recipe
    analyze_edge,
    analyze_periodic,
    analyze_pulse_response,
    analyze_thd,
    analyze_timing_between,
    analyze_tone,
    checked_event,
    compute_measurement_stats,
    compute_signal_stats,
    event_at_window_start,
    time_weighted_quantiles,
    window_and_clean,
    window_span,
)
from ltspice_mcp.lib.trace_names import (
    ambiguous_candidates,
    find_trace,  # noqa: TID251 - an op-point value's name, read against the .log's names
    is_input_noise,
    names_sheet_parts,
    naming_note,
)
from ltspice_mcp.state import SessionState

#: The call that reads a run's native quantities as a table.
RESULTS_TABLE_CALL = inspect_call("results", job_id=Unfilled("job_id"), view="table")

#: One metric's answer. See the module docstring for why this is not a
#: TypedDict: the key set is chosen by the data, not by the recipe.
MetricValue: TypeAlias = dict[str, Any]

AggregatedField = Literal["value", "at"]

# What an empty ``device_op_points`` bucket means and how to fill it. One
# string because two channels carry it — the operating-point value's own
# ``warnings`` and the consolidated analyze path's ``observations`` — and a
# caller who reaches the same dead end by either route must be given the same
# way out.
NO_DEVICE_OP_POINTS_NOTE = (
    "No small-signal device params (gm/gds/vth/vdsat) in this run. "
    "On LTspice add '.options logopinfo' to the deck (run_experiments adds it "
    "automatically for .op runs); on "
    "ngspice .save them, e.g. '.save all @m1[gm] @m1[gds] @m1[id]'."
)


# ---------------------------------------------------------------------------
# Shared reading helpers
# ---------------------------------------------------------------------------


def parse_time(s: str | None, name: str) -> float | None:
    """Parse a SPICE-notation time value; return None if input is None."""
    if s is None:
        return None
    try:
        v = parse_spice_value(s)
    except ValueError as e:
        raise ResultError(f"Invalid {name} value: {e}") from e
    if not math.isfinite(v):
        raise ResultError(f"{name} must be finite, got {s!r}")
    return v


def parse_freq(s: str | float, name: str = "frequency") -> float:
    """Parse a SPICE-notation frequency into a finite positive float.

    Tolerates a trailing ``Hz`` unit, spaced or not: ``'159Hz'``, ``'15.9kHz'``
    and ``'159 Hz'`` are the natural ways to write a frequency. The value parser
    reads a unit written against the number as LTspice does; the strip also
    takes the spaced one.

    A number is taken as given, never through SPICE text: ``spice_text``
    rounds to ten digits, which moves a phase referred to t = 0 by up to
    360 * f * t * 5e-10 degrees.
    """
    if isinstance(s, str):
        cleaned = s.strip()
        if cleaned[-2:].lower() == "hz":
            cleaned = cleaned[:-2].strip()
        try:
            v = parse_spice_value(cleaned)
        except ValueError as e:
            raise ResultError(f"Invalid {name} value {s!r}: {e}", show_hint=False) from e
    else:
        v = float(s)
    if not math.isfinite(v):
        raise ResultError(f"{name} must be finite, got {s!r}")
    if v <= 0:
        raise ResultError(f"{name} must be positive, got {s!r} ({v})")
    return v


def parse_freq_pair(pair: list[str] | None, name: str) -> tuple[float, float] | None:
    if pair is None:
        return None
    if len(pair) != 2:
        raise ResultError(f"{name} must have exactly 2 elements, got {len(pair)}")
    lo = parse_freq(pair[0], f"{name}[0]")
    hi = parse_freq(pair[1], f"{name}[1]")
    if lo >= hi:
        raise ResultError(f"{name}: low ({lo}) must be less than high ({hi})")
    return lo, hi


def spice_text(value: float | str | None) -> str | None:
    """A recipe's SPICE-notation field as the text the parsers accept."""
    if value is None:
        return None
    return format_spice_value(value)


def window_bounds(window: Window | None) -> tuple[str | None, str | None]:
    """A recipe window as the ``(start, end)`` SPICE-notation pair."""
    if window is None:
        return None, None
    return spice_text(window.start), spice_text(window.end)


def reject_non_transient(raw) -> None:
    """Reject AC / DC / noise raws from a transient-only metric.

    edge/pulse/periodic/timing read rise-times, periods, and delays off a time
    axis; an AC sweep (frequency axis, complex data), a .DC sweep (voltage
    axis), or a noise spectrum (frequency axis) all produce meaningless numbers
    here, so refuse them with a pointer to the right recipe. A .op raw has no
    axis and is not a sweep; the caller's get_axis call is guarded to surface a
    clean ResultError pointing at operating_point.
    """
    if not (is_transient_analysis(raw) or is_operating_point(raw)):
        # show_hint=False: the redirect above is the complete guidance — the
        # generic verify-with-check_job hint would misdirect (errors.py contract).
        raise ResultError(
            f"This tool requires transient analysis (.tran) data; got {detect_sim_type(raw)!r}. "
            "For a .DC sweep use the value or signal_stats recipe; for frequency-domain "
            "(.AC / .noise) use the bode_* or signal_stats recipes.",
            show_hint=False,
        )


def _point_a_step_at_one_frequency(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot holds one point a step at a frequency only its deck
    names, as a stepped ``.ac`` or ``.noise`` at one frequency does
    (``result_kinds``)."""
    kind = kind_named(raw.descriptor.stepped_kind)
    return kind is not None and kind.stepping == "point_a_step" and kind.axis == "deck"


def _no_axis_error(raw: DecodedRaw | DecodedPlot) -> NoAxisError:
    """Why a plot with no sampled axis cannot be read along one, and what reads it."""
    if raw.descriptor.analysis == "op":
        hint = "Use operating_point to read this bias point."
    elif _point_a_step_at_one_frequency(raw):
        hint = (
            "It holds one point a step: read it with the value recipe and no 'at', "
            "or api.load_raw(...).value(name, step=k)."
        )
    else:
        hint = (
            f"Read its quantities through {RESULTS_TABLE_CALL} "
            "or api.load_raw(...).table()."
        )
    return NoAxisError(
        f"Selected plot {raw.descriptor.plot_index} ({raw.descriptor.analysis}) "
        f"is a table with no sampled axis. {hint}"
    )


def guarded_axis(raw: DecodedRaw | DecodedPlot, step: int) -> np.ndarray:
    """Real-valued sweep axis for ``step`` (``raw_parser.real_axis``, which
    refuses an axis whose imaginary part can be a coordinate), or a clean
    error for a plot with no sampled axis (an operating point, a table) naming
    what reads it."""
    if raw.descriptor.axis is None:
        raise _no_axis_error(raw)
    return real_axis(np.asarray(raw.get_axis(step=step)))


def window_indices(axis: np.ndarray, ts: float | None, te: float | None) -> tuple[int, int]:
    """``[lo, hi)`` sample indices for the ``[ts, te]`` window on a real axis
    (``signal_analysis.window_span``).

    Unlike ``window_and_clean`` this keeps non-finite samples (full-fidelity
    egress) and imposes no minimum sample count. An empty selection
    (``lo >= hi``) is returned, not raised: a stepped export may legitimately
    have one step whose axis does not reach the window, and the caller decides
    whether to skip that step or fail the whole export.
    """
    try:
        return window_span(axis, ts, te)
    except UnorderedAxisError as exc:
        raise ResultError(f"{exc}; omit the window to export the full axis.") from exc
    except ValueError as exc:
        raise ResultError(str(exc)) from exc


def apply_window(
    axis: np.ndarray,
    wave: np.ndarray,
    t_start: str | None,
    t_end: str | None,
    *,
    allow_descending: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    ts = parse_time(t_start, "t_start")
    te = parse_time(t_end, "t_end")
    try:
        return window_and_clean(axis, wave, ts, te, allow_descending=allow_descending)
    except ValueError as e:
        raise ResultError(str(e)) from e


def run_compute(compute, *args, **kwargs) -> dict:
    """Invoke a pure-compute function, re-raising ValueError as ResultError."""
    try:
        return compute(*args, **kwargs)
    except ValueError as e:
        raise ResultError(str(e)) from e


async def read_log_warnings(
    source: services.AnalysisSource,
    state: SessionState,
    *,
    logs: DecodedLog | None = None,
) -> tuple[list[str], list[str]]:
    """``(unrecognized-variable warnings, run-level solve-failure lines)`` from
    the source's ``.log``.

    The first is per-signal: a typo'd or unsupported ``.save``'d ``@dev[param]``
    is written to the raw as a real-looking ``0.0`` trace, and the only tell
    that it's bogus is the simulator's unrecognized-variable warning. The second
    is run-wide: a singular/non-converged solve taints every value, so a read
    relays it whatever trace was asked for.
    """
    if logs is None:
        logs = await services.load_logs(source, state)
    if logs.pairing.status == "other_run":
        # Another run's log says nothing of this one (log_of_another_run).
        return [], []
    diags = logs.value("diagnostics")
    unrecognized = [
        w
        for w in diags["warnings"]
        if "unrecognized" in w.lower() or "can't find" in w.lower() or "@" in w
    ]
    return unrecognized, services.solve_failure_lines(diags)


def unrecognized_matches(warning: str, signal: str) -> bool:
    """True when an unrecognized-variable ``warning`` concerns ``signal`` — by
    the signal's name or its ``@dev[param]`` token appearing in the warning. The
    only tell a ``.save``'d variable is bogus is its mention in the log, so this
    is how a read decides whether a 0.0 trace it touched is the real result."""
    sig_l = fold_name(signal)
    parsed = parse_device_param(sig_l)
    at_token = None if parsed is None else device_key(*parsed)
    said = fold_name(warning)
    return sig_l in said or (at_token is not None and at_token in said)


async def solve_failures(source: services.AnalysisSource, state: SessionState) -> list[str]:
    """Run-level solve-failure log lines (singular matrix / non-convergence).

    A failed-but-completed solve taints EVERY value in the raw, not one trace,
    so any read relays these regardless of the signal asked for. Empty when the
    solve finished clean or there is no ``.log``.
    """
    return (await read_log_warnings(source, state))[1]


async def signal_log_warnings(
    source: services.AnalysisSource,
    signal: str,
    state: SessionState,
    *,
    logs: DecodedLog | None = None,
) -> list[str]:
    """Warnings for a single-value read: the signal-filtered unrecognized-variable
    message (only when the queried trace IS the bogus one, matched by its
    ``@dev[param]`` token or the resolved name) plus any run-level solve
    failures."""
    unrecognized, failures = await read_log_warnings(source, state, logs=logs)
    matched = [w for w in unrecognized if unrecognized_matches(w, signal)]
    warnings: list[str] = []
    if matched:
        warnings.append(
            f"Queried {signal!r}, but the simulator did not recognize it (see log) "
            "— this value is not a real result: " + "; ".join(matched)
        )
    warnings.extend(failures)
    return warnings


async def reraise_with_solve_failure(
    e: ResultError,
    source: services.AnalysisSource,
    state: SessionState,
) -> NoReturn:
    """Re-raise ``e``, enriched with any terminal solve failure from the run's
    ``.log``. A failed-but-completed solve often leaves the data degenerate
    enough that the metric itself raises (e.g. no detectable edge), so the
    generic measurement error alone hides the solve failure that explains it."""
    failures = await solve_failures(source, state)
    if failures:
        raise ResultError(
            f"{e} — the simulator log reports a solve failure that likely explains "
            f"this: {'; '.join(failures)}",
            suggestions=e.suggestions or None,
            show_hint=False,
            python_route=e.python_route,
        ) from e
    raise e


async def run_metric(
    source: services.AnalysisSource, state: SessionState, compute, *args, **kwargs
) -> dict:
    """``run_compute`` for a raw-backed metric: on failure, name any terminal
    solve failure from the run's ``.log`` in the error so a degenerate-data
    raise points at the bad solve instead of just the missing feature."""
    try:
        return run_compute(compute, *args, **kwargs)
    except ResultError as e:
        await reraise_with_solve_failure(e, source, state)


async def relay_solve_failures(
    source: services.AnalysisSource, data: dict, state: SessionState
) -> dict:
    """Standard tail for a raw-backed metric: relay any run-level solve failure
    into ``data["warnings"]``, the channel these metrics surface. Routing every
    metric through here keeps the relay from being forgotten when one is added.
    """
    data.setdefault("warnings", []).extend(await solve_failures(source, state))
    return data


async def _logs_for_raw(
    source: services.AnalysisSource, state: SessionState, raw: DecodedRaw
) -> DecodedLog:
    """Use companion facts from the same capture when they are already resident."""
    if raw.logs is not None:
        return raw.logs
    return await services.load_logs(source, state)


async def load_real_signal(
    source: services.AnalysisSource,
    signal: str,
    step: int,
    state: SessionState,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(axis, wave)`` for a transient signal, rejecting AC/complex data."""
    raw = await services.load_raw(source, state)
    reject_non_transient(raw)
    resolved = services.resolve_signal(raw, signal)
    services.validate_step(raw, step)
    axis = guarded_axis(raw, step)
    wave = resolved.wave(raw, step)
    if np.iscomplexobj(wave):
        raise ResultError(
            f"Signal {resolved.name!r} contains complex values; this tool requires "
            "real-valued transient data."
        )
    return axis, wave


@dataclass(frozen=True)
class SignalExpression:
    """What a recipe's ``signal`` names: ``numerator / denominator``, negated
    or not. ``numerator`` None is the constant 1 (``1/A``); ``denominator``
    None divides by nothing (``A``). Each operand is one signal as the raw
    names it, a node pair included."""

    numerator: str | None
    denominator: str | None = None
    negated: bool = False

    @property
    def operands(self) -> tuple[str, ...]:
        return tuple(name for name in (self.numerator, self.denominator) if name is not None)

    @property
    def unsigned(self) -> str:
        """The expression without its sign, as a caller writes it."""
        if self.denominator is None:
            return self.numerator or "1"
        return f"{self.numerator or '1'}/{self.denominator}"

    @property
    def text(self) -> str:
        return f"-{self.unsigned}" if self.negated else self.unsigned

    def forms(self) -> list[SignalExpression]:
        """This expression, its negative, its reciprocal and its negative
        reciprocal: the four ways a gain measured facing either way can be
        written, in that order."""
        reciprocal = SignalExpression(self.denominator, self.numerator, self.negated)
        return [
            self,
            replace(self, negated=not self.negated),
            reciprocal,
            replace(reciprocal, negated=not reciprocal.negated),
        ]


def signal_expression(signal: str) -> SignalExpression:
    """Read a recipe's ``signal``: ``A``, ``A/B`` or ``1/A``, each optionally
    under one leading ``-`` that negates the whole expression. ``A`` and ``B``
    are signals as the raw names them (``V(out)``, ``V(inp,inn)``,
    ``gain_1``); SPICE node names hold no ``/``, so the operator is
    unambiguous.

    The one reader of these operators: every recipe that reads a ratio asks
    here, so each reads the same forms the same way. No other operator is
    read; a ``/`` that does not give two operands, a second ``-``, or a ``-``
    on the denominator alone is refused rather than read as a trace name.
    """
    text = signal.strip()
    negated = text.startswith("-")
    if negated:
        text = text[1:].lstrip()
    if not text:
        raise ResultError(
            f"Signal {signal!r} names nothing; expected 'A', 'A/B' or '1/A', each "
            "optionally with one leading '-'."
        )
    if text.startswith("-"):
        raise ResultError(
            f"Signal {signal!r} has more than one leading '-'; one '-' negates the "
            "whole expression."
        )
    if "/" not in text:
        return SignalExpression(text, None, negated)
    parts = [part.strip() for part in text.split("/")]
    if len(parts) != 2 or not all(parts):
        raise ResultError(
            f"A ratio signal is 'A/B' or '1/A', two operands and one '/'; got {signal!r}."
        )
    numerator, denominator = parts
    if denominator.startswith("-"):
        raise ResultError(
            f"Signal {signal!r} negates its denominator; only a '-' leading the whole "
            f"signal negates it: write '-{numerator}/{denominator[1:].lstrip()}'."
        )
    if denominator == "1":
        raise ResultError(
            f"Signal {signal!r} divides by 1; name {numerator!r} alone.", show_hint=False
        )
    return SignalExpression(None if numerator == "1" else numerator, denominator, negated)


def _singular_ratio(expression: SignalExpression, denominator: str, where: str) -> ResultError:
    """The refusal of a ratio whose denominator is zero where it is read: a
    pole of the requested transfer function, which a recipe reports rather
    than read around."""
    return ResultError(
        f"Ratio {expression.unsigned} is singular {where}: the denominator "
        f"{denominator} is ~0 there, so the transfer function has a pole. Narrow the "
        "window to exclude the null, or pick a denominator that does not cross zero."
    )


async def load_ac_signal(
    source: services.AnalysisSource,
    signal: str,
    step: int,
    state: SessionState,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(freqs, H)`` for an AC signal. Rejects transient data.

    ``signal`` is read by :func:`signal_expression`: a single trace (``V(out)``), a
    transfer-function ratio of two traces (``V(out)/V(mid)``), whose two
    complex AC waves are divided element-wise, or a reciprocal (``1/V(out)``).
    A ratio is the way to express an inter-stage gain, loop gain or PSRR that
    the simulator never stores as its own trace, and either side may be a node
    pair, so an open-loop gain reads as ``V(out)/V(inp,inn)``. A leading ``-``
    negates the whole expression: a 180° phase flip, so a loop gain probed with
    an inverting sense reads in its natural convention without a behavioral
    inverter node in the deck.
    """
    expression = signal_expression(signal)
    raw = await services.load_raw(source, state)
    if not is_ac_analysis(raw):
        # show_hint=False: precise redirect; the generic hint would misdirect.
        raise ResultError(
            f"This tool requires AC analysis data; got {detect_sim_type(raw)!r}. "
            "Use signal_stats (transient) or run a .AC sweep first.",
            show_hint=False,
        )
    services.validate_step(raw, step)
    axis = guarded_axis(raw, step)

    numerator = (
        None
        if expression.numerator is None
        else services.resolve_signal(raw, expression.numerator).wave(raw, step)
    )
    if expression.denominator is None:
        assert numerator is not None
        wave = numerator
    else:
        den_signal = services.resolve_signal(raw, expression.denominator)
        den = den_signal.wave(raw, step)
        with np.errstate(divide="ignore", invalid="ignore"):
            wave = (1.0 if numerator is None else numerator) / den
        # A null (or non-finite) denominator makes the ratio singular at those
        # bins — a genuine pole of the requested transfer function.
        # prepare_ac_arrays would silently drop them and analyze the rest,
        # hiding the pole and skewing every metric. Surface the singularity
        # (which frequencies, how many) instead of fabricating clean numbers.
        singular = ~np.isfinite(wave)
        if singular.any():
            example = float(np.real(axis)[int(np.argmax(singular))])
            raise _singular_ratio(
                expression,
                den_signal.name,
                f"at {int(singular.sum())} of {singular.size} frequencies (e.g. {example:.6g} Hz)",
            )
    if expression.negated:
        wave = -wave
    try:
        return prepare_ac_arrays(axis, wave)
    except ValueError as e:
        raise ResultError(str(e)) from e


# ---------------------------------------------------------------------------
# Operating-point helpers
# ---------------------------------------------------------------------------


def has_active_device(currents: dict[str, float]) -> bool:
    """True if any branch-current name belongs to an M/Q/J/D device — the ones
    with a small-signal operating point (gm/gds/vth/...) — e.g. ``Id(M1)``,
    ``Ic(Q2)``.

    Public because it gates two channels — the operating-point value's own
    empty-op-point warning and the consolidated path's
    ``device_op_points_absent`` observation — and a second copy of the rule is
    how one of them speaks while the other stays silent about the same run.
    """
    return any(
        (device := current_device(name)) is not None and device[:1] in ("m", "q", "j", "d")
        for name in currents
    )


#: The analyses whose plots signal_stats defines statistics for.
_STATS_ANALYSES = frozenset({"transient", "dc", "noise"}) | AC_SHAPED
#: Of those, the ones it reads over a window: their axis is time or a swept
#: value. A plot over frequency (AC-shaped, noise) is read whole.
_WINDOWED_STATS_ANALYSES = frozenset({"transient", "dc"})


def signal_stats_defined(analysis: str, *, windowed: bool = False) -> bool:
    """Whether the signal_stats recipe defines statistics for a plot of this
    analysis, over a window when ``windowed``. signal_stats refuses any other
    request, and a reply that names a call to read a plot's statistics asks
    here which call that is; the waveform recipe reads the samples of the
    rest."""
    if analysis not in _STATS_ANALYSES:
        return False
    return not windowed or analysis in _WINDOWED_STATS_ANALYSES


#: Every bucket that filtering, unit reporting and scalar reads must visit.
OP_BUCKETS = ("voltages", "currents", "device_op_points", "other")


def filter_operating_point(op_data: dict, device: str, *, xvii: bool, schematic: bool) -> bool:
    """Narrow ``op_data`` (in place) to one device's operating-point params +
    terminal currents. Returns whether anything matched.

    Each name is read back to the device path it belongs to
    (``device_names.device_query``; ``xvii`` for a build that names devices as
    XVII does, ``schematic`` for a run of a schematic), so ``device`` matches a
    device as the simulator spells it, a top-level device (``m1``), a device in
    a subcircuit by its own name or path (``mtail``, ``xin.mtail``,
    ``xa.xin.mtail``, or as XVII writes it, ``in:tail``) whichever build or
    simulator wrote it, or an instance, which keeps everything inside it and
    its port currents.
    """
    every = [name for bucket in OP_BUCKETS for name in op_data.get(bucket, {})]
    try:
        names_device = device_query(device, xvii=xvii, schematic=schematic, among=every)
    except AmbiguousName as exc:
        raise ResultError(str(exc), show_hint=False) from None
    matched = False
    for bucket in OP_BUCKETS:
        kept = {}
        for name, value in op_data.get(bucket, {}).items():
            if names_device(name):
                kept[name] = value
                matched = True
        op_data[bucket] = kept
    return matched


def operating_point_units(raw, op_data: dict) -> dict[str, str]:
    """Units for bias values, or specific types in a derived no-axis result."""
    is_bias = is_operating_point(raw) or is_dc_analysis(raw)
    units: dict[str, str] = {}
    for bucket in OP_BUCKETS:
        for name in op_data.get(bucket, {}):
            if is_bias:
                unit = trace_unit(raw, name)
            else:
                # Derived results can use voltage/current columns for gain,
                # impedance or poles. Only a specific type establishes a unit.
                unit = declared_unit(declared_type(raw, name))
                if unit in ("V", "A"):
                    continue
            if unit:
                units[name] = unit
    return units


def operating_point_flat(value: dict[str, Any]) -> dict[str, Any]:
    """Every named number an operating-point value carries, in one map."""
    flat: dict[str, Any] = {}
    for bucket in OP_BUCKETS:
        if isinstance(value.get(bucket), dict):
            flat.update(value[bucket])
    return flat


# ---------------------------------------------------------------------------
# .MEAS aggregation helpers
# ---------------------------------------------------------------------------


def diagnostics_block(diags: list[str], empty_note: str) -> str:
    """Indent diagnostic lines for an error payload, or fall back to
    ``empty_note`` when there is nothing to relay."""
    if not diags:
        return f"  {empty_note}"
    return "\n".join(f"  {d}" for d in diags)


def aggregate_log_measurements(
    meas_data: MeasurementsOutput,
) -> tuple[
    dict[str, list[float | None]],
    dict[str, AggregatedField],
    str,
    dict[str, list[float | None]],
]:
    """Aggregate the answered .MEAS results of one captured log
    (``services.answer_measurements``).

    The interesting case is a ``.step`` log, where each .MEAS name carries
    one value per step; a plain single-run log yields one value per name
    (honest n=1 stats). Each name's numbers are those of the field its entry
    names as holding the result (``answer``); a name whose entry says that is
    not known (``answer_unknown``) gets nulls and no axis.

    Returns ``(flat_values, axis_map, steps_label, at_map)`` — ``at_map`` is the
    per-step ``at`` list per name, so the caller can echo the reported point
    for a single-sample read whose result is its value.
    """
    measurements = meas_data.get("measurements", {})
    if not measurements_printed(meas_data):
        # Surface BOTH errors and warnings — the reason measurements are
        # missing is often a warning (e.g. ngspice "No .measure possible in
        # batch mode"), not an error. Reporting "no diagnostics" while every
        # other tool shows the cause is misleading.
        diags = list(meas_data.get("errors") or []) + list(meas_data.get("warnings") or [])
        err_block = diagnostics_block(diags, "(log contained no .MEAS results and no diagnostics)")
        raise ResultError(f"No .MEAS results in log:\n{err_block}")

    flat_values = {name: result_numbers(entry) for name, entry in measurements.items()}
    axis_map: dict[str, AggregatedField] = {
        name: entry["answer"]  # type: ignore[typeddict-item]
        for name, entry in measurements.items()
        if entry.get("answer") in ("value", "at")
    }
    at_map: dict[str, list[float | None]] = {}
    for name, entry in measurements.items():
        at_field = entry.get("at")
        if isinstance(at_field, list):
            at_map[name] = list(at_field)
        elif isinstance(at_field, int | float):
            at_map[name] = [float(at_field)]
        else:
            at_map[name] = []
    steps_label = f"{meas_data.get('step_count', 1)} step(s)"
    return flat_values, axis_map, steps_label, at_map


def require_measurement(name: str, names: Collection[str]) -> str:
    """The one of a log's measurement ``names`` that a caller's ``name``
    refers to, in any case (:func:`measurement_named`); a name the log does
    not hold is refused with the ones it does."""
    named = measurement_named(name, names)
    if named is None:
        held = ", ".join(sorted(names)) or "none"
        raise ResultError(
            f"No measurement named {name!r} in the log. It holds: {held}. A name "
            "is matched in any case."
        )
    return named


def measurements_at_step(meas_data: MeasurementsOutput, step: int) -> MeasurementsOutput:
    """One step's row of a log's measurement tables.

    Each measurement keeps its value at ``step``, and its ``FROM``, ``TO`` or
    ``AT`` at that step where they vary by step. Row ``n`` of a stepped table
    is the step the log's ``n``-th ``.step`` line names, on both LTspice
    builds (recorded: ``log/meas_step``, ``log/step_two_params``,
    ``log/step_temp``). ``failed_measurements`` names those LTspice printed
    as failed at that step (:func:`measurement_failed`).
    """
    count = max(meas_data.get("step_count") or 0, 1)
    # A log that printed one value for a run of several steps says so, and
    # which step that value is where that is established
    # (log_parser.printed_once_refusal), in place of a count of one step.
    once = printed_once_refusal(meas_data, f"Step {step}")
    if once is not None and not any(
        entry.get("printed_once", {}).get("step") == step
        for entry in meas_data.get("measurements", {}).values()
    ):
        raise ResultError(once, show_hint=False)
    if not 0 <= step < count:
        raise ResultError(
            f"Step {step} is out of range: the log's measurement tables hold {count} step(s)."
        )

    def at_step(field: Any) -> Any:
        if not isinstance(field, list):
            return field
        return field[step] if step < len(field) else None

    one: dict[str, Any] = {}
    for name, entry in meas_data.get("measurements", {}).items():
        # failed_steps and not_established name steps rather than holding a
        # field per step: the step's own failed_measurements says the one, and
        # its null value the other (metrics.measurement_rows names it).
        row = {
            key: at_step(field)
            for key, field in entry.items()
            if key not in ("failed_steps", "not_established")
        }
        row["values"] = [row["values"]]
        one[name] = row
    failed = [
        name
        for name in meas_data.get("failed_measurements") or []
        if measurement_failed(meas_data, name, step)
    ]
    return {**meas_data, "measurements": one, "step_count": 1, "failed_measurements": failed}


def measurement_step_values(
    meas_data: MeasurementsOutput, step_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The stepped values of each row of a log's measurement tables, from the
    log's ``.step`` lines (``step_rows``), row ``n`` the ``n``-th
    (:func:`measurements_at_step`); one empty row for an unstepped log.
    Tables whose rows the lines do not number are refused."""
    count = max(meas_data.get("step_count") or 0, 1)
    step_values = list(step_rows) or [{}]
    if len(step_values) != count:
        raise ResultError(
            f"The log's measurement tables hold {count} steps and its .step lines "
            f"name {len(step_rows)}, so a row cannot be paired with its step. Leave out "
            "'step' and 'all_steps' to read statistics over every row, or read the "
            "rows in order with api.measurements."
        )
    return step_values


def noise_input_source_unit(netlist: Path | None) -> str | None:
    """SI unit implied by a ``.NOISE`` directive's input-source refdes.

    ``.NOISE <output> <src> ...`` names the source inoise is referred to, but
    the trace name alone doesn't say whether that source is voltage or
    current: LTspice always spells the trace ``V(inoise)`` even when
    ``<src>`` is a current source, and ngspice's ``inoise_spectrum`` carries
    no prefix at all. Reads the deck's own ``.NOISE`` line as ground truth —
    a source name starting with V is a voltage source ("V"), I a current
    source ("A"), case-insensitively. Returns None when the deck is
    unavailable, has no ``.NOISE`` directive, or the answer is ambiguous —
    more than one ``.NOISE`` directive that don't agree on the source type, or
    an unrecognized source prefix: the caller then falls back to the existing
    trace-derived unit rather than guessing which directive produced this raw.
    A ``.NOISE`` in the deck's title or after ``.END`` is not one the simulator
    reads (``spice_lex.lex_deck``), so it neither answers nor makes the answer
    ambiguous.
    """
    if netlist is None:
        return None
    try:
        from ltspice_mcp.lib.encoding import read_spice_text
        from ltspice_mcp.lib.spice_lex import lex_deck

        cards = lex_deck(read_spice_text(netlist)).cards
    except Exception:
        return None
    from ltspice_mcp.lib.spice_lex import SpiceLexError, directive_head
    from ltspice_mcp.lib.spice_lex_views import directive_args

    units: set[str | None] = set()
    for card in cards:
        if card.kind != "directive" or directive_head(card) != ".noise":
            continue
        try:
            args = directive_args(card)
        except SpiceLexError:
            units.add(None)  # which source it names is not known: ambiguous
            continue
        if len(args) < 2:
            continue
        prefix = args[1][:1].upper()
        units.add("V" if prefix == "V" else "A" if prefix == "I" else None)
    # Resolve only when every .NOISE directive agrees on one recognized type;
    # otherwise it's ambiguous and we let the trace-derived unit stand.
    if units == {"V"}:
        return "V"
    if units == {"A"}:
        return "A"
    return None


def noise_trace_unit(
    raw: DecodedRaw | DecodedPlot, trace: str, input_source_unit: str | None
) -> tuple[str | None, bool]:
    """The unit a noise-run trace's density is referred to, and whether it was checked.

    The simulator's declared unit (``trace_unit``) stands for every trace but
    the input-referred one: LTspice declares that a voltage even when the
    ``.NOISE`` source is a current source, so it takes ``input_source_unit``
    (the deck's answer from :func:`noise_input_source_unit`) and is unchecked
    when there is none. The unit is of the amplitude; the density is per √Hz.
    """
    unit = trace_unit(raw, trace)
    if unit is not None:
        # Descriptors label the stored density; this helper supplies the unit
        # of its integrated amplitude to both density and RMS consumers.
        unit = unit.removesuffix("/√Hz")
    if not is_input_noise(trace):
        return unit, True
    if input_source_unit is not None:
        return input_source_unit, True
    return unit, False


def unverified_input_noise_warning(unit: str | None) -> str:
    """The caveat on an input-referred noise unit the deck did not confirm.

    One text for every reader that reports the unit, so the ``value`` and
    ``noise_integral`` recipes word the same fact the same way.
    """
    status = "the unit is unknown" if unit is None else f"assuming {unit!r}"
    return (
        "Could not verify the input-referred noise unit against the "
        f"deck's .NOISE source; {status}. Analyze a run "
        "whose deck is known so the .NOISE line can be checked "
        "(V-source -> V, I-source -> A)."
    )


#: How far the sample the ``value`` recipe reads may stand from its ``at``,
#: relative to the larger, and still be reported as an ``exact_match``. Wider
#: than ``format.SAME_VALUE_RTOL``, and than the six printed digits a
#: ``.step`` value is selected to (``step_values.STEP_VALUE_DIGITS``), because
#: they answer different questions: a step value names one of the run's own
#: values, whereas ``at`` is read at the nearest of the samples the
#: simulator chose, which seldom falls on the point itself. The flag is for a
#: read that moved far enough to matter, such as a request outside the axis,
#: clamped to its end, or a coarse ``.dc temp`` sweep snapping 27 to 25.
#: ``test_an_at_read_is_exact_over_a_wider_gap_than_a_step_value_selects``
#: pins the difference.
AT_SNAP_RTOL = 1e-3


def snap_match(requested: float, actual: float) -> bool:
    """Whether the sample read for an ``at`` query (``actual``) is the point
    asked for (``requested``), to :data:`AT_SNAP_RTOL` (``format.same_value``).
    A large gap means the request fell between coarse samples, or outside the
    range and was clamped to its nearest end: flagged rather than presented
    as an exact answer."""
    return same_value(requested, actual, AT_SNAP_RTOL)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------


async def summary(
    source: services.AnalysisSource,
    recipe: SummaryRecipe,
    step: int,
    state: SessionState,
    *,
    signal: str | None = None,
) -> MetricValue:
    """Sim type, axis range, trace list, .MEAS results and run diagnostics.

    A run whose results hold no point (the simulator stopped before its first
    solution, and wrote a results file with none or, by job, kept none) has no
    plot to summarize, so the summary is what the run's log says, with
    ``results_hold_no_point`` and, when no log is beside the file,
    ``log_not_found``. A results file whose plot declares no variable holds no
    signal and is summarized the same way, with ``results_hold_no_signal``.
    """
    raw: DecodedRaw | None = None
    holds_no_signal = False
    if source.raw is not None:
        try:
            raw = await services.load_raw(source, state)
        except ResultHoldsNoSignalError:
            holds_no_signal = True
        except ResultHoldsNoPointError:
            pass
    # Honor ``step`` for the summary itself (range/point_count), not just for
    # ac_bandwidth_metrics. Validate up front so an out-of-range step errors
    # clearly instead of being silently ignored.
    if raw is not None:
        services.validate_step(raw, step)

    # Re-inspection parity with the run-completion summary: a run's own netlist
    # is known, so parse the same requested-outputs and source-amplitude facts
    # the observation surfacer is fed at completion — the same raw must yield
    # the same observations here. A bare raw path has no netlist to trust, so
    # those observations stay unarmed on that path.
    requested = None
    source_amplitudes = None
    if source.netlist is not None:
        requested, source_amplitudes = await asyncio.to_thread(
            deck_observation_inputs, source.netlist
        )

    logs = (
        await services.load_logs(source, state)
        if raw is None
        else await _logs_for_raw(source, state, raw)
    )
    # What the simulator said about the run, with the rules its run row was
    # classified with when it ended, so the two answers are one.
    descriptor = None if raw is None else raw.descriptor
    if source.producer is not None:
        producer = source.producer
    else:
        producer = services.source_producer(
            source,
            read_dialect=(
                descriptor.dialect
                if descriptor is not None and descriptor.dialect_evidence
                else None
            ),
            reported=await asyncio.to_thread(services.source_reported_build, source, logs),
        )
    said = reply_fields(decoded_run_diagnostics(logs, producer))
    cards = await asyncio.to_thread(measurement_cards, source.netlist)
    read = source.raw or source.log
    # A job's case without a results file is read only when it kept its log.
    assert read is not None
    try:
        # The worker has materialized every array and companion section. This
        # deadline covers resident summary computation; no artifact parser or
        # source-file read occurs inside the summary builder.
        facts = await services.bounded_parse(
            read,
            lambda: build_simulation_summary(
                raw,
                logs,
                None,
                step=step,
                value_scan=True,
                requested=requested,
                source_amplitudes=source_amplitudes,
                producer=producer,
                cards=cards,
                # Whether the log's measurements can be read is the run
                # row's answer, so the summary gives the same reason.
                measurements_unread=services.source_measurements_unread(source, logs, producer),
            ),
        )
    except ResultError:
        raise
    except Exception as e:
        # Suppress the generic ResultError hint — it points at the summary
        # recipe, which is the thing that just failed (self-referential).
        raise ResultError(f"Failed to build summary: {e}", show_hint=False) from e

    # Compute AC bandwidth metrics on AC raws. When ``signal`` is omitted,
    # auto-pick the first node voltage and warn — silently dropping
    # ac_bandwidth_metrics leaves the caller wondering why their AC summary had
    # no metrics. A device parameter (ngspice's v(@m1[vth])) is none.
    if raw is None:
        facts["results_hold_no_signal" if holds_no_signal else "results_hold_no_point"] = True
        if "log" in logs.captured.absent:
            facts["log_not_found"] = True
        return {**facts, **said}
    ac_metrics = None
    ac_signal_used: str | None = None
    if is_ac_analysis(raw):
        ac_signal_used = signal
        if ac_signal_used is None:
            ac_signal_used = next(iter(node_voltages(raw)), None)
            if ac_signal_used is not None:
                facts.setdefault("warnings", []).append(
                    f"AC summary built without an explicit ``signal``; "
                    f"defaulted to {ac_signal_used!r} for ac_bandwidth_metrics. "
                    "Pass ``signal=`` to choose a different trace."
                )
            else:
                facts.setdefault("warnings", []).append(
                    "AC summary built without an explicit ``signal``, and the plot "
                    "holds no node voltage to default to, so it has no "
                    "ac_bandwidth_metrics. Pass ``signal=`` to compute them on a trace."
                )
        if ac_signal_used:
            with contextlib.suppress(Exception):
                ac_metrics = compute_ac_bandwidth_metrics(raw, ac_signal_used, step)
            # On a multi-step run the metric is for one step only; the bare
            # number next to step_count=N otherwise reads as the whole-run
            # answer (it isn't — it's wrong for the other N-1 steps).
            if ac_metrics is not None and facts.get("step_count", 1) > 1:
                ac_metrics["step"] = step
                facts.setdefault("warnings", []).append(
                    f"ac_bandwidth_metrics is for step {step} of "
                    f"{facts['step_count']}; pass step=N for other steps."
                )

    data = {**facts, **said}
    if ac_metrics:
        data["ac_bandwidth_metrics"] = ac_metrics
    if ac_signal_used and ac_signal_used != signal:
        data["ac_signal_used"] = ac_signal_used
    return data


def _row_failed(table: Mapping[str, Any], named: Mapping[str, list[int]]) -> list[str]:
    """The measurements LTspice printed failed at the row's steps, in the
    order the log printed them."""
    order = list(table["failed_measurements"])
    return sorted(named, key=lambda name: order.index(name) if name in order else len(order))


def _row_unreadable(table: Mapping[str, Any], named: Mapping[str, list[int]]) -> dict[str, Any]:
    """What the log printed where each measurement's number belongs."""
    return {name: result_unreadable(table["measurements"][name]) for name in named}


def _row_answer_unknown(
    table: Mapping[str, Any], named: Mapping[str, list[int]]
) -> dict[str, Any]:
    """Why the field holding each measurement's result is not known."""
    return {name: table["measurements"][name]["answer_unknown"] for name in named}


def _row_not_established(
    table: Mapping[str, Any], named: Mapping[str, list[int]]
) -> dict[str, Any]:
    """The row's steps whose printed value is not established, and why."""
    return {
        name: {"steps": steps, "reason": table["measurements"][name]["not_established"]["reason"]}
        for name, steps in named.items()
    }


#: How a measurements row gives each reason a value has no number
#: (log_types.NO_NUMBER_REASONS), from the log's answered table and the
#: measurements it holds at the row's steps, by those steps. Every reason has
#: one: a reason added to the list without one stops the import.
_ROW_REASONS: dict[str, Callable[[Mapping[str, Any], Mapping[str, list[int]]], Any]] = {
    "failed_measurements": _row_failed,
    "unreadable": _row_unreadable,
    "answer_unknown": _row_answer_unknown,
    "not_established": _row_not_established,
}
assert set(_ROW_REASONS) == {reason.field for reason in NO_NUMBER_REASONS}


async def measurements(
    source: services.AnalysisSource,
    recipe: MeasurementsRecipe,
    step: int | None,
    state: SessionState,
    *,
    measurement: str | None = None,
) -> MetricValue:
    """Aggregated .MEAS results from the run's log, keyed by measurement name:
    over every step, or with ``step`` over that step's row alone."""
    (value,) = await measurement_rows(source, recipe, [step], state, measurement=measurement)
    return value


async def measurement_rows(
    source: services.AnalysisSource,
    recipe: MeasurementsRecipe,
    steps: Sequence[int | None],
    state: SessionState,
    *,
    measurement: str | None = None,
) -> list[MetricValue]:
    """The measurements recipe's value at each of ``steps``, from one read of
    the run's log: ``None`` aggregates every step, an index reads that step's
    row (:func:`measurements_at_step`). Each names the measurements LTspice
    printed as failed at its steps in ``failed_measurements``, and those it
    printed as other than a number in ``unreadable``, and the steps whose
    printed value is not established as the result in ``not_established``.
    The deck and the build that wrote the run are read once for all of them."""
    logs = await services.load_logs(source, state)
    decoded = services.read_measurements(source, logs)
    # A log was captured, or read_measurements refused: it is source's log.
    assert source.log is not None
    whole = await services.answer_measurements(source, decoded)
    tables = [whole if step is None else measurements_at_step(whole, step) for step in steps]

    # Why each step has no number is the log decoder's answer, read over the
    # whole run (a step's row keeps the run's step numbers in ``unreadable``
    # and ``not_established``) and taken at the step a row reads.
    whole_reasons: dict[str, list[str | None]] = {}
    # The same, by measurement and reason: the steps it holds at, in one pass.
    steps_by_reason: dict[str, dict[str, list[int]]] = {}

    def aggregate_each() -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
        rows = []
        whole_reasons.update(
            {name: no_number_reasons(whole, name) for name in whole["measurements"]}
        )
        for name, why in whole_reasons.items():
            grouped = steps_by_reason.setdefault(name, {})
            for i, reason in enumerate(why):
                if reason is not None:
                    grouped.setdefault(reason, []).append(i)
        for step, table in zip(steps, tables, strict=True):
            flat_values, axis_map, _steps_label, at_map = aggregate_log_measurements(table)
            stats = run_compute(
                compute_measurement_stats,
                flat_values,
                histogram_bins=recipe.histogram_bins,
                measurement=measurement,
                reasons=(
                    whole_reasons
                    if step is None
                    else {name: why[step : step + 1] for name, why in whole_reasons.items()}
                ),
            )
            rows.append((stats, axis_map, at_map))
        return rows

    aggregated = await services.bounded_parse(source.log, aggregate_each)
    values: list[MetricValue] = []
    for step, (stats, axis_map, at_map) in zip(steps, aggregated, strict=True):
        # Surface which field each stat block was computed from so a downstream
        # consumer can tell "this is the level (constant)" from "this is the
        # WHEN-clause crossing frequency".
        for name, entry in stats.items():
            if name not in axis_map:
                continue  # its entry says the field is not known: no axis is chosen
            entry["aggregated_field"] = axis_map[name]
            # The point a single-run .meas whose result is its value printed
            # with it (a FIND's AT, a MAX's time): echoed, as callers reading
            # their .meas often want it too.
            if entry["aggregated_field"] == "value" and entry.get("total_count") == 1:
                crossings = [a for a in at_map.get(name, []) if a is not None]
                if crossings:
                    entry["at"] = crossings[0]
        if recipe.field is not None:
            require_measurement(recipe.field, stats)
        if recipe.names is not None:
            chosen = {require_measurement(name, stats) for name in recipe.names}
            stats = {name: entry for name, entry in stats.items() if name in chosen}
        row: dict[str, Any] = {"stats": stats}
        # Why each value this row reads has no number, by the reasons the log
        # decoder gives (log_types.NO_NUMBER_REASONS): the row names a
        # measurement under each reason that holds at a step it reads, as the
        # statistics beside it count those steps. A row read at one step names
        # only that step's. The run summary beside it shows the whole run's
        # measurements at any step, and so names what failed at any step
        # (raw_parser.build_simulation_summary). Pinned by
        # test_a_summary_names_failures_at_any_step_and_a_step_row_its_own.
        for reason in NO_NUMBER_REASONS:
            if step is None:
                named = {
                    name: found
                    for name in stats
                    if (found := steps_by_reason.get(name, {}).get(reason.field))
                }
            else:
                named = {
                    name: [step]
                    for name in stats
                    if step < len(why := whole_reasons.get(name, ()))
                    and why[step] == reason.field
                }
            if named:
                row[reason.field] = _ROW_REASONS[reason.field](whole, named)
        # A value the log printed once for a run of several steps: how many,
        # and which step's it is where that is established
        # (log_parser.answered_measurements). It is a number, not a reason.
        once = {
            name: entry["printed_once"]
            for name, entry in whole["measurements"].items()
            if "printed_once" in entry and name in stats
        }
        if once:
            row["printed_once"] = once
        values.append(row)
    return values


async def value(
    source: services.AnalysisSource,
    recipe: ValueRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """One signal's value at one point on the run's primary axis.

    With no ``at``, a run whose axis holds a single sample answers from that
    sample. An operating point, which has no axis, falls back to its bias point,
    where the expression is addressed by the name the operating point carries.
    A stepped ``.ac`` or ``.noise`` at one frequency answers from the one point
    it holds at the step. Its raw stores no frequency, so for an ``.ac`` the
    deck's is given as ``actual_x`` with ``actual_x_source: "deck"`` when the
    run's deck names it.
    """
    at = recipe.at
    if at is None:
        raw = await services.load_raw(source, state)
        services.validate_step(raw, step)
        try:
            axis = guarded_axis(raw, step)
        except NoAxisError:
            if raw.descriptor.analysis == "op":
                return await _value_from_operating_point(source, recipe, raw, step, state)
            if not _point_a_step_at_one_frequency(raw):
                raise
            data = await point_value(source, recipe.expr, None, step, state)
            frequency = (
                await asyncio.to_thread(deck_one_ac_frequency, source.netlist)
                if source.netlist is not None and raw.descriptor.analysis == "ac"
                else None
            )
            if frequency is not None:
                data["actual_x"] = frequency
                data["actual_x_source"] = "deck"
            return data
        if len(axis) != 1:
            raise ResultError(
                "value.at is required when the selected run has more than one "
                "sample on its primary axis"
            )
        at = float(np.real(axis[0]))
    return await point_value(source, recipe.expr, spice_text(at), step, state)


async def _value_from_operating_point(
    source: services.AnalysisSource,
    recipe: ValueRecipe,
    raw: DecodedRaw,
    step: int,
    state: SessionState,
) -> MetricValue:
    """A no-axis run's answer for ``recipe.expr``, read off its bias point."""
    op = await operating_point(
        source,
        OperatingPointRecipe(key=recipe.key, metric="operating_point"),
        step,
        state,
        as_bias_point=False,
    )
    flat = operating_point_flat(op)
    # The 'm1.gm' shorthand the guide and read_device_op_points both promise
    # resolves here too, not only against a raw's trace list: an op-point value
    # read through this path is the one case where the params come from the
    # .log and never appear as a trace, so refusing the documented spelling
    # here refuses it everywhere it is the only route.
    xvii, schematic = writes_xvii_names(raw), names_sheet_parts(raw.raw_params, raw.dialect)
    found = find_trace(list(flat), recipe.expr, xvii=xvii, schematic=schematic)
    match = (found, flat[found]) if found is not None else None
    if match is None and services.is_node_pair(recipe.expr):
        # The pair resolves like it does on any raw; both node voltages are
        # then read off this same bias point, as a plain name would be.
        pair = services.resolve_signal(raw, recipe.expr)
        traces = [trace for trace in (pair.plus, pair.minus) if trace is not None]
        if all(trace in flat for trace in traces):
            plus = flat[pair.plus] if pair.plus is not None else 0.0
            minus = flat[pair.minus] if pair.minus is not None else 0.0
            return {
                "signal": pair.name,
                "value": plus - minus,
                "unit": op.get("units", {}).get(traces[0]),
                "warnings": op.get("warnings", []),
            }
    if match is None:
        candidates = ambiguous_candidates(
            list(flat), recipe.expr, xvii=xvii, schematic=schematic
        )
        if candidates:
            raise ResultError(ambiguous_detail(recipe.expr, candidates), show_hint=False)
        present = ", ".join(sorted(flat)[:8])
        if len(flat) > 8:
            present += f", ... ({len(flat)} total)"
        unread = op.get("device_table_unread")
        why = f" {unread['detail']}" if unread is not None else ""
        raise ResultError(
            f"{recipe.expr!r} is not present in this operating-point "
            f"result.{naming_note(raw.header, recipe.expr)} Address a value by the name it "
            "carries (e.g. "
            "'@m1[gm]', 'V(out)') or a device parameter by the device's path "
            "and the parameter ('m1.gm', 'x1.m1.gm' for M1 inside X1). "
            f"Present here: {present}.{why}"
        ) from None
    name, item = match
    data: MetricValue = {
        "signal": name,
        "value": item,
        "unit": op.get("units", {}).get(name),
        "warnings": op.get("warnings", []),
    }
    if name in op["device_op_points"] and "device_op_significant_digits" in op:
        data["device_op_significant_digits"] = op["device_op_significant_digits"]
    return data


async def point_value(
    source: services.AnalysisSource,
    signal: str,
    at: str | None,
    step: int,
    state: SessionState,
) -> MetricValue:
    """The nearest-sample read behind the ``value`` recipe's ``at`` form.

    With ``at`` None it reads the one point an AC plot with no sampled axis
    holds at ``step``, which ``value`` has checked is there.
    """
    target_x = None
    if at is not None:
        try:
            target_x = parse_spice_value(at)
        except ValueError as e:
            raise ResultError(f"Invalid 'at' value: {e}", show_hint=False) from e

        # np.searchsorted treats NaN as greater than everything and returns the
        # last index, which looks like a valid result but isn't.
        if not math.isfinite(target_x):
            raise ResultError(
                f"'at' value must be finite, got {at!r} (parsed as {target_x})", show_hint=False
            )

    raw = await services.load_raw(source, state)
    sig = services.resolve_signal(raw, signal)
    services.validate_step(raw, step)

    if target_x is None:
        result_data = {"trace": sig.name, **sample_to_dict(sig.wave(raw, step)[0])}
    else:
        try:
            result_data = query_point_value(
                raw, sig.name, target_x, step, read_wave=lambda: sig.wave(raw, step)
            )
        except NoAxisError as e:
            raise _no_axis_error(raw) from e
        except Exception as e:
            raise ResultError(f"Failed to query value: {e}") from e

    unit_warnings: list[str] = []
    if is_noise_analysis(raw):
        # .noise traces are amplitude spectral density (V/√Hz, A/√Hz), not the
        # plain V/A the trace's whattype declares — match noise_integral and the
        # raw's own "Noise Spectral Density" plotname. The input-referred trace
        # takes its unit from the deck's .NOISE source, as noise_integral does.
        value_unit, verified = noise_trace_unit(
            raw,
            sig.trace,
            noise_input_source_unit(source.netlist) if is_input_noise(sig.trace) else None,
        )
        if not verified:
            unit_warnings.append(unverified_input_noise_warning(value_unit))
        if value_unit:
            value_unit = f"{value_unit}/√Hz"
    else:
        value_unit = trace_unit(raw, sig.trace)

    data: MetricValue = {"signal": sig.name, **result_data}
    if target_x is not None:
        # The query snaps to the nearest sample; flag when that snap moved the
        # requested point. On a coarse sweep this matters — e.g. a .dc temp
        # sweep snapping 27 → 25 °C silently biases a tempco measurement.
        data["exact_match"] = snap_match(
            float(result_data["requested_x"]), float(result_data["actual_x"])
        )
    if value_unit:
        data["unit"] = value_unit
    warnings = data.setdefault("warnings", [])
    warnings.extend(unit_warnings)
    warnings.extend(
        await signal_log_warnings(
            source,
            sig.name,
            state,
            logs=await _logs_for_raw(source, state, raw),
        )
    )
    return data


async def signal_stats(
    source: services.AnalysisSource,
    recipe: SignalStatsRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Min/max/mean/RMS and window facts for one trace over one window."""
    t_start, t_end = window_bounds(recipe.window)
    raw = await services.load_raw(source, state)
    resolved = services.resolve_signal(raw, recipe.signal)
    signal = resolved.name
    services.validate_step(raw, step)
    analysis = raw.descriptor.analysis
    if raw.descriptor.axis is None:
        # Nothing to take statistics along; the refusal names what reads it,
        # the value recipe for a point a step.
        raise _no_axis_error(raw)
    if not signal_stats_defined(analysis):
        raise ResultError(
            f"signal_stats does not define statistics for {analysis!r}. The waveform "
            "recipe returns this plot's samples, as api.load_raw(...).trace(signal) "
            "does; choose the calculation from those.",
            show_hint=False,
        )
    if not signal_stats_defined(analysis, windowed=t_start is not None or t_end is not None):
        lookup = "the bode_point recipe" if analysis in AC_SHAPED else "the value recipe"
        raise ResultError(
            f"signal_stats reads a {analysis!r} plot whole: its axis is frequency, so it "
            f"takes no window. Drop 'window', look up one frequency with {lookup}, or "
            "read the window's samples with the waveform recipe and the same window.",
            show_hint=False,
        )
    if recipe.quantiles and not is_transient_analysis(raw):
        raise ResultError(
            f"quantiles are weighted by time, so they need a transient run; this one is "
            f"{detect_sim_type(raw)!r}. Drop 'quantiles' for this source.",
            show_hint=False,
        )
    # A failed-but-completed solve makes every stat below garbage; relay it.
    failures = await solve_failures(source, state)

    try:
        wave = resolved.wave(raw, step)
    except Exception as e:
        raise ResultError(f"Failed to read signal {signal!r}: {e}") from e
    if len(wave) == 0:
        raise ResultError(
            f"Signal {signal!r} has no data points at step {step}; cannot compute statistics."
        )
    if len(wave) == 1:
        raise ResultError(
            f"Signal {signal!r} holds one point at step {step}, so its statistics would be "
            "that point. Read it with the value recipe, or api.load_raw(...).value(name).",
            show_hint=False,
        )

    if np.iscomplexobj(wave):
        # Complex samples are read whole, as an AC sweep's are. The analyses
        # signal_stats_defined reads over a window write real samples, so this
        # stops only a raw whose samples its analysis does not account for.
        if t_start is not None or t_end is not None:
            raise ResultError(
                f"Signal {signal!r} holds complex samples, which signal_stats reads "
                "whole; drop 'window', or read the window's samples with the waveform "
                "recipe and the same window.",
                show_hint=False,
            )
        magnitude_db = safe_magnitude_db(wave)
        phase_deg = np.angle(wave, deg=True)
        data: MetricValue = {
            "signal": signal,
            # An AC-shaped analysis (a frequency response analysis too) by its own name.
            "analysis_type": analysis if analysis in AC_SHAPED else "ac",
            "min_db": float(np.min(magnitude_db)),
            "max_db": float(np.max(magnitude_db)),
            "mean_db": float(np.mean(magnitude_db)),
            "min_phase": float(np.min(phase_deg)),
            "max_phase": float(np.max(phase_deg)),
            "point_count": len(wave),
        }
        if failures:
            data["warnings"] = failures
        return data

    axis = guarded_axis(raw, step)
    wave_real = np.asarray(wave)

    # Distinguish DC sweep (axis = sweep variable, e.g. ``temp``)
    # from transient (axis = time). Trapezoidal mean/RMS over a sweep axis
    # is mathematically meaningless; the t_start/t_end labels are misleading
    # too since the units aren't seconds.
    is_dc_sweep = is_dc_analysis(raw)
    is_noise = is_noise_analysis(raw)

    ts = parse_time(t_start, "t_start")
    te = parse_time(t_end, "t_end")
    try:
        t_win, y_win, _ = window_and_clean(
            axis, wave_real, ts, te, allow_descending=is_dc_sweep or is_noise
        )
    except ValueError as e:
        raise ResultError(str(e)) from e

    try:
        core = compute_signal_stats(t_win, y_win)
    except ValueError as e:
        raise ResultError(str(e)) from e

    if is_noise:
        # Noise spectral density (V/√Hz) over a (usually log-spaced) frequency
        # axis. A plain arithmetic mean is dominated by wherever the samples
        # cluster and depends on the sweep span, not the circuit — it is not a
        # meaningful figure of merit, so it is deliberately omitted.
        # min/max is the useful "worst-case noise density" reading.
        stats: dict[str, Any] = {
            "analysis_type": "noise",
            "min": core["min"],
            "max": core["max"],
            "peak_to_peak": core["pk_pk"],
            "point_count": core["num_samples"],
            "freq_start_used": core["t_start"],
            "freq_end_used": core["t_end"],
        }
    elif is_dc_sweep:
        stats = {
            "analysis_type": "dc",
            "min": core["min"],
            "max": core["max"],
            "mean": core["mean"],
            "abs_mean": core["abs_mean"],
            "peak_to_peak": core["pk_pk"],
            "point_count": core["num_samples"],
            "sweep_start_used": core["t_start"],
            "sweep_end_used": core["t_end"],
            "sweep_span": core["duration"],
        }
    else:
        stats = {
            "analysis_type": "transient",
            "min": core["min"],
            "max": core["max"],
            "mean": core["mean"],
            "rms": core["rms"],
            "std": core["std"],
            "abs_mean": core["abs_mean"],
            "peak_to_peak": core["pk_pk"],
            "point_count": core["num_samples"],
            "t_start_used": core["t_start"],
            "t_end_used": core["t_end"],
            "duration": core["duration"],
            "t_at_min": core["t_at_min"],
            "t_at_max": core["t_at_max"],
        }
        if recipe.quantiles:
            # Extra fields beside the sample extremes, never a replacement. A
            # bisection over every sample per level: long enough on a
            # million-point trace to stall every other request if run inline.
            spread = await asyncio.to_thread(
                run_compute, time_weighted_quantiles, t_win, y_win, recipe.quantiles
            )
            stats.update(quantile_row(recipe.quantiles, spread["values"]))

    # Surface a FACT (not a verdict) when the signal never moves across the
    # window. min == max is the tell of a coerced/latched solve (e.g. a
    # self-biased stage stuck at its trivial DC state) that still completes
    # cleanly — the model, not this code, decides whether that is expected.
    observations: list[dict[str, Any]] = []
    if core["min"] == core["max"]:
        observations.append(
            {
                "code": "constant_window",
                "kind": "value",
                "detail": (
                    f"Signal is constant across the analyzed window "
                    f"(min == max == {core['min']:.6g}); peak-to-peak is 0."
                ),
            }
        )

    data = {"signal": signal, **stats}
    if observations:
        data["observations"] = observations
    if failures:
        data["warnings"] = failures
    return data


async def edges(
    source: services.AnalysisSource,
    recipe: EdgesRecipe,
    step: int,
    state: SessionState,
    *,
    edge_index: int = 0,
    low_pct: float = 10.0,
    high_pct: float = 90.0,
) -> MetricValue:
    """Rise/fall time and slew rate of one edge in the window."""
    t_start, t_end = window_bounds(recipe.window)
    axis, wave = await load_real_signal(source, recipe.signal, step, state)
    t, y, _ = apply_window(axis, wave, t_start, t_end)
    levels = recipe.levels
    data = await run_metric(
        source,
        state,
        analyze_edge,
        t,
        y,
        edge=recipe.edge,
        edge_index=edge_index,
        low_pct=low_pct,
        high_pct=high_pct,
        low_level=levels.low if levels else None,
        high_level=levels.high if levels else None,
    )
    data["signal"] = recipe.signal
    return await relay_solve_failures(source, data, state)


async def pulse_response(
    source: services.AnalysisSource,
    signal: str,
    t_start: str | None,
    t_end: str | None,
    step: int,
    state: SessionState,
    *,
    before: float | None = None,
    initial_value: float | None = None,
    final_value: float | None = None,
    event_time: float | None = None,
    band: float | None = None,
    band_pct: float | None = None,
    band_of: BandOf | None = None,
) -> MetricValue:
    """:func:`analyze_pulse_response` over ``signal`` in the window, on the
    samples before ``before`` when it is given."""
    t, y = await _windowed_signal(source, signal, t_start, t_end, step, state, before)
    data = await run_metric(
        source,
        state,
        analyze_pulse_response,
        t,
        y,
        initial_value=initial_value,
        final_value=final_value,
        event_time=event_time,
        band=band,
        band_pct=band_pct,
        band_of=band_of,
    )
    data["signal"] = signal
    return await relay_solve_failures(source, data, state)


async def disturbance_response(
    source: services.AnalysisSource,
    signal: str,
    t_start: str | None,
    t_end: str | None,
    step: int,
    state: SessionState,
    *,
    before: float | None = None,
    event_time: float | None = None,
    band: float | None = None,
    band_pct: float | None = None,
    band_of: BandOf | None = None,
) -> MetricValue:
    """:func:`analyze_disturbance_response` over ``signal`` in the window, on
    the samples before ``before`` when it is given."""
    t, y = await _windowed_signal(source, signal, t_start, t_end, step, state, before)
    data = await run_metric(
        source,
        state,
        analyze_disturbance_response,
        t,
        y,
        event_time=event_time,
        band=band,
        band_pct=band_pct,
        band_of=band_of,
    )
    data["signal"] = signal
    return await relay_solve_failures(source, data, state)


async def _windowed_signal(
    source: services.AnalysisSource,
    signal: str,
    t_start: str | None,
    t_end: str | None,
    step: int,
    state: SessionState,
    before: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    axis, wave = await load_real_signal(source, signal, step, state)
    t, y, _ = apply_window(axis, wave, t_start, t_end)
    if before is not None:
        kept = t < before
        t, y = t[kept], y[kept]
    return t, y


#: An edge of an input is an event when it swings at least this fraction of the
#: input's largest edge in the window, so ripple on a step is not one.
_EVENT_SWING_FRACTION = 0.5
#: An event's time is when its input has moved this fraction of the edge's swing.
_EVENT_MOVED_FRACTION = 0.01
#: Two times this close, as a fraction of the window's span, are one time: far
#: below any simulator's time step, above the rounding of a time read as text.
_SAME_TIME_FRACTION = 1e-9


@dataclass(frozen=True)
class EventReading:
    """Where a transient reading starts and ends.

    ``time`` is the event (``None``: the first sample of the window, a step
    reading with no event), ``source`` where it came from. ``next_time`` is the
    input's next event after it, and ``next_start`` the time its edge starts:
    the reading uses only the samples before ``next_start``."""

    time: float | None
    source: Literal["input", "event_time", "window_start"]
    next_time: float | None = None
    next_start: float | None = None


def _input_events(t: np.ndarray, x: np.ndarray, start: float) -> list[tuple[float, float]]:
    """The events of an input whose edges reach past ``start`` (the window's
    first sample), as ``(time the edge starts, time of the event)``. ``t`` and
    ``x`` run from the record's start, so an edge that began before the window
    is seen whole.

    An edge is a monotonic run of the input. A pause inside it shorter than the
    run on either side (flat samples, or a reversal under 1% of the largest
    run's swing) does not end it. An edge is an event when its swing is at
    least half the largest edge's in the window, each measured by its part
    inside the window. Its time is when it has moved 1% of its swing beyond its
    ripple, the swing of a run of the other sign directly before it and under
    half its swing, so the ripple's own rise at the start of the edge
    does not time it.
    """
    sign = np.sign(np.diff(x))
    breaks = np.flatnonzero(np.diff(sign) != 0) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(sign)]))
    first = int(np.searchsorted(t, start))
    # From a few runs before the one the window opens in: enough for the run
    # before an edge and a pause inside it.
    keep = max(int(np.searchsorted(starts, first, side="right")) - 4, 0)
    segments = [
        [int(s), int(e), int(sign[s])] for s, e in zip(starts[keep:], ends[keep:], strict=True)
    ]

    def swing(run: list[int]) -> float:
        return abs(float(x[run[1]] - x[run[0]]))

    def duration(run: list[int]) -> float:
        return float(t[run[1]] - t[run[0]])

    def in_window(run: list[int]) -> float:
        """The swing of the part of a run inside the window: an edge begun
        before it counts for the window by what it still moves there, so a
        slow tail settling into the window is not an edge of it."""
        if run[2] == 0 or run[1] <= first:
            return 0.0
        return abs(float(x[run[1]] - x[max(run[0], first)]))

    largest = max((in_window(seg) for seg in segments), default=0.0)
    if largest == 0.0:
        return []
    runs: list[list[int]] = []
    for seg in segments:
        if len(runs) >= 2 and seg[2] != 0:
            before, pause = runs[-2], runs[-1]
            if (
                before[2] == seg[2]
                and (pause[2] == 0 or swing(pause) < _EVENT_MOVED_FRACTION * largest)
                and duration(pause) < min(duration(before), duration(seg))
            ):
                runs.pop()
                before[1] = seg[1]
                continue
        runs.append(seg)

    largest = max(in_window(run) for run in runs)
    events: list[tuple[float, float]] = []
    for i, run in enumerate(runs):
        s, e, direction = run
        size = swing(run)
        if in_window(run) < _EVENT_SWING_FRACTION * largest:
            continue
        previous = runs[i - 1] if i else None
        ripple = (
            swing(previous)
            if previous is not None
            and previous[2] == -direction
            and swing(previous) < _EVENT_SWING_FRACTION * size
            else 0.0
        )
        level = min(ripple + _EVENT_MOVED_FRACTION * size, size)
        moved = (x[s : e + 1] - x[s]) * direction
        k = int(np.argmax(moved >= level))
        frac = (level - moved[k - 1]) / (moved[k] - moved[k - 1])
        events.append((float(t[s]), float(t[s + k - 1] + frac * (t[s + k] - t[s + k - 1]))))
    return events


def event_reading(
    t: np.ndarray | None,
    x: np.ndarray | None,
    input_name: str | None,
    event_time: float | None,
    window_start: float | None = None,
) -> EventReading:
    """The event a transient reading counts from, and where the reading ends.

    The one answer to "when is the event": ``event_time`` when given, else the
    first event of the input ``x`` (sampled at ``t``, from the record's start
    to the window's end) whose edge reaches into the window that starts at
    ``window_start`` (``t[0]`` when ``None``). The input's next event after it
    ends the reading. With neither there is no event: the reading counts from
    the window start.
    """
    if x is None or t is None:
        if event_time is None:
            return EventReading(None, "window_start")
        return EventReading(event_time, "event_time")
    start = float(t[0]) if window_start is None else window_start
    events = _input_events(t, x, start)
    if not events:
        raise ResultError(
            f"input {input_name!r} is constant over the window; pass event_time or name "
            "the source that steps"
        )
    if event_time is None:
        first_time = events[0][1]
        if first_time <= start:
            # The edge began before the window and had made its event by the
            # window's first sample.
            raise ResultError(str(event_at_window_start(start, first_time)))
        reading = EventReading(first_time, "input")
    else:
        try:
            reading = EventReading(checked_event(t[t >= start], event_time), "event_time")
        except ValueError as e:
            raise ResultError(str(e)) from e
    assert reading.time is not None
    after = reading.time + _SAME_TIME_FRACTION * float(t[-1] - start)
    for edge_start, time in events:
        if edge_start > after:
            return replace(reading, next_time=time, next_start=edge_start)
    return reading


async def transient_response(
    source: services.AnalysisSource,
    recipe: TransientResponseRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Step-settling or disturbance metrics off a transient trace, read from
    the event :func:`event_reading` finds."""
    t_start, t_end = window_bounds(recipe.window)
    event_time = parse_time(spice_text(recipe.event_time), "event_time")
    t_in = x_in = window_start = None
    if recipe.input:
        in_axis, in_wave = await load_real_signal(source, recipe.input, step, state)
        window_start = float(apply_window(in_axis, in_wave, t_start, t_end)[0][0])
        # The input from the record's start, so an edge begun before the
        # window is seen whole.
        t_in, x_in, _ = apply_window(in_axis, in_wave, None, t_end)
    reading = await asyncio.to_thread(
        event_reading, t_in, x_in, recipe.input, event_time, window_start
    )
    common: dict[str, Any] = {
        "before": reading.next_start,
        "event_time": reading.time,
        "band": recipe.band,
        "band_pct": recipe.band_pct,
        "band_of": recipe.band_of,
    }
    if recipe.mode == "step":
        data = await pulse_response(source, recipe.signal, t_start, t_end, step, state, **common)
    else:
        data = await disturbance_response(
            source, recipe.signal, t_start, t_end, step, state, **common
        )
    data["event_from"] = reading.source
    if reading.next_time is not None:
        data["next_event_time"] = reading.next_time
        data.setdefault("warnings", []).append(
            f"The input {recipe.input!r} has its next event at {reading.next_time:.12g} s, so the "
            "reading ends where that edge starts. To read that event, pass "
            f"event_time={reading.next_time:.12g} or a window that starts after this one's edge."
        )
    return data


async def timing(
    source: services.AnalysisSource,
    recipe: TimingRecipe,
    step: int,
    state: SessionState,
    *,
    threshold_pct: float = 50.0,
) -> MetricValue:
    """Signed delay between threshold crossings of two transient traces."""
    t_start, t_end = window_bounds(recipe.window)
    raw = await services.load_raw(source, state)
    reject_non_transient(raw)
    signal_a = services.resolve_signal(raw, recipe.from_.signal)
    signal_b = services.resolve_signal(raw, recipe.to.signal)
    services.validate_step(raw, step)

    axis = guarded_axis(raw, step)
    ya_full = signal_a.wave(raw, step)
    yb_full = signal_b.wave(raw, step)
    if np.iscomplexobj(ya_full) or np.iscomplexobj(yb_full):
        raise ResultError(
            "Signals contain complex values; this tool requires real-valued transient data."
        )

    ts = parse_time(t_start, "t_start")
    te = parse_time(t_end, "t_end")
    try:
        t_a_arr, ya, _ = window_and_clean(axis, ya_full, ts, te)
        t_b_arr, yb, _ = window_and_clean(axis, yb_full, ts, te)
    except ValueError as e:
        raise ResultError(str(e)) from e

    # Both windows come from the same axis; indices match, but re-confirm
    # defensively against downstream shape drift.
    if len(t_a_arr) != len(t_b_arr):
        raise ResultError(
            "Internal error: windowed axes have different lengths for the two signals"
        )

    data = await run_metric(
        source,
        state,
        analyze_timing_between,
        t_a_arr,
        ya,
        yb,
        threshold_a=recipe.from_.level,
        threshold_b=recipe.to.level,
        threshold_pct=threshold_pct,
        direction_a=recipe.from_.edge,
        direction_b=recipe.to.edge,
        nth=recipe.nth,
    )
    data["signal_a"] = recipe.from_.signal
    data["signal_b"] = recipe.to.signal
    return await relay_solve_failures(source, data, state)


async def periodic(
    source: services.AnalysisSource,
    recipe: PeriodicRecipe,
    step: int,
    state: SessionState,
    *,
    threshold: float | None = None,
    min_periods: int = 2,
) -> MetricValue:
    """Period, frequency, duty cycle and jitter of a repetitive trace."""
    t_start, t_end = window_bounds(recipe.window)
    axis, wave = await load_real_signal(source, recipe.signal, step, state)
    t, y, _ = apply_window(axis, wave, t_start, t_end)
    data = await run_metric(
        source,
        state,
        analyze_periodic,
        t,
        y,
        threshold=threshold,
        min_periods=min_periods,
    )
    data["signal"] = recipe.signal
    return await relay_solve_failures(source, data, state)


async def time_steps(
    source: services.AnalysisSource,
    recipe: TimeStepsRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """The steps between a transient's stored points over one window: how many
    points, the smallest step and where it starts, the largest and the median,
    and with ``threshold_s`` how many are shorter and where the first and last
    start. Two points at one time are counted apart (``zero_steps``), never as
    a step. Which of the solver's points the file holds is
    ``services.stored_time_points``' answer, and an answer other than every
    accepted point is a ``coverage`` observation on the row."""
    raw = await services.load_raw(source, state)
    reject_non_transient(raw)
    services.validate_step(raw, step)
    axis = guarded_axis(raw, step)
    t_start, t_end = window_bounds(recipe.window)
    lo, hi = window_indices(
        axis, parse_time(t_start, "window.start"), parse_time(t_end, "window.end")
    )
    times = axis[lo:hi]
    if not np.all(np.isfinite(times)):
        raise ResultError(
            "time_steps found a stored time that is not a finite number in this run; read it "
            "with the waveform recipe to see its time axis.",
            show_hint=False,
        )
    if times.size < 2:
        raise ResultError(
            f"time_steps needs two stored points in the window to take a step between; "
            f"it holds {times.size}. Widen the window or drop it.",
            show_hint=False,
        )
    steps = np.diff(times)
    if np.any(steps < 0):
        raise ResultError(
            "time_steps found stored times that go backwards within one step of this run; "
            "read it with the waveform recipe to see its time axis.",
            show_hint=False,
        )
    moving = steps > 0
    data: dict[str, Any] = {
        "points": int(times.size),
        "zero_steps": int(np.count_nonzero(~moving)),
        "t_start": float(times[0]),
        "t_end": float(times[-1]),
    }
    if np.any(moving):
        nonzero = steps[moving]
        smallest = int(np.flatnonzero(moving)[int(np.argmin(nonzero))])
        data.update(
            min_step=float(steps[smallest]),
            min_step_at=float(times[smallest]),
            max_step=float(nonzero.max()),
            median_step=float(np.median(nonzero)),
        )
    if recipe.threshold_s is not None:
        threshold = parse_time(spice_text(recipe.threshold_s), "threshold_s")
        if threshold is None or not threshold > 0:
            raise ResultError("threshold_s must be a positive time in seconds.", show_hint=False)
        below = np.flatnonzero(moving & (steps < threshold))
        data["threshold_s"] = threshold
        data["steps_below"] = int(below.size)
        if below.size:
            data["first_below_at"] = float(times[below[0]])
            data["last_below_at"] = float(times[below[-1]])
    stored = await asyncio.to_thread(services.stored_time_points, source, raw)
    data["stored"] = stored.stored
    if stored.why is not None:
        data["observations"] = [
            {"code": "time_steps_coverage", "kind": "coverage", "detail": stored.why}
        ]
    return await relay_solve_failures(source, data, state)


async def thd(
    source: services.AnalysisSource,
    recipe: ThdRecipe,
    step: int,
    state: SessionState,
    *,
    window: Literal["coherent", "hann"] = "coherent",
) -> MetricValue:
    """Total harmonic distortion of a transient trace over its window."""
    t_start, t_end = window_bounds(recipe.window)
    axis, wave = await load_real_signal(source, recipe.signal, step, state)
    t, y, _ = apply_window(axis, wave, t_start, t_end)
    f0 = parse_time(spice_text(recipe.fundamental_hz), "fundamental")
    # Held here as well as in analyze_thd, so the note names the recipe's argument.
    harmonics, held = held_to_cap("harmonics", recipe.harmonics, THD_HARMONICS_CAP)
    data = await run_metric(
        source,
        state,
        analyze_thd,
        t,
        y,
        fundamental=f0,
        n_harmonics=harmonics,
        window=window,
    )
    if held is not None:
        # A record's warnings become its recipe's, as the waveform recipe's cap does.
        data["warnings"] = [held, *data.get("warnings", [])]
    data["signal"] = recipe.signal
    await _label_unit(source, recipe.signal, data, state)
    return await relay_solve_failures(source, data, state)


async def tone_frequency(
    source: services.AnalysisSource,
    recipe: ToneRecipe,
    step: int,
    state: SessionState,
) -> float:
    """The frequency a ``tone`` recipe reads at one step of one run, in Hz.

    ``frequency_hz`` is the same for every run. ``frequency_param`` names a
    parameter whose value at this step of this run is the frequency: the
    step's value in a stepped deck, which is the value the run had there,
    else the case's assignment. A run that has neither is refused.
    """
    if recipe.frequency_param is None:
        assert recipe.frequency_hz is not None
        return parse_freq(recipe.frequency_hz, "frequency_hz")
    wanted = fold_name(recipe.frequency_param)
    raw = await services.load_raw(source, state)
    steps = raw.descriptor.steps
    stepped = dict(steps[step].parameters) if step < len(steps) else {}
    assignments = dict((source.identity or {}).get("assignments") or {})
    for where, values in ((f"step {step}", stepped), ("the case's assignments", assignments)):
        for name, value in values.items():
            if fold_name(str(name)) == wanted:
                return parse_freq(value, f"frequency_param {name!r} ({where})")
    raise ResultError(
        f"frequency_param {recipe.frequency_param!r}: this run neither steps nor assigns "
        f"it (stepped: {', '.join(map(str, stepped)) or 'none'}; assigned: "
        f"{', '.join(map(str, assignments)) or 'none'}). Name a parameter the run steps "
        "or its case assigns, or give the frequency as frequency_hz.",
        show_hint=False,
    )


#: Below this share of its peak, a ratio's denominator carries little of the
#: frequency read, and the reply says so.
_SMALL_DENOMINATOR = 1e-3


def _tone_phasor(value: Mapping[str, Any]) -> complex:
    """A tone as the complex amplitude of ``amplitude*sin(2*pi*f*t + phase)``:
    ``sin_component + j*cos_component``."""
    return complex(value["sin_component"], value["cos_component"])


async def tone(
    source: services.AnalysisSource,
    recipe: ToneRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Amplitude and phase of one frequency over the window's whole periods.

    A ratio (``A/B``, ``1/A``, read by :func:`signal_expression`) is the phasor of
    ``A`` divided by that of ``B``, both taken over the same whole periods of
    the same samples: the gain and phase shift from ``B`` to ``A`` at that
    frequency, with no ``dc``.
    """
    expression = signal_expression(recipe.signal)
    frequency = await tone_frequency(source, recipe, step, state)
    t_start, t_end = window_bounds(recipe.window)

    async def one(signal: str) -> tuple[MetricValue, float]:
        axis, wave = await load_real_signal(source, signal, step, state)
        t, y, _ = apply_window(axis, wave, t_start, t_end)
        found = await run_metric(source, state, analyze_tone, t, y, frequency)
        return found, float(np.max(np.abs(y))) if y.size else 0.0

    if expression.denominator is None:
        assert expression.numerator is not None
        data, _ = await one(expression.numerator)
        if expression.negated:
            for key in ("sin_component", "cos_component", "dc"):
                data[key] = -data[key]
            data["phase_deg"] = _wrapped_degrees(data["phase_deg"] + 180.0)
        data["signal"] = recipe.signal
        await _label_unit(source, expression.numerator, data, state)
        return await relay_solve_failures(source, data, state)

    den, den_peak = await one(expression.denominator)
    den_phasor = _tone_phasor(den)
    if abs(den_phasor) <= 1e-9 * den_peak:
        raw = await services.load_raw(source, state)
        raise _singular_ratio(
            expression,
            services.resolve_signal(raw, expression.denominator).name,
            f"at {frequency:g} Hz (the denominator's amplitude there is "
            f"{abs(den_phasor):.3g} against a peak of {den_peak:.3g})",
        )
    num = None if expression.numerator is None else (await one(expression.numerator))[0]
    ratio = (1.0 if num is None else _tone_phasor(num)) / den_phasor
    if expression.negated:
        ratio = -ratio
    warnings = [
        f"{name}: {warning}"
        for name, found in ((expression.numerator, num), (expression.denominator, den))
        if found is not None
        for warning in found.get("warnings", [])
    ]
    if abs(den_phasor) < _SMALL_DENOMINATOR * den_peak:
        warnings.append(
            f"The denominator {expression.denominator} has an amplitude of "
            f"{abs(den_phasor):.3g} at {frequency:g} Hz, {abs(den_phasor) / den_peak:.2g} of "
            "its peak: little of it is at that frequency, so the ratio is that of a small "
            "component and solver noise in it is magnified. Check that the run injects "
            "this frequency into it."
        )
    data = {
        "frequency_hz": den["frequency_hz"],
        "amplitude": abs(ratio),
        "phase_deg": _wrapped_degrees(math.degrees(cmath.phase(ratio))),
        "sin_component": ratio.real,
        "cos_component": ratio.imag,
        "t_start": den["t_start"],
        "t_end": den["t_end"],
        "n_cycles": den["n_cycles"],
        "warnings": warnings,
        "signal": recipe.signal,
    }
    unit = await _ratio_unit(source, expression, state)
    if unit:
        data["unit"] = unit
    return await relay_solve_failures(source, data, state)


def _wrapped_degrees(degrees: float) -> float:
    """An angle in (-180, 180], as ``analyze_tone`` gives a phase."""
    wrapped = math.fmod(degrees + 180.0, 360.0)
    wrapped = wrapped + 360.0 if wrapped <= 0.0 else wrapped
    return wrapped - 180.0


async def _ratio_unit(
    source: services.AnalysisSource, expression: SignalExpression, state: SessionState
) -> str | None:
    """The unit of a ratio of two signals: none when both share one or either
    is not known, else ``num/den`` (``1/den`` for a reciprocal)."""
    units = []
    for operand in (expression.numerator, expression.denominator):
        found: MetricValue = {}
        if operand is not None:
            await _label_unit(source, operand, found, state)
        units.append(found.get("unit"))
    numerator_unit, denominator_unit = units
    if denominator_unit is None or (expression.numerator is not None and numerator_unit is None):
        return None  # an operand's unit is not known, so neither is the ratio's
    if numerator_unit == denominator_unit:
        return None
    return f"{numerator_unit or '1'}/{denominator_unit}"


async def _label_unit(
    source: services.AnalysisSource, signal: str, data: MetricValue, state: SessionState
) -> None:
    """The signal's native unit, which a spectral metric's amplitudes are in.
    A differential signal takes its unit from its resolved voltage trace."""
    raw = await services.load_raw(source, state)
    resolved = services.resolve_signal(raw, signal)
    unit = trace_unit(raw, resolved.trace)
    if unit:
        data["unit"] = unit


async def filter_metrics(
    source: services.AnalysisSource,
    signal: str,
    step: int,
    state: SessionState,
    *,
    ref_db: float = HALF_POWER_DB,
    flatness_db: float = 1.0,
    passband_range: list[str] | None = None,
    stopband_range: list[str] | None = None,
) -> MetricValue:
    freqs, h = await load_ac_signal(source, signal, step, state)
    data = run_compute(
        compute_filter_metrics,
        freqs,
        h,
        ref_db=ref_db,
        flatness_db=flatness_db,
        passband_range=parse_freq_pair(passband_range, "passband_range"),
        stopband_range=parse_freq_pair(stopband_range, "stopband_range"),
    )
    data["signal"] = signal
    return data


async def gain_at(
    source: services.AnalysisSource,
    signal: str,
    frequencies: list[str],
    step: int,
    state: SessionState,
    *,
    include_unwrapped_phase: bool = False,
) -> MetricValue:
    if not frequencies:
        raise ResultError("frequencies list is empty")
    if len(frequencies) > 1000:
        raise ResultError(f"Too many frequencies ({len(frequencies)}); cap is 1000")
    freqs_q = [parse_freq(f, "frequency") for f in frequencies]
    freqs, h = await load_ac_signal(source, signal, step, state)
    points, warnings = run_compute(
        gain_at_frequencies,
        freqs,
        h,
        freqs_q,
        include_unwrapped_phase=include_unwrapped_phase,
    )
    return {"signal": signal, "points": points, "warnings": warnings}


async def find_crossing(
    source: services.AnalysisSource,
    signal: str,
    quantity: Quantity,
    level: float,
    step: int,
    state: SessionState,
    *,
    direction: SearchDirection = "any",
    f_start: str | None = None,
    f_end: str | None = None,
    max_results: int = 10,
    min_separation_decades: float = 0.0,
) -> MetricValue:
    freqs, h = await load_ac_signal(source, signal, step, state)
    if max_results < 1 or max_results > 1000:
        raise ResultError(f"max_results must be in [1, 1000], got {max_results}")
    try:
        crossings, warnings = find_crossings_any_quantity(
            freqs,
            h,
            quantity=quantity,
            level=level,
            direction=direction,
            f_start=parse_freq(f_start, "f_start") if f_start else None,
            f_end=parse_freq(f_end, "f_end") if f_end else None,
            max_results=max_results,
            min_separation_decades=min_separation_decades,
        )
    except ValueError as e:
        raise ResultError(str(e)) from e
    return {
        "signal": signal,
        "quantity": quantity,
        "level": level,
        "direction": direction,
        "crossings": crossings,
        "warnings": warnings,
    }


async def roll_off(
    source: services.AnalysisSource,
    signal: str,
    f_low: str,
    f_high: str,
    step: int,
    state: SessionState,
) -> MetricValue:
    f_lo = parse_freq(f_low, "f_low")
    f_hi = parse_freq(f_high, "f_high")
    freqs, h = await load_ac_signal(source, signal, step, state)
    data = run_compute(compute_roll_off, freqs, h, f_low=f_lo, f_high=f_hi)
    data["signal"] = signal
    return data


async def _bode(
    source: services.AnalysisSource,
    state: SessionState,
    compute: Coroutine[Any, Any, MetricValue],
) -> MetricValue:
    """Run one bode-mode read, enriching a failure with any solve failure and
    relaying a run-level one into the value's warnings."""
    try:
        data = await compute
    except ResultError as e:
        await reraise_with_solve_failure(e, source, state)
    return await relay_solve_failures(source, data, state)


async def bode_filter(
    source: services.AnalysisSource,
    recipe: BodeFilterRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Passband, cutoffs, rejection and roll-off of an AC magnitude response."""
    return await _bode(source, state, filter_metrics(source, recipe.signal, step, state))


async def bode_point(
    source: services.AnalysisSource,
    recipe: BodePointRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Gain and phase at one frequency of an AC response."""
    return await _bode(
        source,
        state,
        gain_at(source, recipe.signal, [format_spice_value(recipe.at_hz)], step, state),
    )


async def bode_crossing(
    source: services.AnalysisSource,
    recipe: BodeCrossingRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Every frequency where an AC response crosses a magnitude or phase level.

    With ``ref_hz``, ``level_db`` is measured from the gain at that frequency,
    read as ``bode_point`` reads one (``gain_at_frequencies``); the reply's
    ``level`` is then the absolute level crossed, and ``reference`` says what
    it was measured from.
    """
    quantity: Quantity = "phase_deg" if recipe.level_deg is not None else "magnitude_db"
    level = recipe.level_deg if recipe.level_deg is not None else recipe.level_db
    assert level is not None

    async def crossing() -> MetricValue:
        if recipe.ref_hz is None:
            return await find_crossing(source, recipe.signal, quantity, level, step, state)
        ref_hz = parse_freq(format_spice_value(recipe.ref_hz), "ref_hz")
        freqs, h = await load_ac_signal(source, recipe.signal, step, state)
        if not freqs[0] <= ref_hz <= freqs[-1]:
            raise ResultError(
                f"ref_hz {ref_hz:g} Hz is outside the sweep [{freqs[0]:g}, {freqs[-1]:g}] "
                "Hz, so there is no gain there to measure level_db from. Give a frequency "
                "the .ac sweep covers."
            )
        (point,), _ = gain_at_frequencies(freqs, h, [ref_hz])
        found = await find_crossing(
            source, recipe.signal, quantity, point["magnitude_db"] + level, step, state
        )
        reference = {
            "frequency_hz": ref_hz,
            "magnitude_db": point["magnitude_db"],
            "level_db": level,
        }
        return {**found, "reference": reference}

    return await _bode(source, state, crossing())


async def bode_slope(
    source: services.AnalysisSource,
    recipe: BodeSlopeRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Magnitude slope in dB/decade between two frequencies."""
    return await _bode(
        source,
        state,
        roll_off(
            source,
            recipe.signal,
            format_spice_value(recipe.from_hz),
            format_spice_value(recipe.to_hz),
            step,
            state,
        ),
    )


async def stability(
    source: services.AnalysisSource,
    recipe: StabilityRecipe,
    step: int,
    state: SessionState,
    *,
    min_separation_decades: float = 0.1,
) -> MetricValue:
    """Loop-gain margins: unity-gain crossovers, phase margin, gain margin.

    On a frequency response analysis's results, the margin is checked against
    the one LTspice printed for the same analyzer (:func:`_fra_margin_check`).
    """
    freqs, h = await load_ac_signal(source, recipe.signal, step, state)
    data = await run_metric(
        source,
        state,
        compute_stability_metrics,
        freqs,
        h,
        min_separation_decades=min_separation_decades,
    )
    data["signal"] = recipe.signal
    raw = await services.load_raw(source, state)
    if raw.descriptor.analysis == "fra":
        check = await _fra_margin_check(
            source,
            signal_expression(recipe.signal),
            data,
            (freqs, h),
            step,
            state,
            min_separation_decades=min_separation_decades,
        )
        if check is not None:
            data.setdefault("observations", []).append(check)
    return await relay_solve_failures(source, data, state)


#: An analyzer's gain trace in a frequency response analysis's results:
#: ``gain_1`` for the analyzer ``@1`` (the recorded raw/fra).
_FRA_GAIN_TRACE = re.compile(r"gain_(?P<analyzer>\S+)", re.IGNORECASE)


async def printed_fra_margin(
    source: services.AnalysisSource, analyzer: str | None, step: int, state: SessionState
) -> tuple[dict[str, Any] | None, str]:
    """The crossover and phase margin LTspice printed for ``analyzer`` (``@1``)
    at ``step`` of a frequency response analysis, with the last printed digit
    of each (``log_parser.printed_fra_margins``), or None and why there is
    none. ``analyzer`` None takes the run's one analyzer, if it has only one.
    A margin LTspice prints as inf (an analyzer facing away from the loop's
    driving output) is not read, so it counts as none.
    """
    try:
        logs = await services.load_logs(source, state)
        printed = logs.value("fra_margins") or []
    except LTSpiceMCPError as e:
        return None, f"its log could not be read: {e}"
    if "log" in logs.captured.absent:
        return None, "there is no log beside the results"
    analyzers = {entry["analyzer"].lower() for entry in printed}
    if analyzer is None:
        if len(analyzers) != 1:
            return None, "the signal names no analyzer's gain_N"
        (wanted,) = analyzers
    else:
        wanted = analyzer.lower()
    for entry in printed:
        if entry["analyzer"].lower() == wanted and entry["step"] == step:
            return entry, ""
    if wanted in analyzers:
        return None, f"its log holds no finite margin printed for step {step}"
    return None, f"its log holds no finite margin printed for analyzer {analyzer or wanted}"


def _agrees(stability: Mapping[str, Any], printed: Mapping[str, Any]) -> tuple[Any, Any, bool]:
    """The recipe's crossover and phase margin nearest the printed crossover,
    and whether both are within half a printed digit of LTspice's. The margins
    are compared as angles, so one printed a turn away from the recipe's still
    agrees."""
    margins = stability.get("phase_margins") or []
    if not margins:
        return None, None, False
    target = printed["crossover_hz"]
    nearest = min(margins, key=lambda margin: abs(margin["frequency_hz"] - target))
    crossover, margin = nearest["frequency_hz"], nearest["margin_deg"]
    # Half a digit is the rounding; the 1% beyond it absorbs the binary
    # representation of a decimal that sits on the boundary.
    agrees = (
        abs(crossover - target) <= 0.505 * printed["crossover_digit_hz"]
        and abs(math.remainder(margin - printed["phase_margin_deg"], 360.0))
        <= 0.505 * printed["phase_margin_digit_deg"]
    )
    return crossover, margin, agrees


def _agreeing_forms(
    expression: SignalExpression,
    response: tuple[np.ndarray, np.ndarray],
    printed: Mapping[str, Any],
    min_separation_decades: float,
) -> list[str]:
    """The other three forms of ``expression`` (its negative, reciprocal and
    negative reciprocal), computed from the response already read, whose
    margin agrees with the printed one."""
    freqs, h = response
    agreeing = []
    for form, transform in zip(
        expression.forms()[1:], (lambda x: -x, lambda x: 1 / x, lambda x: -1 / x), strict=True
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            other = transform(h)
        if not np.all(np.isfinite(other)):
            continue
        try:
            other_data = compute_stability_metrics(
                freqs, other, min_separation_decades=min_separation_decades
            )
        except (ValueError, ResultError):
            continue
        if _agrees(other_data, printed)[2]:
            agreeing.append(form.text)
    return agreeing


async def _fra_margin_check(
    source: services.AnalysisSource,
    expression: SignalExpression,
    data: MetricValue,
    response: tuple[np.ndarray, np.ndarray],
    step: int,
    state: SessionState,
    *,
    min_separation_decades: float,
) -> dict[str, Any] | None:
    """Whether ``stability`` read the quantity whose margin LTspice printed.

    ``gain_N`` is the voltage at the analyzer's first node over the one at
    its second (raw/fra and raw/fra_reversed), so which of its forms is the
    loop gain the recipe takes depends on which way the analyzer faces:
    ``-gain_N`` placed from the loop's driving output, ``-1/gain_N`` the other
    way, where LTspice prints the margin as inf. LTspice prints its own
    crossover and phase margin in the log; a recipe margin that differs from
    it beyond the printed digits is of another quantity, and the observation
    says so, gives both and names the forms whose margin agrees. None when the
    margins agree.
    """
    analyzers = {
        f"@{match['analyzer']}"
        for operand in expression.operands
        if (match := _FRA_GAIN_TRACE.fullmatch(operand)) is not None
    }
    analyzer = next(iter(analyzers)) if len(analyzers) == 1 else None
    printed, why = await printed_fra_margin(source, analyzer, step, state)
    if printed is None:
        return {
            "code": "fra_margin_not_checked",
            "kind": "coverage",
            "detail": (
                f"Not checked against LTspice: {why}, so whether {expression.text} is "
                "the quantity whose margin LTspice prints is not checked. gain_N is the "
                "voltage at the analyzer's first node over the one at its second: placed "
                "from the loop's driving output, -gain_N is the loop gain and LTspice "
                "prints its margin; facing the other way, -1/gain_N is the loop gain and "
                "LTspice prints the crossover and phase margin as inf."
            ),
        }
    crossover, margin, agrees = _agrees(data, printed)
    if agrees:
        return None
    agreeing = await asyncio.to_thread(
        _agreeing_forms, expression, response, printed, min_separation_decades
    )
    shown = {key: printed[key] for key in ("analyzer", "crossover_hz", "phase_margin_deg")}
    said = (
        f"LTspice printed a crossover of {printed['crossover_hz']:g} Hz and a phase margin "
        f"of {printed['phase_margin_deg']:g}° for {printed['analyzer']}"
    )
    got = (
        "no unity-gain crossover"
        if crossover is None
        else f"a crossover of {crossover:.6g} Hz and a phase margin of {margin:.6g}°"
    )
    others = [form.text for form in expression.forms()[1:]]
    try_next = (
        f"{' and '.join(agreeing)} gives LTspice's margin; read stability on it."
        if agreeing
        else f"None of {', '.join(others)} gives it either."
    )
    return {
        "code": "fra_margin_differs",
        "kind": "reconciliation",
        "detail": (
            f"stability on {expression.text} gives {got}, but {said}. They differ beyond "
            f"the printed digits, so {expression.text} is not the quantity whose margin "
            f"LTspice printed. {try_next} gain_N is the voltage at the analyzer's first "
            "node over the one at its second, so placed from the loop's driving output "
            "-gain_N is the loop gain whose margin LTspice prints."
        ),
        "evidence": {
            "found": {"crossover_hz": crossover, "phase_margin_deg": margin},
            "printed": shown,
            "agreeing_forms": agreeing,
        },
    }


async def ac_structure(
    source: services.AnalysisSource,
    recipe: AcStructureRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Pole/zero structure read off an AC response: order, corners, excess phase."""
    freqs, h = await load_ac_signal(source, recipe.signal, step, state)
    data = await run_metric(source, state, analyze_ac_structure, freqs, h)
    data["signal"] = recipe.signal
    data.setdefault("observations", []).extend(
        relay_observations({"errors": await solve_failures(source, state)})
    )
    return data


async def resonance(
    source: services.AnalysisSource,
    recipe: ResonanceRecipe,
    step: int,
    state: SessionState,
    *,
    min_prominence_db: float = 3.0,
    min_separation_decades: float = 0.2,
    max_peaks: int = 20,
) -> MetricValue:
    """Resonant peaks of an AC magnitude response, with Q and -3 dB bandwidth."""
    if max_peaks < 1 or max_peaks > 1000:
        raise ResultError(f"max_peaks must be in [1, 1000], got {max_peaks}")
    freqs, h = await load_ac_signal(source, recipe.signal, step, state)
    data = await run_metric(
        source,
        state,
        compute_resonances,
        freqs,
        h,
        min_prominence_db=min_prominence_db,
        min_separation_decades=min_separation_decades,
        max_peaks=max_peaks,
    )
    data["signal"] = recipe.signal
    return await relay_solve_failures(source, data, state)


async def return_loss(
    source: services.AnalysisSource,
    recipe: ReturnLossRecipe,
    step: int,
    state: SessionState,
    *,
    at: str | None = None,
) -> MetricValue:
    """Return loss, VSWR and Γ from an AC input-impedance trace."""
    freqs, h = await load_ac_signal(source, recipe.signal, step, state)
    data = await run_metric(
        source,
        state,
        compute_return_loss,
        freqs,
        h,
        z0=recipe.z0,
        at_hz=parse_freq(at, "at") if at else None,
    )
    data["signal"] = recipe.signal
    data["z0_ohm"] = recipe.z0
    return await relay_solve_failures(source, data, state)


async def noise_integral(
    source: services.AnalysisSource,
    recipe: NoiseIntegralRecipe,
    step: int,
    state: SessionState,
) -> MetricValue:
    """Total RMS noise integrated over a band of a .noise spectral density."""
    raw = await services.load_raw(source, state)
    if not is_noise_analysis(raw):
        raise ResultError(
            f"noise_integral needs a .noise result; got {detect_sim_type(raw)!r}. Run a noise "
            "analysis (LTspice .noise / ngspice noise) first.",
            show_hint=False,
        )
    services.validate_step(raw, step)
    density_signal = services.resolve_signal(raw, recipe.signal or "onoise")
    signal = density_signal.name
    freqs = guarded_axis(raw, step)
    density = density_signal.wave(raw, step)
    data = await run_metric(
        source,
        state,
        integrate_noise,
        freqs,
        density,
        parse_time(spice_text(recipe.from_hz), "f_start"),
        parse_time(spice_text(recipe.to_hz), "f_end"),
    )

    unit, verified = noise_trace_unit(
        raw,
        signal,
        noise_input_source_unit(source.netlist) if is_input_noise(signal) else None,
    )
    if not verified:
        data.setdefault("warnings", []).append(unverified_input_noise_warning(unit))
    data["signal"] = signal
    data["unit"] = unit or ""
    data["density_unit"] = f"{unit}/√Hz" if unit else "amplitude/√Hz"
    return await relay_solve_failures(source, data, state)


async def operating_point(
    source: services.AnalysisSource,
    recipe: OperatingPointRecipe,
    step: int,
    state: SessionState,
    *,
    at: str | None = None,
    as_bias_point: bool = True,
) -> MetricValue:
    """DC bias point: node voltages, branch currents, per-device small-signal params.

    ``as_bias_point`` is what the caller is claiming, not what it is reading.
    The ``value`` recipe reaches this function to read one named scalar off a
    run with no axis and asserts nothing about what that scalar means, so it
    opts out of the plot-type guard below; every caller that presents the
    result as a bias point keeps it.
    """
    raw = await services.load_raw(source, state)

    sim_type = detect_sim_type(raw)
    # ``extract_operating_point`` reads ``wave[step]`` for every trace. That's
    # the DC bias point only for ``.OP`` (and ``.DC`` — point 0 is the
    # sweep's starting bias). For AC/Noise it's the magnitude at the first
    # frequency point — the "voltages" returned would be AC magnitudes
    # (e.g. ``V(in)=1`` from an ``AC 1`` source). For Transient it's t=0
    # which may include initial conditions, not the converged op-point.
    if is_ac_analysis(raw) or is_noise_analysis(raw):
        raise ResultError(
            f"Cannot extract DC operating point from {sim_type!r}: the first "
            "point in an AC/Noise raw is the magnitude at the lowest frequency, "
            "not the bias. Run a separate ``.OP`` analysis to capture the bias "
            "point, or read it from the simulation .log."
        )
    if is_transient_analysis(raw):
        raise ResultError(
            f"Cannot extract DC operating point from {sim_type!r}: the first "
            "transient point is at t=0 and reflects initial conditions, not "
            "the converged DC bias. Run a separate ``.OP`` analysis."
        )

    # Everything past here is treated as carrying a bias point, so name the
    # plot types that do rather than the ones that do not. ngspice alone adds
    # Transfer Function, Pole-Zero Analysis, Sensitivity Analysis and two
    # DISTORTION plots; each used to be answered with a bias point assembled
    # from whatever its traces happened to be named, so a pole in rad/s came
    # back as a node voltage and point 0 of a 251-point distortion sweep came
    # back as the bias.
    is_dc = is_dc_analysis(raw)
    if as_bias_point and not (is_operating_point(raw) or is_dc):
        hint = (
            f"Read native quantities with {RESULTS_TABLE_CALL}."
            if raw.descriptor.axis is None
            else "Read sampled traces with the value recipe."
        )
        raise ResultError(
            f"Cannot extract a DC operating point from {sim_type!r}: that "
            f"analysis does not solve for one. {hint}"
        )

    services.validate_step(raw, step)
    op_step_count = get_step_count(raw)

    # For a .dc sweep, at=<value> reads the full bias snapshot at a chosen sweep
    # point (nearest) instead of the sweep's first point.
    point_index = 0
    sweep_value: float | None = None
    if at is not None:
        try:
            at_value = parse_spice_value(at)
        except Exception as e:
            raise ResultError(f"Invalid 'at' value {at!r}: {e}", show_hint=False) from e
        axis = guarded_axis(raw, step)
        if axis.size > 1:
            point_index = nearest_index(axis, at_value)
            sweep_value = float(axis[point_index])

    try:
        op_data: dict[str, Any] = dict(
            extract_operating_point(raw, step=step, point_index=point_index)
        )
    except Exception as e:
        raise ResultError(f"Failed to extract operating point: {e}") from e

    op_data["step"] = step
    op_data["step_count"] = op_step_count
    # Always present so a clean run reads as "no warnings", not a missing key.
    op_data["warnings"] = []

    # LTspice exposes per-device small-signal params (gm/gds/vth/vdsat/caps) in
    # the .log under '.options logopinfo', not as @dev[param] raw traces the way
    # ngspice does. Fold the log block into device_op_points — keyed in the same
    # @dev[param] form — so they read back by name (m1.gm) on either simulator.
    # ngspice logs never carry the block, so skip the read entirely there.
    # Dialect resolved per raw: a per-run simulator override can differ from
    # the session default. Don't clobber a value the raw gave.
    raw_dialect = raw.dialect
    logs = await _logs_for_raw(source, state, raw)
    from_raw = set(op_data["device_op_points"])
    # Another run's log holds another run's table (log_of_another_run).
    if raw_dialect != "ngspice" and logs.pairing.status != "other_run":
        log_op_points = logs.value("device_op")
        if log_op_points:
            di = op_data["device_op_points"]
            for key, item in log_op_points.items():
                di.setdefault(key, item)

    # device= narrows to one device's op-point params + terminal currents.
    # Refuse with the list of devices present rather than returning a
    # misleading empty result when nothing matches. ``available_devs`` is
    # gathered before the filter, which empties the buckets in place.
    xvii = writes_xvii_names(raw)
    schematic = names_sheet_parts(raw.raw_params, raw.dialect)
    if recipe.device is not None:
        available_devs = sorted(
            {
                path_text(path)
                for bucket in ("currents", "device_op_points")
                for name in op_data.get(bucket, {})
                if (path := owner_path(name, xvii=xvii, schematic=schematic)) is not None
            }
        )
        if not filter_operating_point(op_data, recipe.device, xvii=xvii, schematic=schematic):
            dev_list = ", ".join(available_devs) if available_devs else "none found"
            raise ResultError(
                f"No operating-point params or terminal currents for device "
                f"{recipe.device!r} in this result. Devices present: {dev_list}.",
                show_hint=False,
            )
        op_data["device"] = recipe.device

    # The log's table holds fewer digits than a raw trace: mark a result that
    # carries a value from it (analyze_results says so in its observations).
    table = {
        parsed[0]
        for key in op_data["device_op_points"]
        if key not in from_raw and (parsed := parse_device_param(key)) is not None
    }
    if table:
        op_data["device_op_significant_digits"] = DEVICE_OP_TABLE_DIGITS
    # A device inside a subcircuit is named differently in the table and in
    # the raw, and differently on each build: say which names are one device.
    # The table is read with the raw writer's spelling: both are one run's,
    # and the raw names its writer. api.device_op_points has the log alone
    # and reads the build its first line names (device_names.table_naming);
    # the two differ only for a raw and a log of different runs.
    if names := device_names(
        table, op_data.get("currents", {}), xvii=xvii, schematic=schematic
    ):
        op_data["device_names"] = names

    # Unit per trace, only where the simulator declared the type.
    op_data["units"] = operating_point_units(raw, op_data)

    # Carry the simulator's own diagnostics. An unrecognized .save'd @-param
    # (a typo, or one that device class lacks) is written as a real-looking 0.0
    # trace — indistinguishable from a true 0 without the log warning that says
    # it's bogus. A solve failure (singular/non-converged) taints every value
    # here, so it's relayed too. The bias point returns every trace, so the
    # full unrecognized list is relevant.
    unrecognized, failures = await read_log_warnings(source, state, logs=logs)
    op_data["warnings"].extend([*unrecognized, *failures])

    # device_op_points is empty because the deck didn't request the per-device
    # small-signal params — say how to get them, otherwise the empty bucket
    # reads as "this circuit has none". Both simulators can produce them; the
    # remedy differs by simulator, so name both rather than risk misattributing
    # the producer on a cross-simulator raw read. Gate so passive circuits stay
    # note-free: fire when an M/Q/J/D terminal current proves a device is present
    # (LTspice exposes those), or when the run is ngspice — whose bare .op shows
    # no device traces, so a saved-nothing run is indistinguishable from a
    # passive one. raw_dialect only gates here, never picks the wording.
    #
    # Where the log's table is empty for another reason than the circuit having
    # no such device (the run was made without the option that prints it, or
    # a log read by its path cannot say whether it asked), that reason is the
    # answer (services.device_table_unread), whatever devices the run holds:
    # the analyze path relays it as an observation, and a device parameter's
    # value names it in its refusal.
    unread = (
        await services.device_table_unread(
            source,
            family=raw_dialect,
            devices=has_active_device(op_data.get("currents", {})),
            analysis="op" if is_operating_point(raw) else "dc" if is_dc else None,
            logs=logs,
        )
        if not op_data.get("device_op_points")
        else None
    )
    if unread is not None:
        op_data["device_table_unread"] = unread
        op_data["warnings"].append(unread["detail"])
    elif not op_data.get("device_op_points") and (
        has_active_device(op_data.get("currents", {})) or raw_dialect == "ngspice"
    ):
        op_data["warnings"].append(NO_DEVICE_OP_POINTS_NOTE)

    # A DC sweep raw has no single "operating point". With at=, report which
    # sweep point was read; otherwise flag that point 0 is just the start bias.
    if is_dc and sweep_value is not None:
        op_data["sweep_value"] = sweep_value
        op_data["warnings"].append(
            f"DC sweep bias at sweep value {sweep_value:.6g} (nearest requested point)."
        )
    elif is_dc:
        op_data["warnings"].append(
            "This is a DC sweep raw; the values are sweep point "
            f"{step} (the sweep's starting bias), not a chosen operating "
            "point. Pass at=<sweep value> to read the bias at a specific point, "
            "or run a .OP."
        )
    return op_data


# ---------------------------------------------------------------------------
# The evaluator seam
# ---------------------------------------------------------------------------

MetricFn: TypeAlias = Callable[
    [services.AnalysisSource, Any, int, SessionState],
    Coroutine[Any, Any, MetricValue],
]

#: Which function answers each scalar/keyed recipe. ``waveform`` and ``plot``
#: are absent on purpose: they write artifacts and page series rather than
#: returning one value, so the evaluator owns them.
METRICS: dict[type[Recipe], MetricFn] = {
    SummaryRecipe: summary,
    MeasurementsRecipe: measurements,
    ValueRecipe: value,
    SignalStatsRecipe: signal_stats,
    EdgesRecipe: edges,
    TimingRecipe: timing,
    PeriodicRecipe: periodic,
    TransientResponseRecipe: transient_response,
    ThdRecipe: thd,
    TimeStepsRecipe: time_steps,
    ToneRecipe: tone,
    BodeFilterRecipe: bode_filter,
    BodePointRecipe: bode_point,
    BodeCrossingRecipe: bode_crossing,
    BodeSlopeRecipe: bode_slope,
    StabilityRecipe: stability,
    AcStructureRecipe: ac_structure,
    ResonanceRecipe: resonance,
    ReturnLossRecipe: return_loss,
    NoiseIntegralRecipe: noise_integral,
    OperatingPointRecipe: operating_point,
}

#: Recipes that produce an artifact and a series rather than one value; the
#: evaluator writes those itself, so they are the only classes allowed to be
#: absent from :data:`METRICS`.
ARTIFACT_RECIPES: frozenset[type[Recipe]] = frozenset({WaveformRecipe, PlotRecipe})

_unregistered = [
    model.__name__
    for model in RECIPE_MODELS
    if model not in METRICS and model not in ARTIFACT_RECIPES
]
if _unregistered:  # pragma: no cover - a build-time contradiction, not a state
    raise RuntimeError(
        "These recipe classes have no metric function: "
        f"{', '.join(sorted(_unregistered))}. Add one to METRICS, or list the "
        "class in ARTIFACT_RECIPES if the evaluator produces its value itself."
    )
