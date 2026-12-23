""".raw file parsing and waveform analysis.

Provides core functions for parsing .raw files, extracting trace names,
computing statistics, and querying data points. Numerical helpers consume the
RawData protocol; decoded plots supply physical metadata for their selected
analysis. Explicit dependency readers remain usable by offline tests.

For .log file parsing (measurements, Fourier data), see log_parser.py.

Functions are synchronous — callers invoke them directly (see concurrency contract in tools/_base.py).
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import math
import os
import re
import struct
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypedDict, get_args

import numpy as np
from spicelib.raw.raw_classes import SpiceReadException  # noqa: TID251 - the error spicelib's raw reader raises
from spicelib.raw.raw_read import RawRead  # noqa: TID251 - spicelib's .raw reader, extended to read at an offset

from ltspice_mcp.errors import NoAxisError, ResultError
from ltspice_mcp.lib import atomic_write
from ltspice_mcp.lib.decoded_log import DecodedLog
from ltspice_mcp.lib.decoded_raw import (
    DecodedPlot,
    DecodedRaw,
    RawData,
    deck_time,
    time_offset,
)
from ltspice_mcp.lib.device_names import fold_name
from ltspice_mcp.lib.encoding import eight_bit_codec
from ltspice_mcp.lib.families import DISPLAY
from ltspice_mcp.lib.format import cap_list
from ltspice_mcp.lib.log_conditions import rules_for, run_diagnostics, said_as, said_lines
from ltspice_mcp.lib.log_parser import (
    CardKind,
    answered_measurements,  # noqa: TID251 - the summary is built off the loop, handed its producer and cards
)
from ltspice_mcp.lib.log_types import LOG_OF_ANOTHER_RUN, LogSectionName
from ltspice_mcp.lib.raw_header import (
    STEPPED_TEMPERATURE,
    RawDialectError,
    RawLimits,
    ReadablePoints,
    command_writer,
    plot_opening_at,
    plot_opens_in,
    readable_points,  # noqa: TID251 - the job's cut, and what a failed run left
)
from ltspice_mcp.lib.result_kinds import (
    AC_SHAPED,
    axis_coordinates,
    imaginary_not_data,
    plot_analysis,
    sampled_axis,
)
from ltspice_mcp.lib.result_observations import surface_observations
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_validator import validate_directive
from ltspice_mcp.lib.trace_names import TraceQuantity, is_node_voltage, trace_quantity

# What a raw accessor raises when the thing being asked for is not there: a
# missing property (ValueError), a missing trace (IndexError from spicelib,
# KeyError from a name-keyed lookup), a raw with no axis (RuntimeError), a file
# it cannot read that far (SpiceReadException), or an alias form it does not
# implement (NotImplementedError). Catching this tuple instead of every
# Exception keeps a bug on OUR side (AttributeError, TypeError) from being
# swallowed as "the trace isn't there" and answered with a fallback value.
_RAW_ACCESS_ERRORS = (
    ValueError,
    IndexError,
    KeyError,
    RuntimeError,
    NotImplementedError,
    SpiceReadException,
)


def _parse_failure(what: str, exc: BaseException) -> str:
    """One line naming a summary field whose parser raised.

    A parse fault used to leave the field simply absent, which on the wire is
    indistinguishable from "the deck asked for nothing" — a log this build
    could not read looked exactly like a run with no ``.meas`` in it. Naming
    the field and the exception makes the difference visible without judging
    the result.
    """
    return f"{what} unavailable: {type(exc).__name__}: {exc}"


# Header prefixes shared by restart recovery and dialect sniffing.
_RAW_HEADER_ASCII = b"Title:"
_RAW_TITLE_UTF16 = "Title:".encode("utf-16-le")
_RAW_HEADER_UTF16 = (b"\xff\xfe" + _RAW_TITLE_UTF16, _RAW_TITLE_UTF16)


#: The raws LTspice is recorded writing beside a run's raw, as
#: ``<stem>.<kind>.raw``, by kind: a transient's initial operating point (both
#: builds) and LTspice 26's frequency response analysis results (the
#: ``written`` list of the recorded ``raw/fra``).
OtherRawKind = Literal["op", "fra_1"]
OTHER_RAW_KINDS: tuple[OtherRawKind, ...] = get_args(OtherRawKind)


def other_raw_path(raw: Path, kind: str) -> Path:
    """Where a run whose raw is ``raw`` writes its raw of ``kind``."""
    return raw.with_name(f"{raw.stem}.{kind}.raw")


def run_log_path(results: Path) -> Path:
    """The log of the run that wrote the results file ``results``: the one
    answer for every reader given a results file by its path (but a
    ``<case>.log.raw``, below).

    A run of ``<case>`` writes ``<case>.log`` beside ``<case>.raw`` and beside
    each other raw it writes there, ``<case>.<kind>.raw`` (``OTHER_RAW_KINDS``),
    and no log of that other raw's own name: the recorded runs of ``raw/fra``,
    ``raw/fra_step`` and ``raw/step_tran_op_raw`` write ``.log``, ``.raw`` and
    ``.fra_1.raw`` or ``.op.raw``, and no ``.fra_1.log`` or ``.op.log`` (their
    ``written`` lists). A Fast Access copy keeps the raw's own name
    (``raw/tran_fastaccess``). So a log of the file's own name, where there
    is one, is its run's: a circuit named ``amp.op`` writes ``amp.op.raw``
    and ``amp.op.log``, and ``amp.log`` beside them is another circuit's.
    Whether the log named is there is the reader's to find out: one that is
    not is reported by the read, under this name. ``<case>.log.raw``, which
    LTspice writes for some runs, is kept by no recording, and its log is
    not established.

    A run that exited with a failure has its log renamed ``<case>.fail``
    (``services.names_a_log``), so that name is taken where no ``.log`` is
    there. Whether either is the log of the run that wrote the raw is what
    ``log_pairing.pair_log`` answers."""
    own = results.with_suffix(".log")
    if _named_there(own):
        return own
    log = own
    name = results.name
    for kind in OTHER_RAW_KINDS:
        suffix = f".{kind}.raw"
        if len(name) > len(suffix) and name.lower().endswith(suffix):
            log = results.with_name(f"{name[: -len(suffix)]}.log")
            break
    for candidate in (own.with_suffix(".fail"), log, log.with_suffix(".fail")):
        if _named_there(candidate):
            return candidate
    return log


def _named_there(path: Path) -> bool:
    """Whether a file or a link of this name is there. A link counts by its
    name, unfollowed: this runs before the allowed paths are checked, so what
    it answers must not tell whether a target is there."""
    return os.path.islink(path) or os.path.isfile(path)


def run_raw_path(log: Path) -> Path | None:
    """The results file beside ``log`` whose run's log it is
    (:func:`run_log_path`), or None where there is none: ``<case>.raw``,
    else the first other raw of the run (``<case>.<kind>.raw``) that is
    there. A link is not one: nothing has checked its target against the
    allowed paths. Blocking: it probes the folder by name."""
    if log.suffix.lower() not in (".log", ".fail"):
        return None
    raws = (log.with_suffix(".raw"), *(log.with_suffix(f".{kind}.raw") for kind in OTHER_RAW_KINDS))
    return next(
        (
            raw
            for raw in raws
            if not os.path.islink(raw) and os.path.isfile(raw) and run_log_path(raw) == log
        ),
        None,
    )


def other_raws(raw: Path) -> list[str]:
    """The kinds of other raw the run wrote beside ``raw``. Each is probed by
    name, so a folder of many runs costs no more than one of a few."""
    if raw.suffix.lower() != ".raw":
        return []
    return [kind for kind in OTHER_RAW_KINDS if os.path.isfile(other_raw_path(raw, kind))]


class _MultiPlotAsciiGuard:
    """Break spicelib's trailing-empty-line skip when it meets the next plot.

    spicelib's ``PlotData._read_ascii_vector`` ends each ASCII plot by skipping
    trailing blank lines: it reads a line, and if it is non-empty seeks back to
    re-read it, else breaks. On a multi-plot ASCII raw with no blank line
    between plots — ngspice writes ``.noise`` as two plots (spectral density,
    then integrated noise) exactly this way — the "non-empty" line is the next
    plot's ``Title:`` header, so it seeks back and re-reads the same line
    forever: a CPU-bound infinite loop that runs synchronously and hangs the
    whole server. This wrapper watches for that one pathological move — a
    seek back to a line just read as non-empty — and returns a one-shot empty
    read so the skip loop breaks with the cursor left at the next plot's
    header, which ``RawRead``'s outer loop then reads as plot 2. The data-read
    loop never seeks, so it is untouched. Version-independent: it keys on the
    read/seek pattern, not on spicelib internals, and is harmless on a spicelib
    that already breaks correctly.
    """

    # Hard backstop: a forward-only reader always advances the high-water byte
    # offset, so a run of reads that never passes it is a loop. Catches ANY
    # pathological ASCII shape the specific break above doesn't, at a few dozen
    # microseconds' cost. A legitimately huge raw advances every read, so this
    # counts NON-advancing reads only — it can't false-positive on size.
    _STALL_LIMIT = 128

    def __init__(self, fobj: object) -> None:
        self._f = fobj
        self._last_read_start: int | None = None
        self._last_nonempty = False
        self._break_at: int | None = None
        self._max_pos = -1
        self._stall_reads = 0

    def readline(self, *args: object) -> bytes:
        pos = self._f.tell()  # type: ignore[attr-defined]
        if self._break_at is not None and pos == self._break_at:
            # One-shot: break the skip loop, leaving the cursor on the next
            # plot's header (do not consume it) so the outer reader continues.
            self._break_at = None
            return b""
        self._last_read_start = pos
        line = self._f.readline(*args)  # type: ignore[attr-defined]
        self._last_nonempty = bool(line.strip())
        new_pos = self._f.tell()  # type: ignore[attr-defined]
        if new_pos > self._max_pos:
            self._max_pos = new_pos
            self._stall_reads = 0
        else:
            self._stall_reads += 1
            if self._stall_reads > self._STALL_LIMIT:
                # Fail THIS parse (surfaced as a parse error) rather than let a
                # not-yet-understood loop hang the whole server.
                raise RuntimeError(
                    "ASCII raw parse made no forward progress for "
                    f"{self._STALL_LIMIT} reads at byte {new_pos} — aborting a "
                    "suspected parser loop (malformed or unsupported raw layout)."
                )
        return line

    def seek(self, pos: int, *args: object) -> object:
        # A seek back to a line just read as non-empty is the trailing-skip
        # loop rewinding onto the next plot's header — arm the one-shot break.
        if pos == self._last_read_start and self._last_nonempty:
            self._break_at = pos
        return self._f.seek(pos, *args)  # type: ignore[attr-defined]

    def tell(self) -> int:
        return self._f.tell()  # type: ignore[attr-defined,no-any-return]

    def __getattr__(self, name: str) -> object:
        return getattr(self._f, name)


def _install_multiplot_ascii_guard() -> None:
    """Wrap ``PlotData._read_ascii_vector`` so a multi-plot ASCII raw can't hang.

    Idempotent. Retained for explicit dependency readers while their callers
    migrate to decoded results; a single ngspice ``.noise`` recording would
    otherwise wedge those reads. Report/patch upstream separately;
    this guard no-ops once spicelib breaks the loop itself.
    """
    from spicelib.raw.plot_data import PlotData  # noqa: TID251 - the plot decoder patched against a looping ASCII read

    original = PlotData._read_ascii_vector  # pyright: ignore[reportPrivateUsage]
    if getattr(original, "_multiplot_guarded", False):
        return

    def guarded(self: object, raw_file: object) -> object:
        return original(self, _MultiPlotAsciiGuard(raw_file))  # type: ignore[arg-type]

    guarded._multiplot_guarded = True  # type: ignore[attr-defined]
    PlotData._read_ascii_vector = guarded  # type: ignore[assignment,method-assign]


_install_multiplot_ascii_guard()


class OffsetAwareRawRead(RawRead):
    """RawRead that rebases a windowed-transient time axis to deck time.

    LTspice stores ``.tran 0 <tstop> <tstart>`` output with the time axis
    rebased to 0 and the true start in the header's ``Offset:`` field;
    spicelib parses the field but never applies it, so every axis consumer
    (analysis windows, measurements, exports) silently works in the offset
    frame — a ``.tran 0 202u 196u`` run reads as 0..6 µs. Applying the offset
    once here puts every downstream tool in deck coordinates. Only transient
    plots with a nonzero offset are affected: other analyses' axes are not
    time, and LTspice writes ``Offset: 0`` for unwindowed runs.

    Retained for existing dependency-reader imports and regression fixtures.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The decoder's reading of the field (decoded_raw.time_offset), where
        # an Offset that is not a finite number leaves the axis as stored.
        first_type = ""
        if self.has_axis:
            with contextlib.suppress(*_RAW_ACCESS_ERRORS):
                first_type = str(self.get_trace(0).whattype or "")
        offset = self.raw_params.get("Offset")
        try:
            self.time_offset = (
                time_offset(
                    str(self.raw_params.get("Plotname") or ""),
                    first_type,
                    None if offset is None else str(offset),
                )
                or 0.0
            )
        except ValueError:
            self.time_offset = 0.0

    def get_axis(self, step: int = 0):
        axis = super().get_axis(step)
        if self.time_offset:
            # Rebase AFTER the parent's abs() (negative stored axis entries
            # encode compression points), never on the stored data.
            return np.asarray(axis) + self.time_offset
        return axis


class _OperatingPointStepMeta(TypedDict, total=False):
    """Optional metadata populated by the tool layer."""

    step: int
    step_count: int
    # SI unit per trace name (only entries the simulator typed); see ``trace_unit``.
    units: dict[str, str]
    # Echoed when a ``device=`` filter narrowed the result to one device.
    device: str
    # Nearest sweep value read when ``at=`` selects a .dc point.
    sweep_value: float
    warnings: list[str]


class OperatingPointOutput(_OperatingPointStepMeta):
    """Return shape of :func:`extract_operating_point`.

    ``step`` / ``step_count`` are present only when the result is built by
    the tool layer for a stepped .OP run.
    """

    voltages: dict[str, float]
    currents: dict[str, float]
    device_op_points: dict[str, float]
    #: Traces the raw carries that are neither. Present so a reader can tell
    #: "this run holds nothing" from "we did not recognise these names": an
    #: LTspice ``.tf`` result is typed ``transfer``/``impedance`` and named
    #: without a ``V(``/``I(`` prefix, so it used to be dropped on the floor.
    other: dict[str, float]


# Smallest positive normal float — floor for magnitude before log10 to avoid -inf
_FLOAT_TINY = np.finfo(float).tiny


def safe_magnitude_db(wave: np.ndarray) -> np.ndarray:
    """Convert complex waveform to magnitude in dB, clamping zeros to avoid -inf."""
    magnitude = np.abs(wave)
    magnitude = np.where(magnitude > 0, magnitude, _FLOAT_TINY)
    return 20 * np.log10(magnitude)


def detect_sim_type(raw: DecodedRaw | DecodedPlot) -> str:
    """The selected plot's name as the simulator wrote it (e.g. "Transient
    Analysis", "AC Analysis"), or "Unknown" for a plot its decoder could not
    classify."""
    descriptor = raw.descriptor
    return "Unknown" if descriptor.analysis == "unknown" else descriptor.original_plot_name


def is_ac_analysis(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot is AC-shaped: an AC analysis, or the results of a
    frequency response analysis, which LTspice writes in the same layout."""
    return raw.descriptor.analysis in AC_SHAPED


def is_noise_analysis(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot is a noise run."""
    return raw.descriptor.analysis == "noise"


def is_operating_point(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot is a bias-point solve (``.op``)."""
    return raw.descriptor.analysis == "op"


def is_dc_analysis(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot is a .DC sweep."""
    return raw.descriptor.analysis == "dc"


def is_transient_analysis(raw: DecodedRaw | DecodedPlot) -> bool:
    """Whether the plot is a transient run."""
    return raw.descriptor.analysis == "transient"


def get_step_count(raw: RawData) -> int:
    """Get number of simulation steps (for .step directives).

    Args:
        raw: The selected plot

    Returns:
        Number of validated step slices; a decoded plot whose step
        boundaries are unresolved refuses rather than guessing.
    """
    return len(raw.get_steps())


#: Why an axis with an imaginary part that can be a coordinate is not read,
#: and what reads the plot instead.
NON_REAL_AXIS = (
    "The selected plot has non-real coordinates: its axis has an imaginary part "
    "that can be a coordinate, so it is not read as its real part. Read the "
    "values as stored, the axis's included, with run_code and "
    "api.load_raw(...).trace(name), which reads a trace without its axis."
)


def real_axis(axis: np.ndarray) -> np.ndarray:
    """The coordinates of a sampled axis (``result_kinds.axis_coordinates``):
    an AC axis stored as complex numbers is read as its real part when no
    imaginary part can be a coordinate, and refused otherwise. A real axis
    passes through unchanged."""
    coordinates = axis_coordinates(axis)
    if coordinates is None:
        raise ResultError(NON_REAL_AXIS)
    return coordinates


def _nearest_ascending(axis: np.ndarray, target: float) -> int:
    """Index in an ascending axis nearest ``target`` (binary search + closer-of-pair)."""
    ins = int(np.searchsorted(axis, target))
    if ins == 0:
        return 0
    if ins >= len(axis):
        return len(axis) - 1
    return ins - 1 if abs(axis[ins - 1] - target) < abs(axis[ins] - target) else ins


def nearest_index(axis: np.ndarray, target: float) -> int:
    """Return the axis index nearest to ``target`` (binary search, O(log N)).

    SPICE sweep axes are monotonic but may run high->low (e.g. ``.dc Vg 1.8 0
    -0.01``). ``np.searchsorted`` assumes ascending order, so on a descending
    axis the bracket is found on the reversed view and the index mapped back —
    otherwise every lookup lands at an endpoint and silently returns the wrong
    sample. This is the one place all three readers (query_value in raw and
    job-run modes, step_get) resolve a sweep point, so the direction handling
    lives here, not in each caller.
    """
    n = len(axis)
    if n == 0:
        return 0
    if n > 1 and axis[0] > axis[-1]:
        return n - 1 - _nearest_ascending(axis[::-1], target)
    return _nearest_ascending(axis, target)


def declared_type(raw: RawData, name: str) -> str | None:
    """The simulator's own word for what a trace holds, lowercased, or None.

    This relays metadata, not physical meaning: some ngspice analyses label
    derived quantities as voltage even when they represent an impedance.

    A trace the raw does not carry, or one the reader cannot type, answers
    None so the caller falls back rather than reporting a fault it can do
    nothing about.
    """
    with contextlib.suppress(*_RAW_ACCESS_ERRORS):
        whattype = getattr(raw.get_trace(name), "whattype", None)
        if whattype:
            return str(whattype).strip().lower()
    return None


def trace_unit(raw: DecodedRaw | DecodedPlot, name: str) -> str | None:
    """Physical unit from the selected decoded descriptor, None where it
    gives none. An absent unit is never guessed from the trace's name: native
    transfer, root and sensitivity quantities may be declared voltage, and a
    device parameter (``@m1[gm]``) has the unit the simulator typed it with or
    none — a guess from the name would be a vendor catalog, not a relay.
    """
    for trace in raw.descriptor.traces:
        if fold_name(trace.name) == fold_name(name):
            return trace.unit
    return None


def dc_axis_name(raw: DecodedRaw | DecodedPlot) -> tuple[str | None, str | None]:
    """``(name, SI unit)`` of the selected plot's sampled axis, ``(None, None)``
    for a table (which has none even when trace zero is declared voltage or
    frequency). Lets readers label a .dc sweep by its swept variable (e.g.
    ``Vin`` / ``Vin_V``) instead of a generic ``t``/``sweep`` tag — the one
    place that introspection lives, shared by the text and CSV paths.
    """
    axis = raw.descriptor.axis
    return (None, None) if axis is None else (axis.name, axis.unit)


def sample_to_dict(sample: complex | float | np.generic) -> dict[str, float]:
    """Convert a wave sample to a JSON-friendly dict.

    Complex AC samples emit ``magnitude_db`` + ``magnitude_linear`` +
    ``phase_deg`` (dB uses the same zero-floor as :func:`safe_magnitude_db`;
    ``magnitude_linear`` is the absolute |value| for currents/ratios where dB
    is awkward, matching ``bode_metrics(mode='point'/'crossing')``). Real
    samples emit ``value``.
    """
    if np.iscomplexobj(sample):
        return {
            "magnitude_db": float(safe_magnitude_db(np.asarray([sample]))[0]),
            "magnitude_linear": float(np.abs(complex(sample))),  # type: ignore[arg-type]
            "phase_deg": float(np.angle(complex(sample), deg=True)),  # type: ignore[arg-type]
        }
    return {"value": float(np.real(sample))}


def query_point_value(
    raw: RawData,
    trace_name: str,
    target_x: float,
    step: int = 0,
    *,
    read_wave: Callable[[], np.ndarray] | None = None,
) -> dict:
    """Query signal value at a specific time/frequency (nearest neighbor).

    Uses binary search for O(log n) lookup. No interpolation - returns
    the nearest data point to the requested value.

    Args:
        raw: Selected decoded plot or structural reader
        trace_name: Name of trace to query
        target_x: Time or frequency value to query
        step: Step index (default 0)
        read_wave: Reads the step's samples, for a signal that is not a
            stored trace (a node-pair difference); called only once the axis
            is known to exist. ``trace_name`` is read when omitted

    Returns:
        Dictionary with trace name, requested/actual x values, and signal value.
        For AC data, includes magnitude_db and phase_deg.
        All values are Python float (not numpy scalars).

    Raises:
        ValueError: If the trace contains no data points.
    """
    try:
        raw_axis = raw.get_axis(step=step)
    except (RuntimeError, TypeError) as exc:
        # Two spellings of the same fact: spicelib raises RuntimeError ("This
        # RAW file does not have an axis.") for an operating-point raw, and
        # returns an unsized empty array for a file that held no plots at all,
        # so len() inside it raises TypeError.
        raise NoAxisError(f"Result has no sweep axis to query at step {step}.") from exc
    axis = real_axis(np.asarray(raw_axis))
    wave = read_wave() if read_wave is not None else raw.get_wave(trace_name, step=step)

    if axis.size == 0 or len(wave) == 0:
        raise ValueError(
            f"Signal '{trace_name}' has no data points at step {step}; cannot query value."
        )

    closest_idx = nearest_index(axis, target_x)
    return {
        "trace": trace_name,
        "requested_x": float(target_x),
        "actual_x": float(axis[closest_idx]),
        **sample_to_dict(wave[closest_idx]),
    }


#: The bias-point bucket of each quantity a trace holds (``trace_quantity``).
_OP_BUCKET: dict[TraceQuantity, Literal["voltages", "currents", "device_op_points", "other"]] = {
    "node_voltage": "voltages",
    "current": "currents",
    "device_parameter": "device_op_points",
    "other": "other",
}


def extract_operating_point(
    raw: RawData, step: int = 0, point_index: int = 0
) -> OperatingPointOutput:
    """Extract DC operating point data (node voltages, branch currents, device operating point).

    Works best with Operating Point (.OP) simulations, but can extract
    first-point values from any simulation type. ``step`` selects which
    iteration of a stepped .OP run to return (0 by default).

    Args:
        raw: Selected decoded plot or structural reader
        step: Step index for stepped .OP / .DC runs.

    Returns:
        Dictionary with 'voltages', 'currents', 'device_op_points' and 'other' dicts
        mapping trace names to values, each placed by ``trace_names.trace_quantity``:
        a .dc sweep's own variable is in 'other', and ngspice's device parameters
        (``@m1[gm]``, ``v(@m1[vth])``, ``i(@m1[id])``) in 'device_op_points'. All
        values are Python float.
    """
    trace_names = raw.get_trace_names()
    axis = _axis_name(raw)

    buckets: OperatingPointOutput = {
        "voltages": {},
        "currents": {},
        "device_op_points": {},
        "other": {},
    }

    for trace in trace_names:
        wave = raw.get_wave(trace, step=step)
        if len(wave) == 0:
            continue
        # point_index selects a sweep point for a .dc raw (all traces share the
        # axis); clamp so a stray index can't IndexError. Default 0 = .op bias.
        value = float(wave[min(point_index, len(wave) - 1)])
        quantity = trace_quantity(trace, declared_type(raw, trace), axis=trace == axis)
        buckets[_OP_BUCKET[quantity]][trace] = value

    return buckets


def _axis_name(raw: RawData) -> str | None:
    """The name of the selected plot's sampled axis: None for a plot with
    none, and for a reader with no descriptor to say (a test's stand-in)."""
    if isinstance(raw, (DecodedRaw, DecodedPlot)) and raw.descriptor.axis is not None:
        return raw.descriptor.axis.name
    return None


def compute_ac_bandwidth_metrics(raw: RawData, trace_name: str, step: int = 0) -> dict:
    """Compute -3 dB bandwidth and unity-gain frequency for AC simulations.

    Returns a dict with ``bandwidth_3db`` and ``unity_gain_freq`` (each a
    Python float or None). The bandwidth is the first −3 dB crossing
    relative to DC gain (low cutoff for LPFs, low edge for BPFs). The
    unity-gain frequency is the worst-case 0 dB crossover from the full
    stability sweep — meaningful for amplifier-shaped responses.

    A ``warnings`` list is added naming any metric whose computation raised:
    a None meaning "this response has no such crossing" and a None meaning
    "computing it failed" are otherwise the same value on the wire. It is
    absent when nothing raised.

    Margins (phase, gain) are NOT reported here because they only have
    semantic meaning when the supplied signal is a loop gain, which this
    function can't verify. For full stability analysis with all
    crossovers, per-crossing margins, and a stability classification,
    call ``stability_metrics`` directly on a loop-gain signal.
    """
    # Deferred import — ac_analysis imports raw_parser at module load so
    # the edge in the other direction has to stay late-bound.
    from ltspice_mcp.lib.ac_analysis import (
        HALF_POWER_DB,
        compute_stability_metrics,  # noqa: TID251 - the AC summary of a raw file
        detect_crossings,
        prepare_ac_arrays,
    )

    metrics: dict[str, Any] = {
        "bandwidth_3db": None,
        "unity_gain_freq": None,
    }
    failures: list[str] = []

    try:
        axis_raw = raw.get_axis(step=step)
        wave_raw = raw.get_wave(trace_name, step=step)
        freqs, H = prepare_ac_arrays(np.asarray(axis_raw), np.asarray(wave_raw))
    except _RAW_ACCESS_ERRORS as exc:
        metrics["warnings"] = [_parse_failure(f"AC data for {trace_name!r}", exc)]
        return metrics

    # -3 dB bandwidth relative to the low-frequency (DC) gain. For LPFs
    # this is the cutoff; for HPFs there's no such crossing and the value
    # stays None; for BPFs it reports the first -3 dB crossing above DC
    # (the low cutoff), matching the previous behavior.
    try:
        mag_db = safe_magnitude_db(H)
        ref_db = float(mag_db[0])
        crossings = detect_crossings(freqs, mag_db, ref_db + HALF_POWER_DB, direction="falling")
        if crossings:
            metrics["bandwidth_3db"] = float(crossings[0]["frequency_hz"])
    except Exception as exc:
        failures.append(_parse_failure("bandwidth_3db", exc))

    try:
        stability = compute_stability_metrics(freqs, H)
        # Worst-case unity-gain crossover: meaningful for amp-shaped
        # responses; stability_metrics returns this even for non-loop-gain
        # signals (it's just a 0 dB crossing).
        pm_entries = stability["phase_margins"]
        if pm_entries:
            # Worst-case unity-gain crossover is the one with the most negative
            # (least stable) phase margin — a negative margin must not be masked
            # by a smaller positive one (matches compute_stability_metrics).
            worst_pm = min(pm_entries, key=lambda m: m["margin_deg"])
            metrics["unity_gain_freq"] = float(worst_pm["frequency_hz"])
    except Exception as exc:
        failures.append(_parse_failure("unity_gain_freq", exc))

    if failures:
        metrics["warnings"] = failures
    return metrics


def node_voltages(raw: DecodedRaw | DecodedPlot) -> list[str]:
    """The selected plot's signals that hold a node voltage, in its order: by
    each one's name and declared type, its axis apart
    (``trace_names.trace_quantity``). A noise plot holds none: its traces are
    spectral densities, though typed as voltages."""
    if raw.descriptor.analysis == "noise":
        return []
    axis = _axis_name(raw)
    return [
        trace.name
        for trace in raw.descriptor.signals()
        if is_node_voltage(trace.name, trace.declared_type, axis=trace.name == axis)
    ]


def _raw_node_data_is_finite(raw: DecodedRaw | DecodedPlot, step: int) -> bool:
    """Whether the raw holds a real, finite NODE VOLTAGE (a solved bias point).

    ngspice can print an OP ``<method> stepping failed`` line, recover via a
    later method it does not announce in wording this parser recognizes, and
    still write a valid raw — but it ALSO writes a rail-pinned/NaN raw on a
    genuine floating-node failure and exits 0. The log alone can't tell recovery
    from failure; the data can. Only the traces :func:`node_voltages` names
    count: a failing ``.op`` can still write a finite branch current or device
    parameter (``.save i(V1)``, ``@m1[gm]``, ngspice's ``v(@m1[vth])``) while
    the node voltage sits at NaN/rail, so no other trace may vouch for a bias
    point that didn't converge.
    Returns True only when at least one voltage trace was checked and every
    checked voltage is finite and off the ~1e30 rail.
    """
    checked = 0
    for name in node_voltages(raw):
        try:
            arr = np.asarray(raw.get_wave(name, step=step))
        except _RAW_ACCESS_ERRORS:
            # A trace this raw can't produce vouches for nothing; ``checked``
            # stays where it was, so an all-unreadable raw still answers False.
            continue
        if arr.size == 0:
            continue
        if not np.all(np.isfinite(arr)) or float(np.abs(arr).max()) > 1e29:
            return False
        checked += 1
    return checked > 0


# Structured-channel cap for the summary's signal-name list (see the
# truncation note at the attachment site in ``build_simulation_summary``).
_SIGNALS_STRUCTURED_CAP = 100


def _step_temperature(
    raw: DecodedRaw | DecodedPlot, step: int, logs: DecodedLog
) -> tuple[bool, float | None]:
    """Whether the run steps its temperature, and the temperature of ``step``
    when the run names it: from the step's own values, which the raw or the
    log's ``.step`` lines hold."""
    steps = raw.descriptor.steps
    log_steps = logs.section("steps")["value"] or []
    stepped = any(STEPPED_TEMPERATURE in dict(row.parameters) for row in steps) or any(
        STEPPED_TEMPERATURE in row for row in log_steps
    )
    if not stepped or not 0 <= step < len(steps):
        return stepped, None
    value = dict(steps[step].parameters).get(STEPPED_TEMPERATURE)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True, float(value)
    return True, None


def _meas_error(text: str, family: str | None) -> dict[str, Any] | None:
    """A ``meas_errors`` entry for an error line ``text`` that names a
    ``.meas`` card, with the fix the pre-flight rules suggest for it; None for
    one that names none."""
    directive = next(
        (
            line.strip()
            for line in text.splitlines()
            if line.strip().casefold().startswith(".meas")
        ),
        None,
    )
    if directive is None:
        return None
    found = validate_directive(directive, simulator=DISPLAY.get(family or "", "LTspice"))
    return {
        "directive": directive,
        "raw_block": text,
        "suggestion": found.suggestion if found is not None else None,
    }


def build_simulation_summary(
    raw: DecodedRaw | DecodedPlot | None,
    logs: DecodedLog | None,
    duration: float | None = None,
    *,
    step: int = 0,
    requested: dict[str, list[str]] | None = None,
    value_scan: bool = False,
    source_amplitudes: dict[str, float] | None = None,
    producer: Producer | None = None,
    cards: Mapping[str, CardKind] | None = None,
    measurements_unread: str | None = None,
) -> dict:
    """Build comprehensive, type-aware simulation summary.

    Args:
        raw: The selected plot, or None for a run whose results file holds no
            point: the summary is then what its log says, and nothing of a
            plot (no ``sim_type``, range, signals or counts).
        logs: Optional resident facts from the captured log/console decode.
        duration: Optional simulation duration in seconds
        step: Which .step iteration to summarize (axis/range/point_count).
            Defaults to 0. Callers exposing a step (simulation_summary) thread
            it through so the range reflects the chosen step, not always step 0.
            What the log says (measurements, Fourier, diagnostics) is the
            whole run's at any step.
        requested: Parsed ``.meas``/``.four`` names from the deck, for the
            requested-vs-produced reconciliation in the observation surfacer.
            None when the caller has no netlist (skips reconciliation).
        value_scan: Whether to load this ``raw``'s traces and scan them for
            non-finite and extreme values. False where value surfacing does
            not apply to the caller.
        source_amplitudes: Parsed independent voltage-source amplitudes from
            the deck (``parse_source_amplitudes``); arms the source-relative
            extreme-value observation. None when the caller has no netlist.
        producer: Who wrote the log, and ``cards`` what the deck says each
            measurement is: each measurement names the field holding its
            result from them (``log_parser.answered_measurements``). With no
            producer, the log is read as one whose writer is not known.
        measurements_unread: Why the log's measurements say nothing that can
            be trusted (``services.measurements_unread``, which the caller
            asks), or None. Given, the summary reports no measurement and its
            observations say why once, as the run row does, instead of
            calling each requested ``.meas`` missing.

    Returns:
        Dictionary with sim_type, range info, signals, point_count, step_count,
        optional measurements, warnings, Fourier data, duration, and an
        always-present ``observations`` list (see ``result_observations``).
        All numpy types converted to Python float.

        A field whose parser raised is reported in ``warnings``, naming the
        field and the exception, rather than being left out: an absent
        ``measurements`` key is otherwise the same wire shape whether the deck
        had no ``.meas`` or the log could not be read at all.
    """
    # Collected here rather than in the log block below so a fault anywhere in
    # this function has somewhere to land; attached to the summary once, at the
    # end, so a warning raised after the attachment point is not lost.
    warnings: list[str] = []
    # The conditions the run's log names, as its producer's rules read them.
    said: list[Mapping[str, Any]] = []
    summary: dict[str, Any] = {}
    step_count = 0
    trace_names: list[str] = []
    if raw is not None:
        sim_type = detect_sim_type(raw)
        trace_names = raw.get_trace_names()
        step_count = get_step_count(raw)
        descriptor = raw.descriptor

        # A plot with no sampled axis (an operating point, a table) has a point
        # count and no range. A step the plot cannot give is a different fact
        # from that, and is said as one.
        axis = None
        point_count = step_count
        try:
            if descriptor.axis is None:
                if trace_names:
                    point_count = len(raw.get_wave(trace_names[0], step=step))
            else:
                axis = raw.get_axis(step=step)
                point_count = len(axis)
        except _RAW_ACCESS_ERRORS as exc:
            warnings.append(_parse_failure("axis (range, point_count)", exc))
        if axis is not None:
            try:
                axis = real_axis(np.asarray(axis))
            except ResultError as exc:
                axis = None
                warnings.append(f"No range: {exc}")

        range_info: dict = {}
        if axis is not None and point_count > 0:
            if is_transient_analysis(raw):
                range_info = {"time_start": float(axis[0]), "time_end": float(axis[-1])}
            elif (
                is_ac_analysis(raw)
                or is_noise_analysis(raw)
                or (
                    descriptor.axis is not None
                    and descriptor.axis.unit == "Hz"
                    and descriptor.axis.real_coordinates
                )
            ):
                # AC and noise both sweep over frequency, read as real_axis reads it.
                range_info = {"freq_start": float(axis[0]), "freq_end": float(axis[-1])}
            elif is_dc_analysis(raw):
                range_info = {"sweep_start": float(axis[0]), "sweep_end": float(axis[-1])}
            # Operating Point has no range (single point)

        # ``point_count`` is the per-step axis length (sweep points on .AC/.DC,
        # samples on .tran). ``step_count`` is the number of ``.step`` iterations
        # — 1 for unstepped runs. Together they describe the raw shape unambiguously;
        # don't surface alias keys.
        summary = {
            "sim_type": sim_type,
            "range": range_info,
            "point_count": point_count,
            "step_count": step_count,
        }
        # Cap the structured signal list: a device-heavy raw (.save all @m*[*],
        # PDK-level node dumps) can carry hundreds-to-thousands of trace names.
        # The results query reads every name, paged, for a job or a path alike.
        cap_list(
            summary,
            "signals",
            trace_names,
            _SIGNALS_STRUCTURED_CAP,
            "inspect(queries=[{'kind': 'results', 'path': ..., 'view': 'signals'}]) with "
            "this run's path, or its job_id "
            "and run_index, lists every signal, paged.",
        )

    if logs is not None:

        def section_value(name: LogSectionName, label: str) -> Any:
            section = logs.section(name)
            if section["status"] == "error":
                error = section["error"]
                if error["type"] == LOG_OF_ANOTHER_RUN:
                    # Why is said once, in the ``log_of_another_run`` observation.
                    warnings.append(f"{label} unavailable: the log is another run's")
                else:
                    warnings.append(f"{label} unavailable: {error['type']}: {error['message']}")
            if section["nonfinite_count"]:
                warnings.append(
                    f"{label}: {section['nonfinite_count']} non-finite numeric log "
                    "value(s) retained as null."
                )
            return section["value"]

        temperatures = section_value("temperatures", "temperatures")
        if temperatures is not None:
            for name in ("temp_c", "tnom_c"):
                if temperatures[name] is not None:
                    summary[name] = temperatures[name]
        stepped, temperature = (
            (False, None) if raw is None else _step_temperature(raw, step, logs)
        )
        if stepped:
            # The header holds one step's temperature (parse_temperatures),
            # never the step summarised here unless by chance.
            summary.pop("temp_c", None)
            if temperature is not None:
                summary["temp_c"] = temperature

        meas_data = (
            section_value("measurements", "measurements")
            if measurements_unread is None
            else None
        )
        if meas_data is not None:
            # The whole run's measurements, whichever ``step`` this summarises:
            # each entry holds every step's value and the steps LTspice printed
            # it failed at (``failed_steps``), so ``failed_measurements`` beside
            # them names what failed at any step, as they show it. A
            # measurements recipe row read at one step is that step's and names
            # only what failed there (``metrics.measurement_rows``). Pinned by
            # test_a_summary_names_failures_at_any_step_and_a_step_row_its_own.
            if meas_data["measurements"]:
                answered = answered_measurements(
                    meas_data, producer or Producer(None, None, None), cards
                )
                summary["measurements"] = answered["measurements"]
            # A failed measurement is distinct from an absent request or a
            # section the worker could not decode.
            if meas_data["failed_measurements"]:
                summary["failed_measurements"] = meas_data["failed_measurements"]

        diagnostics = section_value("diagnostics", "log diagnostics (errors, warnings)")
        if diagnostics is not None:
            # What the simulator said, and how severe it called it: the run's
            # conditions as its producer's rules read them, the run row's
            # diagnostics. A line is an error or a warning where the simulator
            # wrote that word on it (log_conditions.said_as), and neither where
            # it wrote none; the summary's diagnostics carry every condition.
            # Each distinct line the simulator gave a word is listed, by that
            # word (log_conditions.said_lines); lines past a condition's bound
            # are counted in lines_left_out, never dropped unsaid.
            found = run_diagnostics(
                diagnostics["conditions"], producer or Producer(None, None, None), lines=True
            )
            said = list(found.get("diagnostics") or [])
            worded = [line for c in said for line in said_lines(c)]
            error_lines = [line["text"] for line in worded if said_as(line) == "error"]
            warnings.extend(line["text"] for line in worded if said_as(line) == "warning")
            if error_lines:
                summary["errors"] = error_lines
            meas_errors = [
                entry
                for text in error_lines
                if (entry := _meas_error(text, (producer.family if producer else None)))
                is not None
            ]
            if meas_errors:
                summary["meas_errors"] = meas_errors
            left_out: dict[str, int] = {}
            for c in said:
                if c.get("written_left_out"):
                    code = str(c["code"])
                    left_out[code] = left_out.get(code, 0) + int(c["written_left_out"])
            if left_out:
                summary["lines_left_out"] = left_out

        # How many bias-point solves the log records — each OP-solve block opens
        # with a "Direct Newton iteration" line (whether it converges or fails).
        # A stepped LTspice ``.op`` stores one point per step in the .raw, with
        # the stepped parameter as its first variable, and the decoder reads it
        # as that many steps. The count warns the user when a raw holds fewer
        # steps than the log solved (operating-point runs), and gates the
        # OP-error demote below (one step's point can't vouch for another's).
        op_log_steps = section_value("steps", "step rows")
        op_iterations = section_value("op_iterations", "OP iterations")
        op_coverage_known = op_log_steps is not None and op_iterations is not None
        op_solve_count = max(
            len(op_log_steps or []),
            op_iterations["attempts"] if op_iterations is not None else 0,
            1,
        )

        # Raw-validity gate for OP "stepping failed" errors. The log-only
        # converged-check keys on LTspice's success wording, so an ngspice run
        # that recovered via an unannounced fallback leaves a false hard error.
        # When the raw actually holds finite, off-rail node data, the solve DID
        # recover — demote those stepping-failure errors to warnings. A genuine
        # no-data run (NaN/±1e30 raw) fails the check and keeps the error, and
        # always-terminal failures (iteration limit) aren't candidates. Demote
        # only when the raw covers the WHOLE run: a single solve block
        # (op_solve_count <= 1) written to a single-step raw (step_count <= 1). A
        # stepped .op (the log shows >1 solve) or a multi-step raw (later steps
        # not checked here) keeps the error — the
        # first step's finite data can't clear a failure that belongs to another.
        # The rungs of the bias-point search are one condition
        # (``operating_point_fallback``); no recorded build writes an error
        # word on them, so this demotes nothing a recording shows. A build that
        # did, on a run whose raw holds finite data, found the point after all.
        errs = summary.get("errors")
        if errs:
            fallback = {
                line["text"]
                for c in said
                if c["code"] == "operating_point_fallback"
                for line in said_lines(c)
            }
            demoted = [e for e in errs if e in fallback]
            if (
                demoted
                and raw is not None
                and step_count <= 1
                and op_coverage_known
                and op_solve_count <= 1
                and _raw_node_data_is_finite(raw, step)
            ):
                kept = [e for e in errs if e not in demoted]
                if kept:
                    summary["errors"] = kept
                else:
                    summary.pop("errors", None)
                warnings.extend(
                    f"{d} — run produced finite node data (OP solve recovered via an "
                    "unlabeled fallback); surfaced as a warning, not an error."
                    for d in demoted
                )

        if (
            raw is not None
            and op_solve_count > 1
            and step_count <= 1
            and is_operating_point(raw)
        ):
            if op_log_steps:
                param_name = next(iter(op_log_steps[0].keys()), "param")
                suggestion = (
                    f"Convert to '.dc {param_name} START STOP STEP' to access every bias point."
                )
            else:
                suggestion = (
                    "Convert the parametric .op to '.dc <param> START STOP "
                    "STEP' or wrap the .op inside a .tran to capture every "
                    "bias point."
                )
            warnings.append(
                f"Stepped .op detected: log shows {op_solve_count} bias-"
                "point iterations, and the .raw exposes one; only that one is read "
                "here. " + suggestion
            )

        fourier_data = section_value("fourier", "fourier")
        if fourier_data:
            # Preserve the existing omission of blocks without THD/harmonics;
            # sanitized nonfinite facts still leave an explicit warning above.
            fourier_data = [
                f for f in fourier_data if f.get("thd") is not None or f.get("harmonics")
            ]
            if fourier_data:
                summary["fourier"] = fourier_data

    if duration is not None:
        summary["duration"] = float(duration)

    # Surface observations (a "surfacer", not a "judger" — see
    # ``result_observations``). Always present, possibly empty. Value traces are
    # extracted here only when the caller signalled they're loaded.
    value_traces: dict | None = None
    if value_scan and raw is not None:
        # The sweep axis (time / frequency / DC source) isn't a signal worth
        # scanning. Skip it only when the plot actually HAS an axis: an
        # operating point has none, so ITS trace 0 is a real node, and skipping
        # it there hid a degenerate first-sorted value (e.g. a floating node at
        # ~1e30) — exactly the case this scan exists to catch.
        axis_name = None if raw.descriptor.axis is None else raw.descriptor.axis.name
        value_traces = {}
        unreadable: list[str] = []
        for name in trace_names:
            if name == axis_name:
                continue
            try:
                value_traces[name] = np.asarray(raw.get_wave(name, step=step))
            except _RAW_ACCESS_ERRORS:
                unreadable.append(name)
        if unreadable:
            # The scan reports on what it read. A trace it could not read is a
            # hole in that coverage, and silently narrowing the scan makes the
            # remaining traces look like the whole picture.
            shown = ", ".join(unreadable[:10])
            more = f" (+{len(unreadable) - 10} more)" if len(unreadable) > 10 else ""
            warnings.append(
                f"{len(unreadable)} trace(s) not read during the value scan: {shown}{more}"
            )

    if warnings:
        summary["warnings"] = warnings

    summary["observations"] = surface_observations(
        summary,
        analysis=None if raw is None else raw.descriptor.analysis,
        requested=requested,
        value_traces=value_traces,
        source_amplitudes=source_amplitudes,
        node_voltages=None if value_traces is None or raw is None else node_voltages(raw),
        measurements_unread=measurements_unread,
        said=said,
        reading=rules_for(producer or Producer(None, None, None))[0],
    )

    return summary


#: How much of a raw header to read for its ``Command:`` field. Every header
#: field that matters (``Command`` last among them) precedes the variables block.
_SNIFF_BYTES = 8192


def _read_head(path: Path) -> bytes | None:
    """The first ``_SNIFF_BYTES`` of a file, or None when it cannot be read."""
    try:
        with path.open("rb") as handle:
            return handle.read(_SNIFF_BYTES)
    except OSError:
        return None


def _first_header_fields(path: Path) -> dict[str, str] | None:
    """The first plot header's fields, keyed in lower case, read from the
    first ``_SNIFF_BYTES`` of the file; None when it is not a raw or cannot be
    read."""
    head = _read_head(path)
    if head is None:
        return None
    if head.startswith(_RAW_HEADER_UTF16):
        width = 2
    elif head.startswith(_RAW_HEADER_ASCII):
        width = 1
    else:
        return None
    text = head.decode(_RAW_CODECS[width], errors="replace")
    match = _RE_DATA_START.search(text)
    fields, _, _ = _parse_plot_header(
        _header_text(text[: match.start()] if match else text, width)
    )
    return fields


def raw_writer_command(path: Path) -> str | None:
    """The first plot header's ``Command:`` value: the writer naming itself.

    ``Linear Technology Corporation LTspice XVII`` from LTspice XVII, or
    ``ngspice-46, Build Mar 29 2026 15:02:07`` from ngspice 44 and later. None
    when the file is not a raw, has no such field (ngspice before 44), or
    cannot be read. Only the header text before the variables block is
    searched, and only the first ``_SNIFF_BYTES`` of the file are read.
    """
    fields = _first_header_fields(path)
    return (fields or {}).get("command") or None


def first_plot_traces(path: Path) -> list[tuple[str, str]] | None:
    """The traces the first plot of the raw at ``path`` holds, each with the
    type its header declares, read from the header alone; None when the file
    is not a raw or cannot be read."""
    try:
        with path.open("rb") as handle:
            magic = handle.read(len(_RAW_HEADER_UTF16[0]))
            if magic.startswith(_RAW_HEADER_UTF16):
                width = 2
            elif magic.startswith(_RAW_HEADER_ASCII):
                width = 1
            else:
                return None
            header = _read_plot_header(handle, 0, width)
    except OSError:
        return None
    return list(zip(header.variables, header.types, strict=True))


#: Most bytes :func:`first_plot_shape` reads of a header: a few thousand
#: variables' lines. A longer header is not read there.
_SHAPE_HEADER_CAP = 256 * 1024


@dataclass(frozen=True)
class FirstPlotShape:
    """What the header of a raw's first plot says of its size, read from the
    header alone: its plot name, its first variable's declared type, its
    variables' names in order, its declared number of points (None where
    the header gives none) and whether it has a ``Command:`` line."""

    plot_name: str
    first_type: str
    variables: tuple[str, ...]
    points: int | None
    names_writer: bool


def first_plot_shape(path: Path) -> FirstPlotShape | None:
    """:class:`FirstPlotShape` of the raw at ``path``, read from its first
    plot's header (at most ``_SHAPE_HEADER_CAP`` bytes); None when the file
    is not a raw, cannot be read, or its header does not end there. The header
    of a plot with no point is read to the end of the file: ngspice stops it
    after ``Variables:``, naming none (``ngspice_runs/opthenempty``)."""
    try:
        with path.open("rb") as handle:
            magic = handle.read(len(_RAW_HEADER_UTF16[0]))
            if magic.startswith(_RAW_HEADER_UTF16):
                width = 2
            elif magic.startswith(_RAW_HEADER_ASCII):
                width = 1
            else:
                return None
            header = _read_plot_header(handle, 0, width, _SHAPE_HEADER_CAP)
    except OSError:
        return None
    try:
        points: int | None = int(header.fields.get("no. points", ""))
    except ValueError:
        points = None
    if header.data_start is None and points != 0:
        return None
    return FirstPlotShape(
        plot_name=header.fields.get("plotname", ""),
        first_type=header.first_type,
        variables=tuple(header.variables),
        points=points,
        names_writer="command" in header.fields,
    )


def may_hold_compressed_transient(path: Path) -> bool:
    """Whether the first plot of the raw at ``path`` may be a transient that
    waveform compression thinned: its header names a transient and its flags
    do not say ``nocompression``. True when the header cannot be read, so a
    caller that must know decodes the file to find out.

    A pre-check, on purpose apart from ``result_observations.compressed_transient``,
    which answers for a decoded plot: this one reads the first header alone,
    before anything is decoded, and errs toward True, so a recipe that reads
    only the log decodes the raw only where it may need to."""
    fields = _first_header_fields(path)
    if fields is None:
        return True
    return (
        plot_analysis(fields.get("plotname", ""), "") == "transient"
        and "nocompression" not in fields.get("flags", "").lower().split()
    )


# ---------------------------------------------------------------------------
# How far a stopped run got
# ---------------------------------------------------------------------------

#: Header text by character width: every raw header is ASCII or UTF-16LE.
#: ``surrogatepass`` round-trips any UTF-16 code unit, and latin-1 any byte, so
#: re-encoding a decoded prefix gives its byte length exactly.
_RAW_CODECS = {1: "latin-1", 2: "utf-16-le"}
#: Bytes one plot header may take before the reader stops looking for its end.
#: A header is a few lines plus one per variable, so this is far past any deck.
#: Read in small chunks: a running job's cases are read on every status call,
#: and a typical header ends inside the first one.
_PARTIAL_HEADER_CAP = 16 * 1024 * 1024
_PARTIAL_READ_CHUNK = 8 * 1024
#: ASCII data has no fixed record size, so its last point is found by reading
#: the end of the file: a window sized for two points of the plot's variables,
#: grown until it holds a complete one.
_ASCII_TAIL_START = 4 * 1024
_ASCII_TAIL_PER_VARIABLE = 128
_ASCII_TAIL_CAP = 16 * 1024 * 1024
#: Bytes of a finished ASCII plot searched, a block at a time, for the plot
#: after it; past this the count is reported as unknown.
_ASCII_SKIP_BLOCK = 1024 * 1024
_ASCII_SKIP_CAP = 8 * 1024 * 1024
_RE_DATA_START = re.compile(r"(?im)^(binary|values):[ \t]*\r?\n")


@dataclass(frozen=True)
class PartialRawProgress:
    """How far a raw file got, counted from the bytes on disk.

    ``plot`` and ``axis`` name the plot that was being written when the file
    ended (a file can hold finished plots before it) and its swept variable;
    ``axis`` is None for a plot with no sweep, such as an operating point.
    ``points`` counts complete points of that plot, or is None when the
    layout does not allow counting them. ``last_axis_value`` is the axis value
    of the last complete point in deck coordinates, None when there is no
    complete point or no axis. ``header_complete`` is False when the file ends
    before the plot's data section begins. ``stepped`` is the header's own
    flag: the axis restarts at every ``.step``, so the last value is a position
    within the current step.
    """

    raw_bytes: int
    header_complete: bool
    plot: str | None
    axis: str | None
    points: int | None
    last_axis_value: float | None
    stepped: bool
    #: Where :func:`cut_partial_raw` cuts the file. None when it cannot: the
    #: plot's data is text or is stored axis first (``fastaccess``), another
    #: simulator wrote it, or it holds no point to keep.
    cut: _Cut | None = field(default=None, repr=False, compare=False)
    #: The position in the file of the plot it ends in, as a read's
    #: ``plot_index`` names it.
    plot_index: int = 0
    #: Whether a read of the file takes the points counted here; None where
    #: it was not asked (``as_read``).
    read_takes: bool | None = None
    #: The count the plot's own header declares.
    declared_points: int | None = None


@dataclass(frozen=True)
class _Cut:
    """The plot a raw ends in, cut to the points it keeps: the byte offsets of
    the plot's header, of its data, and of the end of its last kept point, and
    that point's axis value in deck coordinates."""

    width: int
    plot_start: int
    data_start: int
    data_end: int
    points: int
    last_axis_value: float | None


@dataclass(frozen=True)
class _PlotHeader:
    fields: dict[str, str]
    variables: list[str]
    #: Each variable's declared type, in the order of ``variables``.
    types: list[str]
    data_start: int | None
    data_kind: str | None

    @property
    def first_type(self) -> str:
        """The first variable's declared type: what says whether it is an axis."""
        return self.types[0] if self.types else ""


def read_partial_raw_progress(
    path: Path, dialect: str | None = None, *, as_read: bool = False
) -> PartialRawProgress | None:
    """Count what a raw file holds without trusting its declared point count.

    A simulator writes the header first, points as it solves them, and the
    ``No. Points`` count only when a plot ends. A run killed part way leaves
    the count at 0 (ngspice pads it with spaces to patch in place), and
    spicelib rejects that file outright, or fails a short read when the count
    runs past the data. So the count here comes from the data itself: complete
    fixed-size records for a ``Binary:`` plot, and the last complete point in
    the tail of a ``Values:`` plot.

    Records follow spicelib's ``PlotData`` layout: every value is a double
    except LTspice, which stores values as 4-byte floats unless the header
    flags ``double``, keeps the axis a double, and writes the whole AC record,
    axis included, as complex. A complete plot followed by another (ngspice
    writes one per analysis, so ``.op`` then ``.tran`` is two) is stepped over
    by its declared count, and the plot reported is the one the file ends in.

    ``dialect`` names the simulator when the header does not: ngspice before
    version 44 writes no ``Command:`` line. A UTF-16 header is LTspice's.

    ``as_read`` asks it of a run that has ended, as a read of the file by its
    path would find it: ``points`` are the points such a read takes, with
    ``read_takes`` True, or, with it False, those the file holds and the read
    refuses because their count was not written (``readable_points``, and the
    preflight's refusal of a later plot that declares none). ``points`` is
    None where the bytes of a plot whose count is 0 hold another plot, and
    where the read refuses the file for a plot before the one it ends in, or
    for that one while an earlier plot holds points. This searches every byte
    after a plot whose count is 0, so a job that still runs is read without it.

    Raises FileNotFoundError when there is no file; returns None when the file
    is unreadable or not a raw.
    """
    try:
        with path.open("rb") as handle:
            # Sized through the open handle rather than by path, so the count
            # and every read come from one view of a file the simulator may
            # still be writing.
            size = handle.seek(0, os.SEEK_END)
            handle.seek(0)
            magic = handle.read(len(_RAW_HEADER_UTF16[0]))
            if magic.startswith(_RAW_HEADER_UTF16):
                width = 2
            elif magic.startswith(_RAW_HEADER_ASCII):
                width = 1
            else:
                return None
            offset = 0
            #: The count each plot stepped over declares.
            before: list[int] = []
            while True:
                header = _read_plot_header(handle, offset, width)
                following = _progress_of_plot(
                    handle, header, offset, size, width, dialect, as_read=as_read
                )
                if isinstance(following, int):
                    opened = _plot_opened(handle, following, size)
                    if opened is None:
                        return None
                    before.append(_int_field(header.fields, "no. points"))
                    offset, width = opened
                    continue
                if following is None:
                    return None
                found = replace(
                    following,
                    plot_index=len(before),
                    declared_points=_int_field(header.fields, "no. points"),
                )
                return _as_the_file_is_read(found, header, before) if as_read else found
    except FileNotFoundError:
        raise
    except OSError:
        return None


def _as_the_file_is_read(
    found: PartialRawProgress, header: _PlotHeader, before: list[int]
) -> PartialRawProgress:
    """``found``, the progress of the plot a file ends in, with what the
    plots ``before`` it (the count each declares) make of a read of the whole
    file: the preflight refuses a file with a plot that declares no point, but
    for a first plot whose records it counts."""
    refused_before = bool(found.points) and 0 in before
    empty_after_points = found.points == 0 and any(before)
    if refused_before or empty_after_points:
        return replace(found, points=None, last_axis_value=None, read_takes=False)
    if before and _int_field(header.fields, "no. points") == 0:
        return replace(found, read_takes=False)
    return found


def result_digest(
    path: Path,
    dialect: str | None = None,
    *,
    limits: RawLimits,
    deadline: float,
) -> str | None:
    """A digest of what a finished raw file computed: each plot's name,
    variables and points, and nothing else of its headers.

    Two runs whose results are the same numbers digest the same, though each
    header carries the date it was written (one per plot in an ngspice file)
    and the deck's path. A complex axis keeps its real part only where its
    imaginary part is one no simulator computed
    (``result_kinds.imaginary_not_data``): ngspice-42 writes the imaginary part
    of an AC frequency from memory it never set, so two runs of one deck
    differ there (recorded: ``tests/fixtures/ngspice_ac_rerun``, ``.ac`` and
    ``.sp``); an axis whose imaginary part can be a coordinate keeps both
    parts, and so does a ``.pz`` plot's first variable, a pole, not an axis. None when the file is not a raw
    this reader can walk to its end: a plot whose point count was never
    written (ngspice writes it when the plot ends), a plot cut short, bytes
    after the last plot that start no plot, or an ASCII plot in a UTF-16 file.
    A file that lost whole plots off its end, or whose count kept pace with
    the points written before a kill, reads as finished: only the run's
    outcome tells those apart, and the runner digests only runs that ended
    without an error.

    None as well when the read would pass a limit: a file larger than
    ``limits.input_bytes``, an ASCII line longer than ``limits.line_bytes``,
    or ``deadline`` (a ``time.monotonic()`` value) reached before a read.

    Every other read of a raw's data goes through the parser process
    (``parser_service.load_artifacts_sync``). This one may run in the server
    process because it streams and calls no decoder: it holds one read at a
    time, of at most 1 MiB or one binary record, one ASCII line of at most
    ``limits.line_bytes``, or one plot header of at most
    ``_PARTIAL_HEADER_CAP`` bytes.
    """
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            if size > limits.input_bytes:
                return None
            handle.seek(0)
            magic = handle.read(len(_RAW_HEADER_UTF16[0]))
            if magic.startswith(_RAW_HEADER_UTF16):
                width = 2
            elif magic.startswith(_RAW_HEADER_ASCII):
                width = 1
            else:
                return None
            offset = 0
            while True:
                if time.monotonic() >= deadline:
                    return None
                header = _read_plot_header(handle, offset, width)
                points = _int_field(header.fields, "no. points")
                n_vars = _int_field(header.fields, "no. variables") or len(header.variables)
                if header.data_start is None or points < 1 or n_vars < 1:
                    return None
                digest.update(
                    "\0".join((header.fields.get("plotname", ""), *header.variables, "")).encode(
                        "utf-8", errors="surrogatepass"
                    )
                )
                if header.data_kind == "values":
                    end = _digest_ascii_points(
                        handle, header, width, points, n_vars, digest, limits, deadline
                    )
                else:
                    end = _digest_binary_points(
                        handle, header, width, dialect, points, digest, size, deadline
                    )
                if end is None:
                    return None
                end = _next_plot(handle, end, size, width, deadline)
                if end is None:
                    return None
                if end >= size:
                    return digest.hexdigest()
                opened = _plot_opened(handle, end, size)
                if opened is None:
                    return None
                offset, width = opened
    except OSError:
        return None


def _has_sampled_axis(header: _PlotHeader) -> bool:
    """Whether a plot's first variable is the axis its points are sampled on:
    one it declares a ``frequency`` (an ngspice ``.sp`` plot's included, which
    ``plot_analysis`` does not name), or one a full read takes as its axis
    (``result_kinds.sampled_axis``). A ``.pz`` plot's first variable is a pole."""
    if not header.variables:
        return False
    if header.first_type.lower() == "frequency":
        return True
    analysis = plot_analysis(header.fields.get("plotname") or "", header.first_type)
    return sampled_axis(analysis, header.first_type) is not None


_DIGEST_READ = 1 << 20


def _digest_binary_points(
    handle: Any,
    header: _PlotHeader,
    width: int,
    dialect: str | None,
    points: int,
    digest: Any,
    size: int,
    deadline: float,
) -> int | None:
    """Feed a ``Binary:`` plot's points to ``digest``; where its data ends, or
    None when the file holds fewer than the header declares or ``deadline``
    comes first."""
    assert header.data_start is not None
    record, axis_size, complex_values = _binary_layout(header, width, dialect)
    if header.data_start + points * record > size:
        return None
    imaginary_axis = complex_values and axis_size == 16 and _has_sampled_axis(header)
    fast = "fastaccess" in header.fields.get("flags", "").lower().split()
    if fast:
        # The axis is read twice, a chunk at a time: whether its imaginary
        # part is data is a question about every point, and it decides what
        # the first chunk feeds.
        per_chunk = _DIGEST_READ // axis_size
        real_only = imaginary_axis
        if imaginary_axis:
            handle.seek(header.data_start)
            for count in _chunk_counts(points, per_chunk):
                if time.monotonic() >= deadline:
                    return None
                axis = handle.read(count * axis_size)
                if len(axis) != count * axis_size:
                    return None
                if not imaginary_not_data(np.frombuffer(axis, dtype="<f8")[1::2]):
                    real_only = False
                    break
        handle.seek(header.data_start)
        for count in _chunk_counts(points, per_chunk):
            if time.monotonic() >= deadline:
                return None
            axis = handle.read(count * axis_size)
            if len(axis) != count * axis_size:
                return None
            if real_only:
                axis = np.frombuffer(axis, dtype=np.uint8).reshape(count, 16)[:, :8].tobytes()
            digest.update(axis)
        remaining = points * (record - axis_size)
        while remaining > 0:
            if time.monotonic() >= deadline:
                return None
            chunk = handle.read(min(remaining, _DIGEST_READ))
            if not chunk:
                return None
            digest.update(chunk)
            remaining -= len(chunk)
        return header.data_start + points * record
    handle.seek(header.data_start)
    for count in _chunk_counts(points, max(1, _DIGEST_READ // record)):
        if time.monotonic() >= deadline:
            return None
        chunk = handle.read(count * record)
        if len(chunk) != count * record:
            return None
        if imaginary_axis:
            rows = np.frombuffer(chunk, dtype=np.uint8).reshape(count, record)
            if imaginary_not_data(rows[:, 8:16].copy().view("<f8")):
                chunk = np.concatenate((rows[:, :8], rows[:, 16:]), axis=1).tobytes()
        digest.update(chunk)
    return header.data_start + points * record


def _chunk_counts(points: int, per_chunk: int) -> Iterator[int]:
    """The point counts of the reads that cover ``points`` points, at most
    ``per_chunk`` each."""
    left = points
    while left > 0:
        count = min(left, per_chunk)
        yield count
        left -= count


def _digested_axis(token: bytes) -> bytes:
    """An ASCII point's axis value as the digest reads it: its real part when
    its imaginary part is one no simulator computed
    (``result_kinds.imaginary_not_data``), and whole otherwise."""
    real, comma, imaginary = token.partition(b",")
    try:
        if comma and imaginary_not_data(float(imaginary)):
            return real
    except ValueError:
        pass
    return token


def _digest_ascii_points(
    handle: Any,
    header: _PlotHeader,
    width: int,
    points: int,
    n_vars: int,
    digest: Any,
    limits: RawLimits,
    deadline: float,
) -> int | None:
    """Feed a ``Values:`` plot's points to ``digest``, a complex axis as
    :func:`_digested_axis` reads it; where its data ends, or None when it ends
    early, a line is longer than ``limits.line_bytes`` or ``deadline`` comes
    first."""
    if width != 1 or header.data_start is None:
        return None
    axis_only = _has_sampled_axis(header)
    cap = limits.line_bytes

    def line() -> bytes | None:
        if time.monotonic() >= deadline:
            return None
        read = handle.readline(cap + 1)
        if len(read) > cap or not read.endswith(b"\n"):
            return None
        return read

    handle.seek(header.data_start)
    for _ in range(points):
        first = line()
        if first is None:
            return None
        index, tab, axis = first.partition(b"\t")
        if not tab or not index.strip():
            return None
        digest.update((_digested_axis(axis) if axis_only else axis).strip() + b"\n")
        for _ in range(n_vars - 1):
            value = line()
            if value is None or not value.strip():
                return None
            digest.update(value.strip() + b"\n")
    return handle.tell()


# What a writer leaves between plots and after the last, a unit at a time.
_PADDING_BYTES = b"\n\r \x00"
_PADDING_LOW = b"\n\r "


def _next_plot(handle: Any, end: int, size: int, width: int, deadline: float) -> int | None:
    """Where the plot after one ending at ``end`` starts, past blank lines, or
    ``size`` at the end of the file; None for bytes that start no plot or when
    ``deadline`` comes first.

    Padding is a run of units, each ``\\n``, ``\\r``, a space or (in a
    one-byte file) NUL, in the file's code-unit width; a lone byte of those at
    the end of a UTF-16 file counts too. It is read a block at a time."""
    position = end
    while position < size:
        if time.monotonic() >= deadline:
            return None
        handle.seek(position)
        block = handle.read(min(_DIGEST_READ, size - position))
        if not block:
            return size
        if width == 1:
            skipped = len(block) - len(block.lstrip(_PADDING_BYTES))
        else:
            whole = len(block) - len(block) % 2
            low, high = block[0:whole:2], block[1:whole:2]
            units = min(
                len(low) - len(low.lstrip(_PADDING_LOW)), len(high) - len(high.lstrip(b"\x00"))
            )
            skipped = 2 * units
            if skipped == whole < len(block) and block[-1] in _PADDING_BYTES:
                skipped = len(block)
        if skipped < len(block):
            stop = position + skipped
            return stop if plot_opening_at(handle, stop, size) is not None else None
        position += len(block)
    return size


def points_reached(points: int | None, axis: str | None, last_axis_value: float | None) -> str:
    """How far a raw's points reach, as a phrase for a detail:
    ``40 points, the last at time = 0.039``."""
    if points is None:
        phrase = "a number of points that could not be counted"
    else:
        phrase = f"{points} point{'' if points == 1 else 's'}"
    if axis is not None and last_axis_value is not None:
        phrase += f", the last at {axis} = {last_axis_value:g}"
    return phrase


def _read_plot_header(
    handle: Any, offset: int, width: int, cap: int = _PARTIAL_HEADER_CAP
) -> _PlotHeader:
    """Read one plot header from ``offset``, up to the line that starts its
    data, reading at most ``cap`` bytes."""
    codec = _RAW_CODECS[width]
    decoder = codecs.getincrementaldecoder(codec)(errors="surrogatepass")
    handle.seek(offset)
    text = ""
    consumed = 0
    while consumed < cap:
        chunk = handle.read(_PARTIAL_READ_CHUNK)
        if not chunk:
            break
        consumed += len(chunk)
        searched = len(text)
        text += decoder.decode(chunk)
        # Back up by the marker's length: it may straddle two chunks.
        match = _RE_DATA_START.search(text, max(0, searched - 16))
        if match is not None:
            prefix = text[: match.end()].encode(codec, errors="surrogatepass")
            fields, variables, types = _parse_plot_header(
                _header_text(text[: match.start()], width)
            )
            return _PlotHeader(
                fields, variables, types, offset + len(prefix), match.group(1).lower()
            )
    fields, variables, types = _parse_plot_header(_header_text(text, width))
    return _PlotHeader(fields, variables, types, None, None)


def _header_runs_into_another(handle: Any, offset: int, data_start: int, width: int) -> bool:
    """Whether the header read from ``offset`` to ``data_start`` holds the
    title of another plot after its ``Variables:`` line. ngspice stops the
    header of a plot with no point there, naming no variable, and writes the
    plot of its next analysis right after it (``ngspice_runs/tranopfail``)."""
    handle.seek(offset)
    text = handle.read(data_start - offset).decode(_RAW_CODECS[width], errors="surrogatepass")
    return "\nTitle:" in text.partition("\nVariables:")[2]


def _header_text(text: str, width: int) -> str:
    """A plot header held as ``_RAW_CODECS[width]`` reads it, as the full
    reader reads it (``raw_header.header_text_codec``): an 8-bit header as a
    deck of the same bytes reads, judged by its complete lines. A caller
    that holds only the start of a longer header judges that start, where the
    full reader judges the whole header, so the two can differ only in a
    header whose first non-UTF-8 byte lies past the text held here."""
    if width == 2:
        return text
    data = text.encode("latin-1")
    return data.decode(eight_bit_codec(data[: data.rfind(b"\n") + 1], "utf-8"), errors="replace")


def _parse_plot_header(text: str) -> tuple[dict[str, str], list[str], list[str]]:
    """Header fields keyed in lower case, the variable names in order, and
    each one's declared type (empty where the line declares none)."""
    fields: dict[str, str] = {}
    variables: list[str] = []
    types: list[str] = []
    in_variables = False
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if in_variables:
            parts = line.lstrip().split("\t")
            if len(parts) >= 2:
                types.append(parts[2] if len(parts) >= 3 else "")
                variables.append(parts[1])
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip().lstrip("\ufeff").lower()
        if key == "variables":
            in_variables = True
            continue
        fields.setdefault(key, value.strip())
    return fields, variables, types


def _int_field(fields: dict[str, str], key: str) -> int:
    try:
        return int(fields.get(key, "").strip() or 0)
    except ValueError:
        return 0


def _command_names_writer(fields: dict[str, str]) -> bool:
    """Whether a plot header's own ``Command:`` names the simulator that wrote it."""
    try:
        return command_writer(fields.get("command", "")) is not None
    except RawDialectError:
        return False


def _raw_writer(fields: dict[str, str], width: int, dialect: str | None) -> str:
    """The simulator that wrote a plot, from its header before any hint.

    The ``Command`` field is read as the full reader reads it
    (``raw_header.command_writer``). One that names no writer, or more than
    one, leaves the hint and the file's encoding to decide, since a progress
    read refuses nothing.
    """
    try:
        writer = command_writer(fields.get("command", ""))
    except RawDialectError:
        writer = None
    if writer is not None:
        return writer
    if width == 2:
        return "ltspice"
    return dialect or "ngspice"


def _binary_layout(header: _PlotHeader, width: int, dialect: str | None) -> tuple[int, int, bool]:
    """A ``Binary:`` plot's record size, its axis's size and whether its values
    are complex, as spicelib's ``PlotData`` lays a record out: every value a
    double except LTspice, which stores 4-byte floats unless the header flags
    ``double`` and keeps the axis a double, and writes the whole AC record,
    axis included, as complex."""
    fields = header.fields
    flags = fields.get("flags", "").lower().split()
    analysis = plot_analysis(fields.get("plotname") or "", header.first_type)
    writer = _raw_writer(fields, width, dialect)
    complex_values = "complex" in flags or analysis == "ac"
    if complex_values:
        value_size = 16
    elif writer != "ltspice" or "double" in flags:
        value_size = 8
    else:
        value_size = 4
    axis_size = 8 if value_size == 4 or (complex_values and writer == "qspice") else value_size
    n_vars = _int_field(fields, "no. variables") or len(header.variables)
    return axis_size + (n_vars - 1) * value_size, axis_size, complex_values


def _progress_of_plot(
    handle: Any,
    header: _PlotHeader,
    offset: int,
    size: int,
    width: int,
    dialect: str | None,
    *,
    as_read: bool = False,
) -> PartialRawProgress | int | None:
    """This plot's progress, or the offset of the plot that follows it.
    ``offset`` is where this plot's header starts. ``as_read``:
    :func:`read_partial_raw_progress`."""
    fields = header.fields
    plot = fields.get("plotname") or None
    flags = fields.get("flags", "").lower().split()
    # Read as a full read reads the plot (result_kinds.sampled_axis): a stepped
    # one-frequency .ac stores a step's parameter first, not a frequency.
    analysis = plot_analysis(plot or "", header.first_type)
    has_axis = bool(header.variables) and sampled_axis(analysis, header.first_type) is not None
    axis = header.variables[0] if has_axis else None

    def progress(
        points: int | None,
        last: float | None,
        cut: _Cut | None = None,
        *,
        taken: bool = False,
    ) -> PartialRawProgress:
        return PartialRawProgress(
            raw_bytes=size,
            header_complete=header.data_start is not None,
            plot=plot,
            axis=axis,
            points=points,
            last_axis_value=_deck_axis_value(last, header) if axis else None,
            stepped="stepped" in flags,
            cut=cut,
            read_takes=taken if as_read else None,
        )

    if header.data_start is None:
        return progress(0, None)
    if as_read and _header_runs_into_another(handle, offset, header.data_start, width):
        return progress(None, None)
    n_vars = _int_field(fields, "no. variables") or len(header.variables)
    if n_vars < 1:
        return None
    declared = _int_field(fields, "no. points")

    if header.data_kind == "values":
        if declared > 0 and width == 1:
            end = _ascii_plot_end(
                handle, header.data_start, size, cap=size if as_read else _ASCII_SKIP_CAP
            )
            if end is None:
                # The plot this file ends in is out of reach; its lines would
                # be read with this plot's variable count.
                return progress(None, None)
            if end < size:
                return end
        elif as_read and _plot_opened(handle, header.data_start, size) is not None:
            return header.data_start
        elif as_read and plot_opens_in(handle, header.data_start, size):
            return progress(None, None)
        held, last = _ascii_last_point(handle, header.data_start, size, width, n_vars)
        return progress(held, last, taken=declared > 0 and held == declared)

    writer = _raw_writer(fields, width, dialect)
    record, axis_size, _complex = _binary_layout(header, width, dialect)
    on_disk = (size - header.data_start) // record
    # The points a read of the file reads are the points the cut keeps, and
    # where the next plot starts is the same rule's answer.
    readable = readable_points(
        handle,
        data_start=header.data_start,
        size=size,
        dialect=writer,
        storage="binary",
        order="trace" if "fastaccess" in flags else "point",
        declared=declared,
        record_bytes=record,
        cut=True,
    )
    if isinstance(readable, ReadablePoints) and readable.next_plot is not None:
        return readable.next_plot
    if as_read:
        read = readable_points(
            handle,
            data_start=header.data_start,
            size=size,
            dialect=writer,
            storage="binary",
            order="trace" if "fastaccess" in flags else "point",
            declared=declared,
            record_bytes=record,
            header_names_writer=_command_names_writer(fields),
        )
        if read is None:
            return progress(0, None) if size == header.data_start else progress(None, None)
        points = read.points if isinstance(read, ReadablePoints) else on_disk
        if points == 0:
            return progress(0, None)
        step = axis_size if "fastaccess" in flags else record
        handle.seek(header.data_start + (points - 1) * step)
        stored = handle.read(axis_size)
        if len(stored) < axis_size:
            return progress(None, None)
        return progress(
            points, _stored_axis_value(stored), taken=isinstance(read, ReadablePoints)
        )
    # Every complete record counts, even past a nonzero declared count: LTspice
    # rewrites that count only now and then while it runs, so a killed run's
    # header lags the records behind it.
    points = on_disk
    if points == 0:
        return progress(0, None)
    cut = None
    if "fastaccess" in flags:
        # Axis first, as one contiguous block; only a finished plot is converted.
        at = header.data_start + (points - 1) * axis_size
    else:
        at = header.data_start + (points - 1) * record
        kept = readable.points if isinstance(readable, ReadablePoints) else 0
        if kept > 0:
            handle.seek(header.data_start + (kept - 1) * record)
            stored = handle.read(axis_size)
            kept_last = (
                _deck_axis_value(_stored_axis_value(stored), header)
                if axis and len(stored) == axis_size
                else None
            )
            end = header.data_start + kept * record
            cut = _Cut(width, offset, header.data_start, end, kept, kept_last)
    handle.seek(at)
    value = handle.read(axis_size)
    if len(value) < axis_size:
        return progress(None, None)
    return progress(points, _stored_axis_value(value), cut)


def _stored_axis_value(stored: bytes) -> float | None:
    """One stored axis value: a double, or a complex one, its real part first,
    read as ``result_kinds.axis_coordinates`` reads an axis; None for one whose
    imaginary part can be a coordinate."""
    if len(stored) == 16:
        real, imaginary = struct.unpack("<dd", stored)
        return real if imaginary_not_data(imaginary) else None
    return struct.unpack("<d", stored[:8])[0]


#: The header line that declares a plot's point count, and its value field.
_RE_POINT_COUNT = re.compile(r"(?im)^No\. Points:([^\r\n]*)")
#: Bytes copied at a time when a raw is cut by copying.
_CUT_COPY_CHUNK = 1024 * 1024


def cut_partial_raw(path: Path, dialect: str | None = None) -> PartialRawProgress | None:
    """Cut a stopped run's raw to the points a full load can read.

    A stopped run's raw ends part way through a point, and its header's point
    count is 0 (ngspice) or lags the points written (LTspice); a full load
    refuses both. The cut file keeps every plot before the one the run was
    writing as it was, and of that plot the points LTspice's own reader would
    read of an LTspice file, as many as its count declares, or every complete
    point of an ngspice file, under a count of exactly those points. Returns
    what the cut file holds, or None, leaving the file as it was, when it
    cannot be cut (see :attr:`PartialRawProgress.cut`) or the header declares
    no count to set.

    Both simulators leave room around the count to patch it where it stands,
    so the file is truncated after its last kept point and the count written
    in place: a file left between the two steps has the lagging count a
    stopped run has. A count too wide for its field is written to a copy that
    is moved over the file. Raises FileNotFoundError when there is no file.
    """
    progress = read_partial_raw_progress(path, dialect)
    cut = progress.cut if progress is not None else None
    if progress is None or cut is None:
        return None
    codec = _RAW_CODECS[cut.width]
    with path.open("rb") as source:
        source.seek(cut.plot_start)
        header = source.read(cut.data_start - cut.plot_start).decode(codec, errors="surrogatepass")
    field = _RE_POINT_COUNT.search(header)
    if field is None:
        return None
    count = str(cut.points)
    before, after = header[: field.start(1)], header[field.end(1) :]
    width = field.end(1) - field.start(1)
    if len(count) < width:
        at = cut.plot_start + len(before.encode(codec, errors="surrogatepass"))
        with path.open("r+b") as raw:
            raw.truncate(cut.data_end)
            raw.seek(at)
            raw.write(count.rjust(width).encode(codec))
        size = cut.data_end
    else:
        patched = f"{before} {count}{after}".encode(codec, errors="surrogatepass")
        # The source, opened second, closes before the copy is moved over it,
        # which Windows refuses while a handle is open.
        with (
            atomic_write(path, mode="wb", encoding=None, durable=False) as out,
            path.open("rb") as source,
        ):
            _copy_bytes(source, out, 0, cut.plot_start)
            out.write(patched)
            _copy_bytes(source, out, cut.data_start, cut.data_end - cut.data_start)
        size = cut.plot_start + len(patched) + cut.data_end - cut.data_start
    return replace(
        progress, raw_bytes=size, points=cut.points, last_axis_value=cut.last_axis_value, cut=None
    )


def _copy_bytes(source: Any, out: Any, start: int, length: int) -> None:
    source.seek(start)
    while length > 0:
        chunk = source.read(min(_CUT_COPY_CHUNK, length))
        if not chunk:
            raise OSError("the raw ended before the bytes it was read to hold")
        out.write(chunk)
        length -= len(chunk)


def _plot_opened(handle: Any, offset: int, size: int) -> tuple[int, int] | None:
    """Where the header of the plot that opens at ``offset`` starts, past
    any byte-order mark, and its code-unit width, as
    ``raw_header.plot_opening_at`` finds the plot; None for a plot in UTF-16
    big-endian, which this reader does not read, or for none."""
    opening = plot_opening_at(handle, offset, size)
    if opening is None or opening[1] == "utf-16-be":
        return None
    bom, encoding = opening
    return offset + bom, 2 if encoding == "utf-16-le" else 1


def _ascii_plot_end(
    handle: Any, data_start: int, size: int, *, cap: int = _ASCII_SKIP_CAP
) -> int | None:
    """Where a finished ASCII plot's data ends: the next plot's offset, or ``size``.

    None when ``cap`` bytes were searched first. Searched a block at a time for the
    next ``Title:`` line, so the scan runs in C rather than line by line.
    """
    marker = b"\n" + _RAW_HEADER_ASCII
    handle.seek(data_start)
    position = data_start
    carry = b""
    while position - data_start < cap:
        block = handle.read(min(_ASCII_SKIP_BLOCK, cap - (position - data_start)))
        if not block:
            return size
        found = (carry + block).find(marker)
        if found >= 0:
            return position - len(carry) + found + 1
        # Keep enough of this block to find a marker that straddles the next.
        carry = block[-(len(marker) - 1) :]
        position += len(block)
    return None


def _ascii_last_point(
    handle: Any,
    data_start: int,
    size: int,
    width: int,
    n_vars: int,
) -> tuple[int | None, float | None]:
    """The point count and axis value of the last complete ASCII point.

    ``(0, None)`` when the data holds no complete point; ``(None, None)`` when
    the last one could not be found within the read cap or the data does not
    have the shape of raw values.
    """
    codec = _RAW_CODECS[width]
    window = _ASCII_TAIL_START + _ASCII_TAIL_PER_VARIABLE * n_vars
    while True:
        start = max(data_start, size - window)
        start += (start - data_start) % width
        handle.seek(start)
        text = handle.read(size - start).decode(codec, errors="replace")
        lines = text.split("\n")
        # The last element is the unterminated remainder of a line the
        # simulator was writing, or empty after the final newline.
        lines.pop()
        if start > data_start and lines:
            lines.pop(0)
        try:
            found = _last_complete_ascii_point(lines, n_vars)
        except ValueError:
            return None, None
        if found is not None:
            return found
        if start == data_start:
            return 0, None
        if window >= _ASCII_TAIL_CAP:
            return None, None
        window *= 4


def _last_complete_ascii_point(lines: list[str], n_vars: int) -> tuple[int, float | None] | None:
    """Walk back to the last point with all its values; None when not in these lines.

    A point is an index line (``<n>`` then the axis value) followed by one line
    per remaining variable. Raises ValueError on a line that fits neither shape.
    """
    values_after = 0
    for line in reversed(lines):
        tokens = line.split()
        if not tokens:
            continue
        if len(tokens) >= 2 and tokens[0].isdigit():
            if values_after == n_vars - 1:
                return int(tokens[0]) + 1, _ascii_axis_value(tokens[1])
            values_after = 0
            continue
        if len(tokens) != 1:
            raise ValueError(f"not a raw value line: {line[:80]!r}")
        values_after += 1
    return None


def _ascii_axis_value(token: str) -> float | None:
    """An ASCII point's axis value, ``real`` or ``real,imaginary``, read as
    ``result_kinds.axis_coordinates`` reads an axis; None for one that is not
    a number or whose imaginary part can be a coordinate."""
    real, comma, imaginary = token.partition(",")
    try:
        if comma and not imaginary_not_data(float(imaginary)):
            return None
        return float(real)
    except ValueError:
        return None


def _deck_axis_value(value: float | None, header: _PlotHeader) -> float | None:
    """A stored axis value in the coordinates the deck and every reader use:
    a transient's time corrected as a full load corrects it
    (``decoded_raw.deck_time``), any other axis as stored. None for a value,
    or a time ``Offset:``, that is not a finite number.
    """
    if value is None or not math.isfinite(value):
        return None
    fields = header.fields
    try:
        offset = time_offset(fields.get("plotname", ""), header.first_type, fields.get("offset"))
    except ValueError:
        return None
    if offset is None:
        return value
    return float(deck_time(np.asarray(value), offset))
