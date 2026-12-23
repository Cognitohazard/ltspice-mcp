"""Fully resident RAW plots, with header facts separate from physical meaning.

The decoder transfers ownership of unrebased, full-length NumPy arrays in
header-variable order. It must not retain writable aliases. Construction marks
these arrays read-only without copying. Only transient coordinate correction
can allocate a replacement; every accessor then uses that same corrected axis.
This module neither reads files nor constructs third-party readers.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ltspice_mcp.errors import NoAxisError, ResultError
from ltspice_mcp.lib.device_names import fold_name
from ltspice_mcp.lib.experiment_types import CaseSteps
from ltspice_mcp.lib.log_pairing import LogPairing
from ltspice_mcp.lib.raw_header import RawPlotHeader
from ltspice_mcp.lib.result_kinds import (
    Analysis,
    axis_coordinates,
    header_analysis,
    kind_named,
    plot_analysis,
    sampled_axis,
    step_variables,
    stepped_kind,
)
from ltspice_mcp.lib.step_values import steps_with
from ltspice_mcp.lib.trace_names import declared, is_input_noise

if TYPE_CHECKING:
    from ltspice_mcp.lib.decoded_log import DecodedLog

StepValue = str | int | float
Representation = Literal["real", "complex"]
StepStatus = Literal["unstepped", "matched", "unresolved", "mismatch", "log_of_other_run"]
Monotonicity = Literal["nondecreasing", "nonincreasing", "constant", "nonmonotonic", "unknown"]


class RawTrace(Protocol):
    """Trace metadata and numeric access required by shared numerical helpers."""

    @property
    def name(self) -> str: ...

    @property
    def whattype(self) -> str: ...

    def get_wave(self, step: int = 0) -> NDArray: ...


class RawData(Protocol):
    """Reader access used by numerical helpers, independent of plot descriptors.

    Structural typing also accepts the reader stubs numeric tests use. Implementing
    this interface alone does not establish residency or parser safety; the
    production loader supplies those guarantees through DecodedRaw.
    """

    @property
    def dialect(self) -> str | None: ...

    @property
    def steps(self) -> Sequence[Mapping[str, Any]] | None: ...

    @property
    def raw_params(self) -> Mapping[str, Any]: ...

    def get_raw_property(self, property_name: str | None = None) -> Any: ...

    def get_trace_names(self) -> list[str]: ...

    def get_trace(self, trace_ref: str | int) -> RawTrace: ...

    def get_wave(self, trace_ref: str | int, step: int = 0) -> NDArray: ...

    def get_axis(self, step: int = 0) -> NDArray | list[float]: ...

    def get_steps(self, **kwargs: StepValue) -> Sequence[int]: ...


@dataclass(frozen=True)
class TraceDescriptor:
    name: str
    declared_type: str
    representation: Representation
    unit: str | None
    unit_evidence: str | None
    normalization: str | None


@dataclass(frozen=True)
class AxisDescriptor:
    trace_index: int
    name: str
    declared_type: str
    unit: str | None
    quantity: str
    convention: str
    real_coordinates: bool
    monotonicity: Monotonicity
    time_offset: float


@dataclass(frozen=True)
class StepDescriptor:
    index: int
    parameters: tuple[tuple[str, StepValue], ...]


@dataclass(frozen=True)
class PlotDescriptor:
    snapshot_id: str
    plot_index: int
    original_plot_name: str
    analysis: Analysis
    layout: Literal["sampled", "table"]
    axis: AxisDescriptor | None
    traces: tuple[TraceDescriptor, ...]
    steps: tuple[StepDescriptor, ...]
    completeness: Literal["complete", "step_metadata_missing"]
    dialect: str
    dialect_evidence: tuple[str, ...]
    step_status: StepStatus = "unstepped"
    #: The kind of stepped result the plot is (``result_kinds``), None for an
    #: unstepped plot or one no kind describes.
    stepped_kind: str | None = None
    #: The variables that hold each step's stepped values rather than a signal.
    step_variables: tuple[str, ...] = ()

    def signals(self) -> tuple[TraceDescriptor, ...]:
        """The plot's traces but those holding each step's stepped values,
        which are read from ``steps``."""
        return tuple(trace for trace in self.traces if trace.name not in self.step_variables)


#: The ``unit_evidence`` of a trace whose declared type the server does not
#: know (``trace_names.DECLARED_TYPES``): it has no unit and holds "other",
#: and says why.
UNKNOWN_DECLARED_TYPE = "declared_type_unknown"


def declared_unit(declared_type: str | None) -> str | None:
    """The SI unit of a trace's declared type (the raw header's own word for
    what it holds), or None for a type with no unit or one the server does not
    know (``trace_names.declared``). An analysis can still override a declared
    type that does not hold for what it writes (``_trace_descriptor``)."""
    known = declared(declared_type)
    return None if known is None else known[1]


_ROOT_LABEL = re.compile(r"(?:v\()?((?:pole|zero)\([0-9]+\))\)?\Z", re.I)


def _trace_descriptor(
    header: RawPlotHeader, index: int, wave: NDArray, analysis: Analysis
) -> TraceDescriptor:
    variable = header.variables[index]
    kind = variable.declared_type.lower()
    name = fold_name(variable.name)
    unit = declared_unit(kind)
    evidence = "declared_type" if unit else None
    normalization = None
    # ngspice's native analyses emit generic voltage types for derived facts.
    # TF input/output resistances and PZ Laplace roots have different dimensions.
    if analysis == "unknown":
        unit, evidence = None, None
    elif analysis == "tf":
        unit, evidence = None, None
        if header.dialect == "ngspice" and (
            "#input_impedance)" in name or name.startswith("v(output_impedance_at_")
        ):
            unit, evidence = "Ω", "ngspice:tf_resistance_label"
        elif kind == "impedance":
            unit, evidence = "Ω", "declared_type"
    elif analysis == "pz":
        unit, evidence = None, None
        if header.dialect == "ngspice" and _ROOT_LABEL.fullmatch(variable.name):
            unit, evidence = "s^-1", "ngspice:pz_laplace_root"
    elif analysis in ("sens_dc", "sens_ac") and not (analysis == "sens_ac" and index == 0):
        # cktsens.c divides the perturbed output by delta_var, without relative
        # normalization. Header labels do not establish parameter/output units.
        unit, evidence = None, None
        if header.dialect == "ngspice":
            normalization = "absolute"
    elif analysis == "noise" and is_input_noise(variable.name):
        unit, evidence = None, "input_source_unresolved"
    elif (
        analysis == "noise"
        and header.plot_name.lower() != "integrated noise"
        and index != 0
        and (quantity := declared(kind)) is not None
        and quantity[0] in ("node_voltage", "current")
    ):
        unit = "V/√Hz" if quantity[0] == "node_voltage" else "A/√Hz"
        evidence = "noise_spectral_density:declared_type"
    if unit is None and evidence is None and declared(kind) is None:
        evidence = UNKNOWN_DECLARED_TYPE
    return TraceDescriptor(
        variable.name,
        variable.declared_type,
        "complex" if np.iscomplexobj(wave) else "real",
        unit,
        evidence,
        normalization,
    )


def _step_descriptors(
    points: int, rows: Sequence[Mapping[str, StepValue]] | None, offsets: Sequence[int] | None
) -> tuple[tuple[StepDescriptor, ...], tuple[int, ...]]:
    starts = tuple(offsets) if offsets is not None else (0,)
    if (
        not starts
        or starts[0] != 0
        or any(type(s) is not int or not 0 <= s < points for s in starts)
    ):
        raise ValueError("Step starts must be integer sample offsets beginning at zero")
    if any(a >= b for a, b in pairwise(starts)):
        raise ValueError("Step starts must be strictly increasing")
    if rows is not None and len(rows) != len(starts):
        raise ValueError("Step metadata and sample offsets must have the same count")
    descriptors = []
    for index in range(len(starts)):
        parameters = tuple(rows[index].items()) if rows is not None else ()
        for key, value in parameters:
            if not isinstance(key, str) or type(value) not in (str, int, float):
                raise ValueError(
                    "Step parameters must contain string keys and plain scalar values"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Step parameters must be finite")
        descriptors.append(StepDescriptor(index, parameters))
    return tuple(descriptors), (*starts, points)


def time_offset(plot_name: str, first_type: str, offset: str | None) -> float | None:
    """Where a transient's stored time axis starts in deck time: the header's
    ``Offset`` field, which LTspice sets for ``.tran 0 <tstop> <tstart>`` and
    writes as 0 otherwise. None for a plot whose axis is not a transient's
    time, which is read as stored. The one reading of the field, for the
    decoder and for the progress reader of a running job.

    Raises:
        ValueError: The field is not a finite number.
    """
    analysis = plot_analysis(plot_name, first_type)
    if analysis != "transient" or sampled_axis(analysis, first_type) is None:
        return None
    value = float(offset if offset is not None else "0")
    if not math.isfinite(value):
        raise ValueError("Transient time offset must be finite")
    return value


def deck_time(stored: NDArray, offset: float) -> NDArray:
    """A transient's stored times in deck time. LTspice may store a time
    negated (spicelib's reader takes the absolute value of a time axis too),
    and stores a windowed run's times from 0, with its start in ``offset``."""
    corrected = np.abs(stored, dtype=np.result_type(stored.dtype, offset))
    corrected += offset
    return corrected


def transient_time_offset(header: RawPlotHeader) -> float:
    """Validate the time offset using header facts before numeric allocation;
    0 for a plot with no time axis."""
    offset = time_offset(
        header.plot_name,
        header.first_type,
        next((value for key, value in header.fields if key.lower() == "offset"), None),
    )
    return 0.0 if offset is None else offset


def _coordinate_facts(wave: NDArray, boundaries: tuple[int, ...]) -> tuple[bool, Monotonicity]:
    coordinates = axis_coordinates(wave)
    if coordinates is None or not np.all(np.isfinite(coordinates)):
        return False, "unknown"
    # Check within each step, never across the reset between steps.
    increasing, decreasing = True, True
    for start, end in pairwise(boundaries):
        values = coordinates[start:end]
        increasing &= bool(np.all(values[1:] >= values[:-1]))
        decreasing &= bool(np.all(values[1:] <= values[:-1]))
    if increasing and decreasing:
        return True, "constant"
    if increasing:
        return True, "nondecreasing"
    if decreasing:
        return True, "nonincreasing"
    return True, "nonmonotonic"


def unresolved_steps_reason(
    stepped: str | None,
    *,
    absent_log: str | None = None,
    other_run: LogPairing | None = None,
) -> str:
    """Why a stepped plot whose kind is ``stepped`` (its ``stepped_kind``)
    cannot be read a step at a time, and what to read instead, where it shows.
    ``absent_log`` names the log the read looked for beside the results file
    and did not find (``raw_parser.run_log_path``); ``other_run`` is the
    pairing of the raw and the log beside it, when that log is another run's
    (``log_pairing.pair_log``), which words why.

    The operating-point raw of a stepped ``.tran`` or ``.ac`` on LTspice 26
    is one point that does not say whose step it is.
    """
    kind = kind_named(stepped)
    if kind is not None and kind.stepping == "point_of_no_step":
        return (
            "This operating-point raw of a stepped run holds one point and does not say "
            "which step it is, as LTspice writes a stepped .tran's or .ac's .op.raw. For "
            "an operating point at each step, run .op under the same .step."
        )
    if other_run is not None:
        # Two facts, each its own sentence: why the steps cannot be told
        # apart, and what the reader can do (or, for a log a later run
        # replaced, what is not known).
        way_on = other_run.other_run_way_on()
        return (
            "Step boundaries are unresolved: the log beside this raw is another run's "
            f"({other_run.other_run_facts()}), so where each step starts was not read "
            "from it, and the raw's own restarts do not mark the steps, so this plot "
            f"supports inventory only. {way_on[0].upper()}{way_on[1:]}"
        )
    if absent_log is not None:
        return (
            "Step boundaries are unresolved: the run's log, which says where each step "
            f"starts, was looked for as {absent_log} beside the results file and is not "
            "there, and without it the steps of this plot cannot be told apart. Put the "
            "run's log there; this plot supports inventory only"
        )
    return "Step boundaries are unresolved; this plot supports inventory only"


def descriptor_shown(descriptor: PlotDescriptor) -> dict[str, Any]:
    """``descriptor`` as a reply and the Python API show it: every field, but
    ``completeness`` only where the plot's step metadata is missing. A plot
    whose metadata is whole says nothing of whether the run that wrote it
    ended, which ``services.result_run_end`` answers."""
    shown = dataclasses.asdict(descriptor)
    if descriptor.completeness == "complete":
        del shown["completeness"]
    return shown


def stepped(descriptor: PlotDescriptor) -> bool:
    """Whether the plot ``descriptor`` describes is stepped with its steps'
    values taken from the log beside it. A kind that keeps its step values in
    the raw (a stepped ``.op``, ``step_variables``) takes nothing from the log."""
    return descriptor.step_status != "unstepped" and not descriptor.step_variables


def steps_unvalued(
    descriptor: PlotDescriptor, *, other_run: LogPairing | None = None
) -> str | None:
    """Why the steps of the plot ``descriptor`` describes carry no values to
    name one by, or None when they do or the plot is unstepped: its log is
    another run's (:func:`steps_held` words why)."""
    if descriptor.step_status != "log_of_other_run":
        return None
    return steps_held(descriptor, other_run=other_run).not_established


def steps_held(
    descriptor: PlotDescriptor, *, other_run: LogPairing | None = None
) -> CaseSteps:
    """How the plot ``descriptor`` describes is stepped, as a case's record
    keeps it (``ExperimentCase.steps``): the raw reader's own reading of the
    raw's stepped flag against the log's ``.step`` lines (``step_status``),
    made once when the case's run ends. The one place a case's stepping is
    decided; every reader asks the record. ``other_run`` is the pairing of
    the raw and its log when that log is another run's
    (``DecodedLog.pairing``), which words why."""
    kind = kind_named(descriptor.stepped_kind)
    if descriptor.step_status == "unstepped":
        return CaseSteps(count=1)
    if descriptor.step_status == "log_of_other_run":
        named = f" ({other_run.other_run_facts()})" if other_run is not None else ""
        return CaseSteps(
            count=len(descriptor.steps) or None,
            kind=descriptor.stepped_kind,
            not_established=(
                f"Its log is another run's{named}, so its steps carry no values."
            ),
        )
    if descriptor.step_status == "mismatch":
        return CaseSteps(
            count=None,
            kind=descriptor.stepped_kind,
            not_established=(
                "Its raw's header marks its results stepped, and the steps the raw "
                "holds do not match the .step lines of its log, so how many steps it "
                "holds was not established."
            ),
        )
    if descriptor.step_status == "unresolved":
        return CaseSteps(
            count=None,
            kind=descriptor.stepped_kind,
            not_established=(
                "Its raw's header marks its results stepped, and where each step "
                "starts could not be read from the raw and its log."
            ),
        )
    names: dict[str, None] = {}
    for step in descriptor.steps:
        names.update(dict.fromkeys(name for name, _ in step.parameters))
    values_from = kind.step_values if kind is not None else "log"
    return CaseSteps(
        count=len(descriptor.steps),
        parameters=tuple(names),
        values_from=values_from if names and values_from in ("raw", "log") else None,
        kind=descriptor.stepped_kind,
        not_established=(
            None
            if names
            else "Where each step starts was read, and no step's stepped values were."
        ),
    )


@dataclass(frozen=True)
class DecodedTrace:
    """Original trace metadata and a read-only step slice, with no lazy loader."""

    descriptor: TraceDescriptor
    _values: NDArray
    _boundaries: tuple[int, ...] | None
    #: The refusal of a step read when the boundaries are unresolved.
    _unresolved: str

    @property
    def name(self) -> str:
        return self.descriptor.name

    @property
    def whattype(self) -> str:
        return self.descriptor.declared_type

    @property
    def numerical_type(self) -> str:
        if self.descriptor.representation == "complex":
            return "complex"
        return "double" if self._values.dtype.itemsize == 8 else "real"

    def get_wave(self, step: int = 0) -> NDArray:
        if self._boundaries is None:
            raise ResultError(self._unresolved)
        if type(step) is not int or not 0 <= step < len(self._boundaries) - 1:
            raise IndexError(f"Step {step} is outside this plot")
        return self._values[self._boundaries[step] : self._boundaries[step + 1]]


@dataclass(frozen=True, init=False)
class DecodedPlot:
    header: RawPlotHeader
    descriptor: PlotDescriptor
    _traces: tuple[DecodedTrace, ...]
    _has_step_metadata: bool
    _stored_waves: tuple[NDArray, ...]
    #: The refusal of a step read where the boundaries are unresolved.
    _unresolved: str

    def __init__(
        self,
        header: RawPlotHeader,
        waves: Sequence[NDArray],
        *,
        snapshot_id: str,
        steps: Sequence[Mapping[str, StepValue]] | None = None,
        step_offsets: Sequence[int] | None = None,
        step_status: StepStatus | None = None,
        other_run: LogPairing | None = None,
    ) -> None:
        if (
            not header.variables
            or len(waves) != header.variable_count
            or len(header.variables) != len(waves)
        ):
            raise ValueError("Every header variable must have one resident array")
        if any(
            not isinstance(w, np.ndarray)
            or w.ndim != 1
            or len(w) != header.point_count
            or w.dtype.kind not in "fciu"
            for w in waves
        ):
            raise ValueError(
                "Resident arrays must be one-dimensional numeric arrays of the declared length"
            )
        descriptors, boundaries = _step_descriptors(header.point_count, steps, step_offsets)
        stepped = header.stepped
        if step_status is None:
            if step_offsets is None and stepped:
                step_status = "unresolved"
            elif steps is not None or len(descriptors) > 1 or stepped:
                step_status = "matched" if steps is not None else "unresolved"
            else:
                step_status = "unstepped"
        if step_status not in (
            "unstepped", "matched", "unresolved", "mismatch", "log_of_other_run"
        ):
            raise ValueError("Unknown step reconciliation status")
        if step_status == "unstepped" and (len(descriptors) != 1 or stepped):
            raise ValueError("Unstepped status contradicts stored step evidence")
        if step_status == "matched" and steps is None:
            raise ValueError("Matched steps require associated metadata")
        if step_status == "log_of_other_run" and steps is not None:
            raise ValueError("Steps beside another run's log carry no values")
        unresolved_boundaries = step_offsets is None and step_status in (
            "unresolved",
            "mismatch",
            "log_of_other_run",
        )
        if unresolved_boundaries:
            if steps is not None:
                raise ValueError("Step metadata cannot be associated without validated boundaries")
            descriptors = ()
        analysis = header_analysis(header)
        kind = stepped_kind(header)
        sampled = sampled_axis(analysis, header.variables[0].declared_type)
        arrays = list(waves)
        offset = transient_time_offset(header)
        if sampled is not None and analysis == "transient":
            if np.iscomplexobj(arrays[0]):
                raise ValueError("Transient time must be real and its offset finite")
            if offset or np.any(arrays[0] < 0):
                arrays[0] = deck_time(arrays[0], offset)
        traces = tuple(
            _trace_descriptor(header, i, wave, analysis) for i, wave in enumerate(arrays)
        )
        axis = None
        if sampled is not None:
            real, monotonicity = _coordinate_facts(arrays[0], boundaries)
            if unresolved_boundaries:
                monotonicity = "unknown"
            first = traces[0]
            axis = AxisDescriptor(
                0,
                first.name,
                first.declared_type,
                first.unit,
                *sampled,
                real,
                monotonicity,
                offset,
            )
        missing_steps = steps is None and step_status != "unstepped"
        descriptor = PlotDescriptor(
            snapshot_id,
            header.index,
            header.plot_name,
            analysis,
            "sampled" if axis else "table",
            axis,
            traces,
            descriptors,
            "step_metadata_missing" if missing_steps else "complete",
            header.dialect,
            header.dialect_evidence,
            step_status,
            None if kind is None else kind.name,
            step_variables(header),
        )
        for wave in waves:
            wave.setflags(write=False)
        if arrays[0] is not waves[0]:
            arrays[0].setflags(write=False)
        object.__setattr__(self, "header", header)
        object.__setattr__(self, "descriptor", descriptor)
        object.__setattr__(self, "_has_step_metadata", steps is not None)
        object.__setattr__(self, "_stored_waves", tuple(waves))
        refusal = unresolved_steps_reason(
            descriptor.stepped_kind,
            other_run=other_run if step_status == "log_of_other_run" else None,
        )
        object.__setattr__(self, "_unresolved", refusal)
        object.__setattr__(
            self,
            "_traces",
            tuple(
                DecodedTrace(t, w, None if unresolved_boundaries else boundaries, refusal)
                for t, w in zip(traces, arrays, strict=True)
            ),
        )

    def without_log(self, looked_for: str) -> DecodedPlot:
        """This plot as read with no log beside it, which the read looked
        for as ``looked_for``: a plot whose steps cannot be told apart says
        so in its refusal; any other plot is itself."""
        if self.descriptor.completeness != "step_metadata_missing":
            return self
        # One copy a name, kept with the plot, so every read of one cached
        # capture under one name sees the same plot.
        noted: dict[str, DecodedPlot] = self.__dict__.setdefault("_noted", {})
        if looked_for in noted:
            return noted[looked_for]
        refusal = unresolved_steps_reason(self.descriptor.stepped_kind, absent_log=looked_for)
        plot = copy.copy(self)
        object.__setattr__(plot, "_noted", noted)
        object.__setattr__(plot, "_unresolved", refusal)
        object.__setattr__(
            plot,
            "_traces",
            tuple(dataclasses.replace(trace, _unresolved=refusal) for trace in self._traces),
        )
        noted[looked_for] = plot
        return plot

    @property
    def dialect(self) -> str:
        return self.header.dialect

    @property
    def time_offset(self) -> float:
        return self.descriptor.axis.time_offset if self.descriptor.axis else 0.0

    @property
    def raw_params(self) -> dict[str, str | list[str]]:
        params: dict[str, str | list[str]] = dict(self.header.fields)
        params["Variables"] = [variable.name for variable in self.header.variables]
        return params

    @property
    def steps(self) -> list[dict[str, StepValue]] | None:
        return (
            [dict(s.parameters) for s in self.descriptor.steps]
            if self._has_step_metadata
            else None
        )

    def get_raw_property(
        self, property_name: str | None = None
    ) -> str | list[str] | dict[str, str | list[str]]:
        params = self.raw_params
        if property_name is None:
            return params
        for key, value in params.items():
            if key.lower() == property_name.lower():
                return value
        raise ValueError(f"Unknown RAW property: {property_name}")

    def get_trace_names(self) -> list[str]:
        """The plot's signals (``PlotDescriptor.signals``); a variable holding
        a step's stepped values is still read by name with ``get_trace``."""
        return [trace.name for trace in self.descriptor.signals()]

    def get_trace(self, trace_ref: str | int) -> DecodedTrace:
        if type(trace_ref) is int and 0 <= trace_ref < len(self._traces):
            return self._traces[trace_ref]
        if isinstance(trace_ref, str):
            for trace in self._traces:
                if fold_name(trace.name) == fold_name(trace_ref):
                    return trace
        raise IndexError(f"Unknown trace: {trace_ref}")

    def get_wave(self, trace_ref: str | int, step: int = 0) -> NDArray:
        return self.get_trace(trace_ref).get_wave(step)

    def get_axis(self, step: int = 0) -> NDArray:
        if self.descriptor.axis is None:
            raise NoAxisError(
                f"Plot {self.header.index} ({self.header.plot_name}) has no sampled axis"
            )
        return self.get_wave(self.descriptor.axis.trace_index, step)

    def get_steps(self, **kwargs: StepValue) -> list[int]:
        """Every step's index, or with ``kwargs`` those of the steps that have
        each of its values, matched as a step selector matches a value
        (``step_values.steps_with``)."""
        if not self.descriptor.steps:
            raise ResultError(self._unresolved)
        steps = self.descriptor.steps
        found = steps_with([dict(step.parameters) for step in steps], kwargs)
        return [steps[position].index for position in found]


@dataclass(frozen=True, init=False)
class DecodedRaw:
    """One selected plot with an immutable inventory of all resident plots."""

    plots: tuple[DecodedPlot, ...]
    plot_index: int
    logs: DecodedLog | None

    def __init__(
        self, plots: Sequence[DecodedPlot], *, plot_index: int = 0, logs: DecodedLog | None = None
    ) -> None:
        inventory = tuple(plots)
        if not inventory or any(p.header.index != i for i, p in enumerate(inventory)):
            raise ValueError("Resident plots must form a nonempty inventory in header-index order")
        if type(plot_index) is not int or not 0 <= plot_index < len(inventory):
            raise IndexError(f"Plot {plot_index} is outside this artifact")
        object.__setattr__(self, "plots", inventory)
        object.__setattr__(self, "plot_index", plot_index)
        object.__setattr__(self, "logs", logs)

    @property
    def descriptor(self) -> PlotDescriptor:
        return self.plots[self.plot_index].descriptor

    @property
    def header(self) -> RawPlotHeader:
        return self.plots[self.plot_index].header

    @property
    def dialect(self) -> str:
        return self.plots[self.plot_index].dialect

    @property
    def raw_params(self) -> dict[str, str | list[str]]:
        return self.plots[self.plot_index].raw_params

    @property
    def time_offset(self) -> float:
        return self.plots[self.plot_index].time_offset

    @property
    def steps(self) -> list[dict[str, StepValue]] | None:
        return self.plots[self.plot_index].steps

    def select_plot(self, plot_index: int) -> DecodedRaw:
        return DecodedRaw(self.plots, plot_index=plot_index, logs=self.logs)

    def without_log(self, looked_for: str) -> DecodedRaw:
        """This result as read with no log beside it (``DecodedPlot.without_log``);
        itself where no plot's refusal changes."""
        plots = [plot.without_log(looked_for) for plot in self.plots]
        if all(new is old for new, old in zip(plots, self.plots, strict=True)):
            return self
        return DecodedRaw(plots, plot_index=self.plot_index, logs=self.logs)

    def get_plot_names(self) -> list[str]:
        return [p.header.plot_name for p in self.plots]

    def get_nr_plots(self) -> int:
        return len(self.plots)

    def get_raw_property(
        self, property_name: str | None = None
    ) -> str | list[str] | dict[str, str | list[str]]:
        return self.plots[self.plot_index].get_raw_property(property_name)

    def get_trace_names(self) -> list[str]:
        return self.plots[self.plot_index].get_trace_names()

    def get_trace(self, trace_ref: str | int) -> DecodedTrace:
        return self.plots[self.plot_index].get_trace(trace_ref)

    def get_wave(self, trace_ref: str | int, step: int = 0) -> NDArray:
        return self.plots[self.plot_index].get_wave(trace_ref, step)

    def get_axis(self, step: int = 0) -> NDArray:
        return self.plots[self.plot_index].get_axis(step)

    def get_steps(self, **kwargs: StepValue) -> list[int]:
        return self.plots[self.plot_index].get_steps(**kwargs)
