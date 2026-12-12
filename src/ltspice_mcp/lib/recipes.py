"""Strict recipe models for the consolidated result-analysis surface.

Each discriminant is a sealed Pydantic model.  Reduction fields live only on
the category that can interpret them, so an unsupported ``reduce``, ``spec``,
or ``field`` is rejected by schema validation instead of being ignored.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.chart_style import Palette, palette_named
from ltspice_mcp.lib.closest_name import did_you_mean
from ltspice_mcp.lib.continuation import Unfilled, inspect_call
from ltspice_mcp.lib.format import format_spice_value
from ltspice_mcp.lib.models import StrictModel
from ltspice_mcp.lib.signal_analysis import THD_HARMONICS_CAP
from ltspice_mcp.lib.step_values import (
    listed,
    step_axis_key,
    step_number,
    step_value_text,
    steps_with,
)

ReduceStat = Literal["min", "max", "mean", "stddev", "p50", "p90", "count"]

REDUCIBLE_FIELDS: dict[str, tuple[str, ...]] = {
    "signal_stats": ("min", "max", "mean", "rms", "peak_to_peak", "stddev"),
    "edges": ("rise_time", "fall_time", "edges_found"),
    "timing": ("delay", "from_time", "to_time"),
    "periodic": ("period", "frequency", "duty_cycle"),
    "transient_response": (
        "overshoot_pct",
        "undershoot_pct",
        "settling_time",
        "final_value",
        "peak_value",
        "peak_time",
        "deviation",
        "undershoot",
        "overshoot",
        "recovery_time",
        "level_before",
    ),
    "bode_filter": (
        "passband_gain_db",
        "passband_ripple_db",
        "cutoff_low_hz",
        "cutoff_high_hz",
        "stopband_rejection_db",
        "transition_bandwidth_hz",
        "rolloff_slope_db_per_decade",
        "estimated_order",
    ),
    # unity_gain_hz is the headline leaf analyze promotes from the crossover
    # list at row-build time (tools/analyze.py _HEADLINE_LEAVES), so a reduce or
    # spec reads the same number the row shows.
    "stability": ("phase_margin_deg", "gain_margin_db", "unity_gain_hz", "dc_gain_db"),
    # The two components reduce without the wrap at +-180 degrees that a
    # spread of phase_deg straddling it would show.
    "tone": ("amplitude", "phase_deg", "dc", "sin_component", "cos_component"),
    "return_loss": ("return_loss_db", "vswr", "reflection_coefficient"),
    # steps_below is a row's only with threshold_s (TimeStepsRecipe.reducible_fields).
    "time_steps": ("min_step", "median_step", "max_step", "points", "zero_steps", "steps_below"),
}

# The result-row key a reducible field reads, where the two names differ. A
# caller may spell 'field' either way: the row shows one name, the reducible
# list the other, and both must name the same number.
MULTI_FIELD_KEYS: dict[str, dict[str, str]] = {
    "signal_stats": {"stddev": "std"},
    "edges": {
        "rise_time": "transition_time",
        "fall_time": "transition_time",
        "edges_found": "num_edges_in_window",
    },
    "timing": {"from_time": "t_a", "to_time": "t_b"},
    "periodic": {"duty_cycle": "duty_cycle_pct"},
    "stability": {
        "phase_margin_deg": "phase_margin_worst_deg",
        "gain_margin_db": "gain_margin_worst_db",
    },
    "return_loss": {"reflection_coefficient": "gamma_mag"},
}

# signal_stats' quantile fields are named by the levels a call asks for, so
# they cannot sit in the fixed table above: each requested level reads as
# quantile_key(level), and two or more levels add the spread between the
# highest and the lowest.
QUANTILE_SPREAD_FIELD = "quantile_peak_to_peak"


def _key_percent(level: float) -> float:
    """A level as the percentage its key names, to 1e-4 percent (1e-6 in level)."""
    return round(level * 100, 4)


def quantile_key(level: float) -> str:
    """The row key a quantile level is reported under.

    The level as a percentage, whole part padded to two digits and a decimal
    point spelled ``_`` so the key stays one segment of a dotted row path:
    0.01 is ``q01``, 0.5 is ``q50``, 0.999 is ``q99_9``, 1.0 is ``q100``.
    """
    whole, _, fraction = f"{_key_percent(level):.6g}".partition(".")
    return f"q{whole.zfill(2)}" + (f"_{fraction}" if fraction else "")


def quantile_fields(levels: list[float] | None) -> tuple[str, ...]:
    """The row keys a signal_stats call with these (distinct) quantile levels adds."""
    if not levels:
        return ()
    keys = tuple(quantile_key(level) for level in levels)
    return (*keys, QUANTILE_SPREAD_FIELD) if len(levels) > 1 else keys


def quantile_row(levels: list[float], values: list[float]) -> dict[str, float]:
    """The fields :func:`quantile_fields` names, filled from the value at each level."""
    row = {quantile_key(level): value for level, value in zip(levels, values, strict=True)}
    if QUANTILE_SPREAD_FIELD in quantile_fields(levels):
        top = values[levels.index(max(levels))]
        row[QUANTILE_SPREAD_FIELD] = top - values[levels.index(min(levels))]
    return row


# Which transient_response fields each mode can reduce. A step response and a
# disturbance response measure different quantities off the same trace, so the
# reducible field must match the mode. Each name is the row key it reads.
TRANSIENT_FIELDS_BY_MODE: dict[str, frozenset[str]] = {
    "step": frozenset(
        {
            "overshoot_pct",
            "undershoot_pct",
            "settling_time",
            "final_value",
            "peak_value",
            "peak_time",
        }
    ),
    "disturbance": frozenset(
        {
            "deviation",
            "undershoot",
            "overshoot",
            "recovery_time",
            "settling_time",
            "level_before",
            "final_value",
        }
    ),
}


# Appended to every dormant-branch summary so each stub names all three
# discovery channels, nearest first: the MCP lookup, which every client on this
# surface can call and which reads these same models; the Python API's
# catalogue; and the guide. The helper owning it makes the pointer structural,
# not a per-call-site convention.
def dormant_pointer(metric: str | Unfilled) -> str:
    """The pointer for ``metric``'s full arguments."""
    return (
        f" Full arguments: {inspect_call('reference', query=metric)}, "
        "api.reference('analyze_results'), or guide section 'tools'."
    )


def _dormant_wire_stub() -> ConfigDict:
    """Advertise a recipe branch as its discriminant plus a one-line pointer.

    For branches no recorded workload has ever called: the advertised schema
    shrinks to ``{"metric": <const>}`` and the model's own docstring (which
    must name the produced fields; the full-argument pointer is appended
    here), while the model itself — validation, execution, and the
    ``api.reference`` catalogue, which walks model fields rather than this
    schema — keeps every field. The stub deliberately drops
    ``additionalProperties: false`` so a client pre-validating a full call
    against the wire shape still sends it.

    The sentence comes from the docstring rather than from an argument so the
    branch has one prose home: the reference lookup reads the same docstring,
    and a reworded branch cannot ship two descriptions of itself.

    The compact tool listing keeps that one sentence, because it keeps the
    description of any branch whose properties are all fixed values. Compact
    strips prose on the bet that the published structure still tells a client
    how to build a call; here there is no structure left to read, so the
    sentence is all the branch has.
    """

    def _stub(schema: dict[str, Any], model: type[BaseModel]) -> None:
        metric = schema["properties"]["metric"]
        summary = " ".join((model.__doc__ or "").split())
        schema.clear()
        schema.update(
            {
                "type": "object",
                "description": summary + dormant_pointer(metric["const"]),
                "properties": {"metric": metric},
                "required": ["metric"],
            }
        )

    return ConfigDict(json_schema_extra=_stub)


class Window(StrictModel):
    """Optional domain window, in seconds or hertz as appropriate."""

    start: float | str | None = None
    end: float | str | None = None


class StepSelector(StrictModel):
    """Select one inner ``.step`` result by axis value."""

    axis: str
    value: float | str

    def pick(self, step_values: Sequence[Mapping[str, Any]], *, unvalued: str | None = None) -> int:
        """The index of the first step whose ``axis`` value is ``value``.

        A string is read as SPICE reads a value (``'2k'`` is 2000), as every
        other value of a recipe is, and a number selects only a step whose
        value is the same number, to the six digits a log prints a step value
        with (``step_values.same_step_value``): ``'6.8k'`` on a run stepping
        1k, 2k and 4k selects none. One that is not a number
        selects a step whose value is the same text. A value no step has is
        refused with the values the run has, as is an axis it does not step.
        ``unvalued`` is why the run's steps carry no values
        (``services.steps_unvalued``): a step is then refused by any value.
        """
        if unvalued is not None:
            raise ResultError(
                f"No step can be named by {self.axis} = {self._as_read()}: {unvalued} "
                "Put this run's log beside the raw, under the raw's name, or read "
                "every step (all_steps)."
            )
        stepped = [
            values[key]
            for values in step_values
            if (key := step_axis_key(self.axis, values)) in values
        ]
        if not stepped:
            axes = sorted({str(key) for values in step_values for key in values})
            present = f"the run steps {listed(axes)}" if axes else "the run has no stepped values"
            raise ResultError(
                f"step axis {self.axis!r} is not present in the captured step metadata: {present}"
            )
        found = steps_with(step_values, {self.axis: self.value})
        if not found:
            values = list(dict.fromkeys(step_value_text(value) for value in stepped))
            raise ResultError(
                f"no step has {self.axis} = {self._as_read()}: its values are "
                f"{listed(values)}; name one of them"
            )
        return found[0]

    def _as_read(self) -> str:
        """The value as the caller wrote it, and the number SPICE reads in a
        string (``'1M'`` is a thousandth)."""
        number = step_number(self.value)
        if isinstance(self.value, str) and number is not None:
            return f"{self.value!r} (read as {format_spice_value(number)})"
        return repr(self.value)


class StepSelectionFields(StrictModel):
    """Which ``.step`` iteration(s) one whole request reads.

    A run's step axis belongs to the run, not to the measurement taken on it,
    so the choice is made once per request and applies to every recipe in it.
    Declared here rather than on each surface: ``analyze_results`` and the
    analysis block ``run_experiments`` carries are the same request asked in
    two places, and two copies of one field pair drift in wording first and in
    rules second.
    """

    step: StepSelector | None = Field(
        default=None,
        description=(
            "For a deck carrying a .step directive: read the one step whose "
            "axis value this names, e.g. {axis:'temp', value:27}. Applies to "
            "every recipe in the request. Default: the first step "
            "(measurements: statistics over all)."
        ),
    )
    all_steps: bool = Field(
        default=False,
        description=(
            "Evaluate every recipe at every step of a .step deck, one row "
            "each. Not combinable with 'step'."
        ),
    )

    @model_validator(mode="after")
    def _one_step_selection(self) -> StepSelectionFields:
        if self.step is not None and self.all_steps:
            raise ValueError("'step' and 'all_steps=true' are mutually exclusive")
        return self


class SpecLimits(StrictModel):
    """Caller-declared limits used to count a recipe's scalar samples.

    Which number the limits apply to is the recipe's own 'field' — or its
    single number, on a recipe that produces one and declares no 'field'.
    """

    min: float | None = None
    max: float | None = None
    allow_incomplete: bool = Field(
        default=False,
        description=(
            "Judge the runs that have a number when cases are missing or some "
            "runs have none, instead of 'indeterminate'."
        ),
    )

    @model_validator(mode="after")
    def _has_limit(self) -> SpecLimits:
        if self.min is None and self.max is None:
            raise ValueError("spec requires at least one of 'min' or 'max'")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("spec.min must be less than or equal to spec.max")
        return self


class RecipeBase(StrictModel):
    """Fields every recipe carries.

    ``.step`` selection is deliberately absent: which step iteration a call
    reads is one choice for the whole call, so it lives on
    ``analyze_results``' own ``step``/``all_steps`` arguments (and on the
    attached-analysis block) rather than being restated on each of the
    twenty-two recipes.
    """

    key: str = Field(min_length=1)
    sources: list[str] | None = None

    @model_validator(mode="after")
    def _unique_sources(self) -> RecipeBase:
        if self.sources is not None and (
            not self.sources or len(set(self.sources)) != len(self.sources)
        ):
            raise ValueError("sources must be a non-empty list of unique labels")
        return self


class ScalarRecipe(RecipeBase):
    reduce: list[ReduceStat] = Field(default_factory=list)
    spec: SpecLimits | None = None


class MultiRecipe(RecipeBase):
    # The rule the validator below enforces, stated in the schema itself so a
    # listing that strips descriptions still carries it.
    model_config = ConfigDict(json_schema_extra={"dependentRequired": {"spec": ["field"]}})
    reduce: list[ReduceStat] = Field(default_factory=list)
    field: str | None = Field(
        default=None,
        description=(
            "Which of this recipe's numbers a 'reduce' or a 'spec' reads (e.g. "
            "'phase_margin_deg'). Required when 'spec' is given; without it, "
            "'reduce' covers every field."
        ),
    )
    spec: SpecLimits | None = None

    def reducible_fields(self) -> tuple[str, ...]:
        """The numbers 'field' may name. A recipe whose row keys depend on its
        own arguments extends this with them."""
        # ``metric`` is the Literal discriminant every concrete subclass sets;
        # this abstract base doesn't declare it, so read it dynamically.
        return REDUCIBLE_FIELDS.get(getattr(self, "metric"), ())  # noqa: B009

    def reduction_fields(self) -> list[tuple[str, str]]:
        """The (field, row key) pairs a reduction reads in each row.

        With 'field' set, that one. Without it, every reducible field, each row
        key read once: two names for one key (an edge's 'rise_time' and
        'fall_time') are one number, reported under the first in table order.
        """
        keys = MULTI_FIELD_KEYS.get(getattr(self, "metric"), {})  # noqa: B009
        if self.field:
            return [(self.field, keys.get(self.field, self.field))]
        pairs: dict[str, str] = {}
        for name in self.reducible_fields():
            pairs.setdefault(keys.get(name, name), name)
        return [(name, key) for key, name in pairs.items()]

    def field_for_row(self, field: str, row: Mapping[str, Any]) -> str:
        """The name ``field`` is reported under for ``row``; a recipe whose
        field names depend on what each row measured overrides this."""
        return field

    @model_validator(mode="after")
    def _field_for_cross_run_work(self) -> MultiRecipe:
        # A spec is one verdict on one number. A reduction is per field, so
        # without 'field' it covers every one, as a keyed recipe's does.
        if self.spec is not None and self.field is None:
            raise ValueError(
                "this recipe returns multiple fields; set 'field' to the one the spec should read"
            )
        if self.field is not None:
            metric: str = getattr(self, "metric")  # noqa: B009
            fields = self.reducible_fields()
            if self.field not in fields:
                keys = MULTI_FIELD_KEYS.get(metric, {})
                by_key = [name for name in fields if keys.get(name) == self.field]
                if len(by_key) != 1:
                    raise ValueError(
                        f"{metric!r} does not produce reducible field {self.field!r}; "
                        f"choose one of: {', '.join(fields)}"
                    )
                # The caller spelled the row key; carry the one reducible name
                # downstream (bypassing validate_assignment's re-run of this check).
                object.__setattr__(self, "field", by_key[0])
        return self


class KeyedRecipe(RecipeBase):
    model_config = ConfigDict(json_schema_extra={"dependentRequired": {"spec": ["field"]}})
    reduce: list[ReduceStat] = Field(default_factory=list)
    field: str | None = Field(
        default=None,
        description=(
            "Which key of this recipe's map a 'reduce' or a 'spec' reads — a "
            ".meas name, or a bias-point quantity. Required when 'spec' is "
            "given; without it, 'reduce' covers every key."
        ),
    )
    spec: SpecLimits | None = None

    @model_validator(mode="after")
    def _spec_names_key(self) -> KeyedRecipe:
        if self.spec is not None and not self.field:
            raise ValueError("set 'field' to the key this recipe's spec applies to")
        return self


class VariableRecipe(RecipeBase):
    """Base for recipes whose per-run value has no cross-run reduction.

    These carry no ``reduce``/``spec``/``field`` — an unsupported one is
    rejected as an extra field by ``extra="forbid"``. Marking them with a
    dedicated base makes every recipe inherit exactly one category base, so the
    reducer categorization (isinstance against these four bases) cannot be
    missed.
    """


class SummaryRecipe(VariableRecipe):
    metric: Literal["summary"]


class MeasurementsRecipe(KeyedRecipe):
    metric: Literal["measurements"]
    names: list[str] | None = None
    histogram_bins: int = Field(
        default=0,
        ge=0,
        description=(
            "Bin count for a distribution histogram over each .MEAS name's "
            "per-run values (the shape a Monte Carlo spread is read from); "
            "0, the default, computes none."
        ),
    )


class ValueRecipe(ScalarRecipe):
    metric: Literal["value"]
    expr: str = Field(
        description="One trace, or a node pair 'V(a,b)'; trace math: guide section 'signals'.",
    )
    at: float | str | None = Field(
        default=None,
        description=(
            "Axis point (s, Hz or swept value), read at the nearest sample; "
            "required if the axis has more than one sample."
        ),
    )


class SignalStatsRecipe(MultiRecipe):
    metric: Literal["signal_stats"]
    signal: str
    window: Window | None = None
    quantiles: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(
        default=None,
        min_length=1,
        max_length=16,
        description=(
            "Time-weighted quantile levels in [0, 1], transient only; [0.01, 0.99] "
            "adds q01, q99 and quantile_peak_to_peak."
        ),
    )

    @field_validator("quantiles")
    @classmethod
    def _quantile_keys_are_distinct(cls, levels: list[float] | None) -> list[float] | None:
        for level in levels or ():
            if abs(_key_percent(level) - level * 100) > 1e-9:
                raise ValueError(
                    f"quantile level {level!r} has more than six decimal places; its "
                    "row key names a level to 1e-6"
                )
        keys = [quantile_key(level) for level in levels or ()]
        if len(set(keys)) != len(keys):
            raise ValueError("quantile levels must be distinct")
        return levels

    def reducible_fields(self) -> tuple[str, ...]:
        return (*super().reducible_fields(), *quantile_fields(self.quantiles))


class Levels(StrictModel):
    low: float | None = None
    high: float | None = None


class EdgesRecipe(MultiRecipe):
    metric: Literal["edges"]
    signal: str
    levels: Levels | None = None
    edge: Literal["rising", "falling", "auto"] = "auto"
    window: Window | None = None

    def field_for_row(self, field: str, row: Mapping[str, Any]) -> str:
        # 'rise_time' and 'fall_time' both read the row's transition time; a
        # bare reduction reports it as the one the row measured.
        if self.field is None and field in ("rise_time", "fall_time"):
            return "rise_time" if row.get("is_rise_time", True) else "fall_time"
        return field


class TimingEndpoint(StrictModel):
    signal: str
    edge: Literal["rising", "falling"] = "rising"
    level: float | None = None


class TimingRecipe(MultiRecipe):
    metric: Literal["timing"]
    from_: TimingEndpoint = Field(alias="from")
    to: TimingEndpoint
    nth: int = Field(default=1, ge=1)
    window: Window | None = None


class PeriodicRecipe(MultiRecipe):
    """Period, frequency, and duty_cycle of a repetitive .tran signal."""

    metric: Literal["periodic"]
    signal: str
    window: Window | None = None

    model_config = _dormant_wire_stub()


class TransientResponseRecipe(MultiRecipe):
    metric: Literal["transient_response"]
    signal: str
    mode: Literal["step", "disturbance"]
    input: str | None = Field(
        default=None,
        description="The trace of the source that steps; its first edge is the event.",
    )
    event_time: float | str | None = Field(
        default=None,
        description="The event's time in s; 'disturbance' needs it or 'input'.",
    )
    band: float | None = Field(
        default=None, gt=0, description="Band half-width in signal units."
    )
    band_pct: float | None = Field(
        default=None, gt=0, description="Band as a percent of 'band_of'; default 2."
    )
    band_of: Literal["step", "deviation", "final_value"] | None = Field(
        default=None,
        description="Default 'step' in step mode, 'deviation' in disturbance mode.",
    )
    window: Window | None = None

    @model_validator(mode="after")
    def _event_and_field(self) -> TransientResponseRecipe:
        if self.mode == "disturbance" and not self.input and self.event_time is None:
            raise ValueError(
                "mode='disturbance' needs 'input' or 'event_time': name the source that "
                "steps, or give the time of the event"
            )
        if self.field is not None and self.field not in TRANSIENT_FIELDS_BY_MODE[self.mode]:
            choices = ", ".join(sorted(TRANSIENT_FIELDS_BY_MODE[self.mode]))
            raise ValueError(
                f"transient_response mode={self.mode!r} cannot reduce {self.field!r}; "
                f"choose one of: {choices}"
            )
        return self


class ThdRecipe(ScalarRecipe):
    metric: Literal["thd"]
    signal: str
    fundamental_hz: float | str | None = None
    harmonics: int = Field(
        default=7,
        ge=1,
        description=f"Highest harmonic summed; held to {THD_HARMONICS_CAP}.",
    )
    window: Window | None = None


class ToneRecipe(MultiRecipe):
    metric: Literal["tone"]
    signal: str
    frequency_hz: float | str | None = Field(
        default=None,
        description=(
            "Hz. The window is cut to the whole periods that fit from its start; "
            "phase_deg is that of sin(2*pi*f*t), t from 0."
        ),
    )
    frequency_param: str | None = Field(
        default=None,
        description=(
            "The parameter that gives each run's frequency in Hz: its step value, "
            "else the case's assignment. Excludes frequency_hz."
        ),
    )
    window: Window | None = None

    @model_validator(mode="after")
    def _one_frequency(self) -> ToneRecipe:
        if (self.frequency_hz is None) == (self.frequency_param is None):
            raise ValueError(
                "provide exactly one of 'frequency_hz' (one frequency for every run) or "
                "'frequency_param' (the parameter that gives each run its own)"
            )
        return self


class TimeStepsRecipe(MultiRecipe):
    metric: Literal["time_steps"]
    threshold_s: float | str | None = Field(
        default=None,
        description="Seconds; counts the steps shorter than this, and where the first and last start.",
    )
    window: Window | None = None

    @field_validator("threshold_s")
    @classmethod
    def _positive_threshold(cls, value: float | str | None) -> float | str | None:
        number = step_number(value)
        if value is not None and (number is None or not number > 0):
            raise ValueError(f"threshold_s must be a positive time in seconds; got {value!r}")
        return value

    def reducible_fields(self) -> tuple[str, ...]:
        fields = super().reducible_fields()
        if self.threshold_s is None:
            return tuple(name for name in fields if name != "steps_below")
        return fields


class BodeFilterRecipe(MultiRecipe):
    metric: Literal["bode_filter"]
    signal: str


class BodePointRecipe(ScalarRecipe):
    metric: Literal["bode_point"]
    signal: str
    at_hz: float | str


class BodeCrossingRecipe(VariableRecipe):
    metric: Literal["bode_crossing"]
    signal: str
    level_db: float | None = Field(
        default=None,
        description="Magnitude level to cross, in dB; exactly one of level_db/level_deg.",
    )
    # Named for its axis the way level_db is: the pair reads as one choice of
    # level on one of two axes, which is what it is.
    level_deg: float | None = Field(
        default=None,
        description=(
            "Phase level to cross, in degrees, scanned on the unwrapped phase "
            "so a crossing past ±180° is found once; exactly one of "
            "level_db/level_deg."
        ),
    )

    ref_hz: float | str | None = Field(
        default=None,
        description=(
            "Measure level_db from the gain at this frequency: -3.0103 with ref_hz=1k "
            "is 1/sqrt(2) below the gain at 1 kHz."
        ),
    )

    @model_validator(mode="after")
    def _one_crossing_level(self) -> BodeCrossingRecipe:
        if (self.level_db is None) == (self.level_deg is None):
            raise ValueError("provide exactly one of 'level_db' or 'level_deg'")
        if self.ref_hz is not None and self.level_db is None:
            raise ValueError(
                "'ref_hz' measures 'level_db' from the gain at that frequency; a phase "
                "level is not relative to it"
            )
        return self


class BodeSlopeRecipe(ScalarRecipe):
    metric: Literal["bode_slope"]
    signal: str
    from_hz: float | str
    to_hz: float | str


class StabilityRecipe(MultiRecipe):
    metric: Literal["stability"]
    signal: str


class AcStructureRecipe(VariableRecipe):
    metric: Literal["ac_structure"]
    signal: str


class ResonanceRecipe(VariableRecipe):
    metric: Literal["resonance"]
    signal: str


class ReturnLossRecipe(MultiRecipe):
    """return_loss_db, vswr, and reflection_coefficient vs frequency from an
    .AC impedance trace (z0 default 50)."""

    metric: Literal["return_loss"]
    signal: str
    z0: float = Field(default=50.0, gt=0)

    model_config = _dormant_wire_stub()


class NoiseIntegralRecipe(ScalarRecipe):
    """Integrated RMS noise from a .noise run, optionally windowed to
    [from_hz, to_hz]."""

    metric: Literal["noise_integral"]
    signal: str | None = None
    from_hz: float | str | None = None
    to_hz: float | str | None = None

    model_config = _dormant_wire_stub()


class OperatingPointRecipe(KeyedRecipe):
    metric: Literal["operating_point"]
    device: str | None = Field(
        default=None,
        description=(
            "Return one device's small-signal params and terminal currents "
            "(e.g. 'M6') instead of the whole bias point — a few hundred bytes "
            "against tens of KB for a real opamp."
        ),
    )


#: The most points an inline waveform series carries, whatever the server's
#: ``[analysis] max_points`` allows. A larger ``max_points`` is served at the
#: lower of the two and said so, not refused.
WAVEFORM_MAX_POINTS_CAP = 2_000_000


class WaveformRecipe(VariableRecipe):
    metric: Literal["waveform"]
    signals: list[str] = Field(min_length=1, max_length=32)
    max_points: int = Field(
        default=2000, ge=1, description="Inline points per series, held to [analysis] max_points."
    )
    format: Literal["inline", "csv"] = "inline"
    window: Window | None = None


class PlotSpan(StrictModel):
    start: float | str | None = None
    end: float | str | None = None


class PlotRecipe(VariableRecipe):
    metric: Literal["plot"]
    signals: list[str] = Field(min_length=1, max_length=32)
    title: str | None = Field(default=None, min_length=1, max_length=120)
    log_x: bool | None = None
    span: PlotSpan | None = None
    palette: Palette = Field(
        default="auto",
        description=(
            "Line colours, as plot_waveform's palette: auto, or blue, spectrum or "
            "distinct when the user asks for those colours."
        ),
    )

    @field_validator("palette", mode="before")
    @classmethod
    def _palette_named(cls, value: Any) -> Any:
        return palette_named(value)


Recipe: TypeAlias = Annotated[
    SummaryRecipe
    | MeasurementsRecipe
    | ValueRecipe
    | SignalStatsRecipe
    | EdgesRecipe
    | TimingRecipe
    | PeriodicRecipe
    | TransientResponseRecipe
    | ThdRecipe
    | ToneRecipe
    | TimeStepsRecipe
    | BodeFilterRecipe
    | BodePointRecipe
    | BodeCrossingRecipe
    | BodeSlopeRecipe
    | StabilityRecipe
    | AcStructureRecipe
    | ResonanceRecipe
    | ReturnLossRecipe
    | NoiseIntegralRecipe
    | OperatingPointRecipe
    | WaveformRecipe
    | PlotRecipe,
    Field(discriminator="metric"),
]

RECIPE_ADAPTER = TypeAdapter(Recipe)
# The discriminated union is the single source of truth for the recipe set; the
# concrete models and their discriminants are read straight off it so there is
# no parallel list to keep in sync.
RECIPE_MODELS: tuple[type[RecipeBase], ...] = get_args(get_args(Recipe)[0])


def _discriminant_of(model: type[RecipeBase]) -> str:
    return get_args(model.model_fields["metric"].annotation)[0]


DISCRIMINANTS: tuple[str, ...] = tuple(sorted(_discriminant_of(model) for model in RECIPE_MODELS))
_DISCRIMINANT_SET: frozenset[str] = frozenset(DISCRIMINANTS)


def validate_recipe(data: Any) -> Recipe:
    """Validate one recipe and give unknown discriminants an actionable error:
    the closest metric where one is close, then every metric."""
    if isinstance(data, dict):
        metric = data.get("metric")
        if metric not in _DISCRIMINANT_SET:
            guess = did_you_mean(metric, DISCRIMINANTS) if isinstance(metric, str) else ""
            raise ValueError(
                f"unsupported recipe metric {metric!r}.{guess} Supported values: "
                f"{', '.join(DISCRIMINANTS)}"
            )
    return RECIPE_ADAPTER.validate_python(data)
