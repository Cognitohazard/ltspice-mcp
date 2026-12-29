"""Strict experiment-variation models and deterministic deck expansion."""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Annotated, Any, Literal, NoReturn, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from ltspice_mcp.errors import MultiplierRewriteStop, NetlistError, UnreadableCardError
from ltspice_mcp.lib import RUN_DECK_SUFFIXES, atomic_write_bytes, capabilities, component_value
from ltspice_mcp.lib.deck_staging import (
    card_sections,
    closure_depth,
    rewrite_staged_reference_cards,
    staged_reference_targets,
)
from ltspice_mcp.lib.device_names import path_text
from ltspice_mcp.lib.encoding import CircuitPart, encode_spice_text, unmatched_name_note
from ltspice_mcp.lib.format import parse_plain_value, unique_name  # noqa: TID251 - a written assignment must be a plain or SI value
from ltspice_mcp.lib.hierarchy import Hierarchy, ResolvedInstance, SemanticProfile, Source
from ltspice_mcp.lib.hierarchy_expr import NumericFact
from ltspice_mcp.lib.instance_targeting import (
    InstanceEdit,
    SourceLineage,
    TargetEditor,
    apply_edit,
    canonical_target,
    select,
    source_lineage,
    source_origins,
    validate_payload,
    validate_segments,
)
from ltspice_mcp.lib.montecarlo import (
    InstanceGeometry,
    MCSampler,
    ToleranceSpec,
    TopLevelMosfets,
    inject_card_before_end,
    matches_prefix,
    parse_model_params,
    parse_value,
    render_variant_model_card,
    rewrite_instance_model,
    sample_instance_mismatch,
    sample_model_perturbation,
    variant_model_name,
)
from ltspice_mcp.lib.montecarlo import MismatchRule as EngineMismatchRule
from ltspice_mcp.lib.ngspice_compat import multiplies_m
from ltspice_mcp.lib.ngspice_driver import SEED_MAX, deck_seeds
from ltspice_mcp.lib.pdk_native import ROOT_SEED_MAX
from ltspice_mcp.lib.spice_lex import (
    EditCards,
    SpiceCard,
    SpiceLexError,
    Token,
    emit,
    is_model_name,
    lex,
    lex_for_edit,
    tokenize_body,
)
from ltspice_mcp.lib.spice_lex_ops import (
    exported_names,
    exported_part,
    fold_micro_suffix_cards,
)
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    ModelCard,
    assigned_params,
    reading,
    unreadable_card,
)
from ltspice_mcp.lib.subckt_mismatch import (
    MOBILITY_PARAM,
    VTH_PARAM,
    ClosureFile,
    require_instance_parameter,
)

ScalarValue: TypeAlias = StrictInt | StrictFloat | str
Distribution: TypeAlias = Literal["normal", "gaussian", "uniform"]
Scale: TypeAlias = Literal["relative", "absolute"]

_APPLIES_TO_DESCRIPTION = (
    "Circuit ids this variation expands over (default: every circuit). Not a "
    "device filter — devices are selected by each rule's own targeting."
)

_CIRCUIT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class VariationError(ValueError):
    """A variation cannot be resolved or expanded without ambiguity."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class VariationModel(BaseModel):
    """Strict base shared by every public variation branch."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


def _validate_scalar(value: ScalarValue) -> ScalarValue:
    if isinstance(value, str) and not value:
        raise ValueError("SPICE assignment values cannot be empty")
    if isinstance(value, (float, int)) and not math.isfinite(value):
        raise ValueError("SPICE assignment values must be finite")
    return value


class InstanceAssignment(VariationModel):
    instance: list[str]
    attribute: Literal["value", "model", "parameter"]
    parameter: str | None = None
    values: list[ScalarValue] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> InstanceAssignment:
        validate_segments(self.instance)
        for value in self.values:
            validate_payload(self.attribute, self.parameter, value)
        return self


class AssignVariation(VariationModel):
    """A deterministic grid or lock-step assignment family."""

    kind: Literal["assign"]
    id: str | None = Field(
        default=None,
        description=(
            "Label for this entry in error messages only; unlike a random "
            "variation's id it does not reach case assignments. Group cases by "
            "the assigned target names instead."
        ),
    )
    combine: Literal["grid", "zip"] = Field(
        default="grid",
        description=(
            "How the value lists combine: 'grid' runs every combination (the "
            "cartesian product), 'zip' runs the i-th value of every target "
            "together as case i."
        ),
    )
    applies_to: list[str] | None = Field(default=None, description=_APPLIES_TO_DESCRIPTION)
    assign: dict[str, list[ScalarValue]] = Field(
        default_factory=dict,
        description=(
            "Target → value list, resolved in order as a 'REF@model' (glob "
            "allowed) model swap, an 'X1:delvto'/'X1:mulu0' per-instance "
            "mismatch delta, a declared .param, then a component reference — "
            "forms in guide section 'variations'."
        ),
    )
    instances: list[InstanceAssignment] = Field(default_factory=list)

    @field_validator("assign")
    @classmethod
    def _validate_assignments(
        cls, assignments: dict[str, list[ScalarValue]]
    ) -> dict[str, list[ScalarValue]]:
        for target, values in assignments.items():
            if not target.strip():
                raise ValueError("assignment targets cannot be empty")
            if not values:
                raise ValueError(f"assignment target {target!r} has no values")
            if _is_model_swap_target(target):
                for value in values:
                    validate_payload("model", None, value)
            assignments[target] = [_validate_scalar(value) for value in values]
        return assignments

    @model_validator(mode="after")
    def _validate_zip_lengths(self) -> AssignVariation:
        if not self.assign and not self.instances:
            raise ValueError("assign or instances must contain at least one target")
        if self.combine != "zip":
            return self
        lengths = {len(values) for values in self.assign.values()} | {
            len(item.values) for item in self.instances
        }
        if len(lengths) > 1:
            detail = ", ".join(f"{target}={len(values)}" for target, values in self.assign.items())
            raise ValueError(f"zip assignment lists must have equal lengths ({detail})")
        return self


class RandomRuleBase(VariationModel):
    target: str
    tolerance: float = Field(
        gt=0.0,
        description=(
            "Spread of the draw: with scale 'relative' a fraction of the nominal "
            "(0.1 = 10%), with 'absolute' in the value's own units. For a normal "
            "draw it is the 3-sigma bound (sigma = tolerance/3, draws clipped at "
            "the bound); for a uniform draw, the half-range."
        ),
    )
    scale: Scale = Field(
        default="relative",
        description="'relative' reads tolerance as a fraction of the nominal, 'absolute' in its units.",
    )
    distribution: Distribution = Field(
        default="normal",
        description="'normal' (or 'gaussian'): truncated at 3 sigma = tolerance; 'uniform': flat over the bound.",
    )

    @field_validator("target")
    @classmethod
    def _target_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("random-rule target cannot be empty")
        return value


class ComponentRule(RandomRuleBase):
    rule: Literal["component"]


class ParamRule(RandomRuleBase):
    rule: Literal["param"]


class ModelRule(RandomRuleBase):
    rule: Literal["model"]
    param: str

    # Replaces the base class's check of the same name: a model target is
    # refused, empty or not, with the refusal that names what a model name is.
    # The target names a card the deck already declares, so it is read by the
    # lexer's definition (``is_model_name``), not held to the narrower rule
    # for a name the server writes (``written_model_name_refusal``).
    @field_validator("target")
    @classmethod
    def _target_not_empty(cls, value: str) -> str:
        if not is_model_name(value):
            raise ValueError(
                f"{value!r} is not a model name: write the name as its .model card "
                "declares it, one word with no space, quote, comma, '=', ';', brace "
                "or parenthesis, and not a lone '$'"
            )
        return value


# The field descriptions here carry the two facts a caller cannot recover from
# a result: the coefficients' units, and the inversion from a target sigma.
# Prefix conventions and BSIM parameter names are in guide section 'variations', which a
# caller reads once, rather than on the wire in every session.
class MismatchRule(VariationModel):
    """Pelgrom mismatch rule: σ(ΔVTH) = AVT/√(W·L) and σ(ΔK)/K = AK/√(W·L),
    sampled independently per instance per run. Worked examples, prefix
    conventions and BSIM parameter names: guide section 'variations'."""

    rule: Literal["mismatch"]
    instance: list[str] | None = None

    @model_validator(mode="after")
    def _validate_instance(self) -> MismatchRule:
        if self.instance is not None:
            validate_segments(self.instance)
            if "prefix" in self.model_fields_set:
                raise ValueError("mismatch instance and prefix are mutually exclusive")
        return self

    prefix: str = Field(
        default="M",
        description=(
            "Name prefix, case-insensitive, matched on leading characters — "
            "'M1' also claims M10, 'X' reaches subckt-wrapped FETs, and bare "
            "'M' perturbs every MOSFET."
        ),
    )
    AVT: float = Field(
        default=0.0,
        description=(
            "VTH-mismatch coefficient in V·µm (3e-3 = 3 mV·µm); for a target "
            "sigma, invert: AVT = sigma·√(W_µm·L_µm), and 0 disables it."
        ),
    )
    AK: float = Field(
        default=0.0,
        description="K-mismatch coefficient in fraction·µm (0.02 = 2%·µm), 0 disables it.",
    )
    distribution: Distribution = Field(
        default="normal",
        description="Distribution of the per-instance offset.",
    )
    vth_param: str = Field(
        default="VTO",
        description="Model-card parameter receiving ΔVTH ('VTH0' for BSIM).",
    )
    k_param: str = Field(
        default="KP",
        description="Model-card parameter scaled by (1+ΔK/K) ('U0' for BSIM).",
    )
    min_wl_um2: float = Field(
        default=1e-3,
        gt=0.0,
        description="Floor on W·L in µm² for the √(W·L) denominator.",
    )


RandomRule: TypeAlias = Annotated[
    ComponentRule | ParamRule | ModelRule | MismatchRule,
    Field(discriminator="rule"),
]


class RandomVariation(VariationModel):
    """One reproducible Monte Carlo family."""

    kind: Literal["random"]
    id: str | None = Field(
        default=None,
        description=(
            "Label for this entry; also recorded on every case it produces as "
            "the '_random_id' assignment, so it is groupable."
        ),
    )
    runs: int = Field(ge=1)
    seed: int | None = Field(
        default=None,
        description="Omitted, the server picks one and records it as '_random_seed'.",
    )
    sample_start: StrictInt = Field(
        default=0,
        ge=0,
        description="First sample index; sample k draws the same deviations in any run.",
    )
    applies_to: list[str] | None = Field(default=None, description=_APPLIES_TO_DESCRIPTION)
    rules: list[RandomRule] = Field(
        default_factory=list,
        description=(
            "What varies — one entry per thing that varies, each naming its "
            "kind in 'rule': 'component' perturbs a part's value (resistor "
            "tolerance), 'param' a declared .param, 'model' one model "
            "parameter (process spread), 'mismatch' the Pelgrom "
            "device-to-device spread of matched transistors."
        ),
    )
    simulator_draws: StrictBool = Field(
        default=False,
        description=(
            "Seed ngspice per sample, so the deck's own agauss/gauss/aunif/unif vary "
            "too; rules may then be empty."
        ),
    )

    @model_validator(mode="after")
    def _something_varies(self) -> RandomVariation:
        if not self.rules and not self.simulator_draws:
            raise ValueError(
                "random variation rules cannot be empty unless simulator_draws is true"
            )
        return self


class PdkNativeVariation(VariationModel):
    """One indexed native statistical family prepared by the backend adapter."""

    kind: Literal["pdk_native"]
    id: str = Field(description="Stable stochastic family name.")
    runs: StrictInt = Field(ge=1)
    seed: StrictInt = Field(
        ge=0, le=ROOT_SEED_MAX, description="Root seed used with the logical case identity."
    )
    profile: str = Field(description="Supported profile: sky130-e6f9c887-ngspice-v1 for ngspice.")
    mode: Literal["nominal", "mismatch", "process", "combined"]
    # Unlike a random entry's, this sample_start stays in the request
    # fingerprint at 0: native requests were recorded with it.
    sample_start: StrictInt = Field(
        default=0, ge=0, description="Nonnegative logical index for replaying a subset."
    )
    applies_to: list[str] | None = Field(default=None, description=_APPLIES_TO_DESCRIPTION)

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        if _CIRCUIT_ID_RE.fullmatch(value) is None:
            raise ValueError("native family id must be a valid identifier")
        return value

    @field_validator("profile")
    @classmethod
    def _profile_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("native profile cannot be empty")
        return value


Variation: TypeAlias = Annotated[
    AssignVariation | RandomVariation | PdkNativeVariation,
    Field(discriminator="kind"),
]


@dataclass(frozen=True)
class DeckFile:
    """One staged file a deck pulls in through ``.include``/``.lib``."""

    path: Path
    text: str
    # Digest of exact staged bytes, which may use an encoding other than UTF-8.
    sha256: str = ""
    # The codec a case copy of this file is written in (``StagedFile.codec``).
    codec: str = "utf-8"


@dataclass(frozen=True)
class CircuitDeck:
    """One uniquely named circuit deck supplied to the variation expansion."""

    circuit_id: str
    path: Path
    text: str
    # The staged include closure, root deck excluded. A variation resolves
    # against every file in it, so factoring a circuit into a reusable core
    # does not put that core's components out of a sweep's reach.
    includes: tuple[DeckFile, ...] = ()
    semantic_profile: SemanticProfile | None = None
    record_source_lineage: bool = False
    # The codec a case deck is written in (``StagedDeck.codec``).
    codec: str = "utf-8"
    # The simulator family that reads the deck (``simulator_build.Producer``),
    # which names the capability a deck with no semantic profile lacks when a
    # variation needs it; None for a reader that is not known.
    family: str | None = None


@dataclass(frozen=True)
class ResolvedAssignment:
    """One assignment bound to a concrete deck edit."""

    target: str
    kind: Literal["param", "component", "model", "instance_param", "structured"]
    value: ScalarValue
    refs: tuple[str, ...] = ()
    # Which of the two per-instance mismatch parameters an ``instance_param``
    # edit writes. The instance it writes to is ``refs[0]``, still spelled the
    # way the caller wrote it: which inner device that names is resolved once
    # per case, over every such edit at a time, so the patched device
    # subcircuit is cloned once no matter how many instances use it.
    instance_param: str | None = None
    # Index into the deck closure: 0 is the root deck, 1.. its includes.
    file_index: int = 0
    # Where inside that file resolution chose to edit. Carried so the writer
    # looks the choice up instead of re-deciding it: one precedence rule, in
    # ``_select_site``, and no second copy of it to drift. ``None`` only for a
    # model-swap glob, which is a set query and edits every match it finds.
    site: _Site | None = None
    instance_edit: InstanceEdit | None = None


@dataclass
class ExpandedCase:
    """A stable pre-materialization case produced by variation expansion."""

    circuit_id: str
    case_index: int
    assignments: dict[str, Any]
    edits: tuple[ResolvedAssignment, ...] = ()
    random: RandomVariation | None = None
    random_index: int | None = None
    native: PdkNativeVariation | None = None
    native_index: int | None = None

    @property
    def case_id(self) -> str:
        return format_case_id(self.circuit_id, self.case_index)


@dataclass(frozen=True)
class MaterializedCase:
    """A concrete variant deck ready for an ExperimentCase record."""

    case_id: str
    circuit_id: str
    case_index: int
    path: Path
    text: str
    sha256: str
    assignments: dict[str, Any]
    source_lineage: tuple[SourceLineage, ...] = ()
    file_digests: tuple[tuple[Path, str], ...] = ()
    #: Each file this case wrote its own copy of (the deck itself included),
    #: as ``(copy, staged file it was copied from)``, so a report on the copy
    #: can name the file the caller wrote.
    copied_from: tuple[tuple[Path, Path], ...] = ()


@dataclass(frozen=True)
class _Site:
    """One declaration of a target name inside a single file.

    A name is unique per file only in the flat, section-less decks; a library
    file routinely declares the same ``.model`` once per corner section, and a
    factored include declares the same ``R1`` inside every ``.subckt`` it
    holds. Recording where each declaration sits is what lets an exact-name
    target refuse to pick one of them at random.
    """

    name: str
    scope: tuple[str, ...]
    section: str | None


@dataclass(frozen=True)
class _DeckTargets:
    params: dict[str, list[_Site]]
    components: dict[str, list[_Site]]
    models_by_ref: dict[str, str]
    model_names: dict[str, list[_Site]]
    #: The other names of each component LTspice exported with its section
    #: sign (``_other_names``), by case-folded name.
    aliases: dict[str, list[_Site]] = field(default_factory=dict)
    #: Each part an ngspice copy of an LTspice export renamed, by its folded
    #: name in the copy, with the name LTspice exported it under
    #: (``spice_lex_ops.exported_names``).
    exported: dict[str, str] = field(default_factory=dict)
    #: Each name a card that cannot be split into parts may declare, by
    #: case-folded name: a part's reference, a ``.model``'s name, or a name a
    #: ``.param`` may set (a word before ``=``). With each, the card's line,
    #: what it is and the reason it cannot be read.
    unread: dict[str, list[_UnreadDeclaration]] = field(default_factory=dict)

    def component_sites(self, folded: str) -> list[_Site]:
        """The components an exact target names: a reference as written, or
        another name of an instance exported as ``R§Load`` (``RLoad``, as an
        ngspice copy names it, or ``Load``, as LTspice's results do), so one
        target names the part on either simulator. A name that is one part's
        reference and another's other name returns both, and is refused.

        This differs from ``netlist_graph.pair_parts``, which pairs a part of
        one deck with the part of another that bears its exact name first: a
        target is applied to the deck the run reads, and an ngspice run reads
        a copy without the ``§`` (``strip_instance_section_signs``), in which
        ``RLoad`` and ``R§Load`` are both ``RLoad``. Pinned by
        ``test_a_target_two_parts_answer_to_is_refused_where_a_comparison_pairs_by_exact_name``."""
        return [*self.components.get(folded, []), *self.aliases.get(folded, [])]


@dataclass(frozen=True)
class _ClosureFile:
    """One file of a deck's include closure, with its targets resolved."""

    index: int
    path: Path
    text: str
    targets: _DeckTargets
    # The codec a case copy of this file is written in.
    codec: str = "utf-8"

    @property
    def depth(self) -> int:
        return closure_depth(self.index)

    @property
    def is_deck(self) -> bool:
        """Is this the deck itself, whose first line is its title, rather than
        a file it pulls in?"""
        return self.depth == 0

    def lexed(self, text: str) -> EditCards:
        """``text``, this file's text in a case, lexed for an edit
        (``_lexed_file``)."""
        return _lexed_file(text, self.depth)


def _lexed_file(text: str, depth: int) -> EditCards:
    """One closure file's text lexed for an edit: every card to write back, and
    the cards a target may name among them: the cards LTspice reads
    (``spice_lex.lex_for_edit``), so a target named only by the deck's
    (``depth`` 0) title or after a file's ``.END`` is refused rather than
    written where the simulator never reads it. Target resolution and every
    writer read the same cards, so a site resolution chose is the site
    written."""
    return lex_for_edit(text, deck=depth == 0)


@dataclass(frozen=True)
class _RuleTarget:
    """One closure file a random rule perturbs, with what it resolved to there.

    ``site`` is the single declaration an exact ``.param``/``.model`` target
    names. A component glob is a set query with no one site, so it carries the
    folded references it matched instead — the writer perturbs those and does
    not re-evaluate the pattern, which is what keeps what was applied and what
    was reported the same set.
    """

    file: _ClosureFile
    site: _Site | None = None
    refs: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _DeckClosure:
    """A deck and its staged includes, addressed as one target namespace."""

    circuit_id: str
    files: tuple[_ClosureFile, ...]
    semantic_profile: SemanticProfile | None = None
    family: str | None = None

    def texts(self) -> dict[int, str]:
        return {file.index: file.text for file in self.files}


def sanitize_circuit_id(text: str) -> str:
    """A valid circuit id built out of ``text``, or ``"circuit"`` when nothing survives.

    Each run of characters an id may not hold becomes one underscore
    (``amp.v2`` → ``amp_v2``, ``my amp`` → ``my_amp``), a leading underscore or
    hyphen is dropped, and the result is cut to the 64-character limit.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).lstrip("_-")[:64]
    return cleaned or "circuit"


def derive_circuit_ids(
    paths: Sequence[str | Path], given: Sequence[str | None]
) -> list[tuple[str, str | None]]:
    """Each circuit's id, plus why a derived one is not its file stem.

    An id the caller gave is used as given, and validated later. A circuit with
    none takes its file stem, made valid with :func:`sanitize_circuit_id` and
    made unique against every other id in the call, case-insensitively, by a
    ``-2``, ``-3``... suffix (``a/amp.cir`` and ``b/amp.cir`` run as ``amp`` and
    ``amp-2``). Ids the caller gave are reserved first, so a derived id never
    displaces one. The second element is ``None`` when the id is the caller's
    or the stem unchanged, else a sentence saying which id the circuit runs
    under and why.
    """
    taken = {name.casefold() for name in given if name}
    derived: list[tuple[str, str | None]] = []
    for path, name in zip(paths, given, strict=True):
        if name:
            derived.append((name, None))
            continue
        stem = Path(path).stem
        base = sanitize_circuit_id(stem)
        candidate = unique_name(base, taken, fold=True, max_len=64)
        taken.add(candidate.casefold())
        if candidate == stem:
            derived.append((candidate, None))
            continue
        reasons = []
        if base != stem:
            reasons.append(f"its file stem {stem!r} is not a valid id")
        if candidate != base:
            reasons.append(f"{base!r} is another circuit's id in this call")
        derived.append(
            (
                candidate,
                f"{Path(path).name} carried no id, so it runs as circuit id {candidate!r}: "
                + " and ".join(reasons)
                + ". Pass 'id' to choose the name.",
            )
        )
    return derived


def normalize_circuit_decks(circuits: list[CircuitDeck]) -> list[CircuitDeck]:
    """Validate circuit ids and preserve caller order."""
    seen: set[str] = set()
    normalized: list[CircuitDeck] = []
    for circuit in circuits:
        circuit_id = circuit.circuit_id
        if _CIRCUIT_ID_RE.fullmatch(circuit_id) is None:
            # Spell the positional part of the rule out: "letters, digits,
            # underscores ... starting with a letter or digit" reads as
            # self-contradictory to anyone whose id starts with an underscore.
            raise VariationError(
                "invalid_circuit_id",
                f"Circuit id {circuit_id!r} must be 1-64 characters long, start "
                "with a letter or digit, and use only letters, digits, "
                f"underscores and hyphens after that (e.g. {sanitize_circuit_id(circuit_id)!r})",
            )
        folded = circuit_id.casefold()
        if folded in seen:
            raise VariationError(
                "duplicate_circuit_id",
                f"Circuit id {circuit_id!r} is duplicated (ids are case-insensitive)",
            )
        seen.add(folded)
        normalized.append(circuit)
    if not normalized:
        raise VariationError("circuits_empty", "At least one circuit is required")
    return normalized


def validate_variation_circuit_ids(
    circuits: list[CircuitDeck],
    variations: list[Variation],
) -> None:
    """Reject applies_to ids that name no input circuit."""
    known = {circuit.circuit_id.casefold(): circuit.circuit_id for circuit in circuits}
    for variation in variations:
        for circuit_id in variation.applies_to or []:
            if circuit_id.casefold() not in known:
                raise VariationError(
                    "missing_circuit_id",
                    f"Variation {variation.id or variation.kind!r} applies_to unknown "
                    f"circuit id {circuit_id!r}; the circuit ids in this call are "
                    + ", ".join(repr(name) for name in known.values()),
                )


def check_random_families(circuit_ids: Sequence[str], variations: Sequence[Variation]) -> None:
    """Refuse a circuit that two random entries apply to.

    The product of two random families on one deck is ill-defined, so a circuit
    takes at most one. Entries whose ``applies_to`` lists are disjoint run
    side by side in one call, each circuit drawing from its own entry.
    """
    random_entries = [item for item in variations if isinstance(item, RandomVariation)]
    for circuit_id in circuit_ids:
        applying = [item for item in random_entries if _applies(item, circuit_id)]
        if len(applying) > 1:
            names = ", ".join(
                repr(item.id) if item.id else "an unnamed entry" for item in applying
            )
            raise VariationError(
                "multiple_random_variations",
                f"Circuit {circuit_id!r} has {len(applying)} random variation entries "
                f"applying to it ({names}); a circuit takes at most one. Give each "
                "entry an applies_to list naming different circuits.",
            )


def check_simulator_draws(
    variations: Sequence[Variation], dialect: str | None, simulator_seed: int | None
) -> None:
    """Refuse ``simulator_draws`` where it cannot give each sample its own draws.

    It writes ngspice's ``.options seed`` into each case's deck, which ngspice
    reads before it evaluates the deck's random functions; what other
    simulators make of that card is not recorded. ``execution.simulator_seed``
    seeds every case alike, which is the opposite request.
    """
    entries = [
        item for item in variations if isinstance(item, RandomVariation) and item.simulator_draws
    ]
    if not entries:
        return
    name = repr(entries[0].id) if entries[0].id else "a random entry"
    if dialect != "ngspice":
        raise VariationError(
            "simulator_draws_unsupported",
            f"simulator_draws on {name} seeds ngspice's own random functions, and "
            f"this run uses {dialect or 'another simulator'}; set execution.simulator "
            "to ngspice, or drop simulator_draws.",
        )
    if simulator_seed is not None:
        raise VariationError(
            "simulator_draws_unsupported",
            f"simulator_draws on {name} gives each sample its own ngspice seed, and "
            "execution.simulator_seed gives every case the same one; drop one of them.",
        )


def assignment_family_size(variation: AssignVariation) -> int:
    """Return one assign entry's expansion size without reading a deck."""
    sizes = [len(values) for values in variation.assign.values()] + [
        len(item.values) for item in variation.instances
    ]
    if variation.combine == "zip":
        return sizes[0]
    count = 1
    for size in sizes:
        count *= size
    return count


def projected_case_count(circuit_id: str, variations: list[Variation]) -> int:
    """Count cases for one circuit without resolving assignment targets."""
    count = 1
    for variation in variations:
        if not _applies(variation, circuit_id):
            continue
        if isinstance(variation, AssignVariation):
            count *= assignment_family_size(variation)
        else:
            count *= variation.runs
    return count


def check_case_cap(total: int, max_cases: int) -> None:
    """Reject invalid or oversized experiment case counts."""
    if max_cases < 1:
        raise VariationError("case_cap", "max_cases must be at least 1")
    if total > max_cases:
        raise VariationError(
            "case_cap_exceeded",
            f"Variation expansion exceeds the configured maximum of {max_cases} experiment cases",
        )


def format_case_id(circuit_id: str, case_index: int) -> str:
    """Return the stable synthetic id for one expanded circuit case."""
    return f"{circuit_id}-case-{case_index:04d}"


def expand_variations(
    circuits: list[CircuitDeck],
    variations: list[Variation],
    *,
    max_cases: int = 1024,
    validate_applies_to: bool = True,
) -> list[ExpandedCase]:
    """Expand all circuit families in stable circuit/entry/value order."""
    circuits = normalize_circuit_decks(circuits)
    if validate_applies_to:
        validate_variation_circuit_ids(circuits, variations)
    native_entries = [item for item in variations if isinstance(item, PdkNativeVariation)]
    if len({item.id.casefold() for item in native_entries}) != len(native_entries):
        raise VariationError("duplicate_native_family", "native family ids must be unique")
    check_random_families([circuit.circuit_id for circuit in circuits], variations)
    projected = sum(projected_case_count(circuit.circuit_id, variations) for circuit in circuits)
    check_case_cap(projected, max_cases)

    expanded: list[ExpandedCase] = []
    for circuit in circuits:
        closure = _build_closure(circuit)
        families: list[list[tuple[dict[str, Any], tuple[ResolvedAssignment, ...]]]] = []
        random_variation: RandomVariation | None = None
        native_variation: PdkNativeVariation | None = None
        for variation in variations:
            if not _applies(variation, circuit.circuit_id):
                continue
            if isinstance(variation, PdkNativeVariation):
                if native_variation is not None or random_variation is not None:
                    raise VariationError(
                        "multiple_stochastic_families",
                        f"Circuit {circuit.circuit_id!r} accepts only one native or random family",
                    )
                native_variation = variation
                continue
            if isinstance(variation, RandomVariation):
                if native_variation is not None:
                    raise VariationError(
                        "multiple_stochastic_families",
                        f"Circuit {circuit.circuit_id!r} accepts only one native or random family",
                    )
                random_variation = variation
                head = _mismatch_head(variation.rules)
                mismatch_rules = [
                    rule for rule in variation.rules if isinstance(rule, MismatchRule)
                ]
                for rule in variation.rules:
                    if isinstance(rule, MismatchRule):
                        # Validated as a set, at the position of the first of
                        # them, so a rule is reported in declaration order the
                        # way it is applied.
                        if rule is head and closure.semantic_profile is None:
                            _validate_mismatch_rules(closure, mismatch_rules)
                        continue
                    _resolve_random_rule_targets(closure, rule)
                continue
            families.append(_resolve_assign_family(closure, variation))

        combinations: list[tuple[dict[str, Any], tuple[ResolvedAssignment, ...]]] = [({}, ())]
        for family in families:
            next_combinations = []
            for prior_assignments, prior_edits in combinations:
                for assignments, edits in family:
                    prior_targets = {target.casefold(): target for target in prior_assignments}
                    incoming_targets = {target.casefold(): target for target in assignments}
                    overlap = prior_targets.keys() & incoming_targets.keys()
                    if overlap:
                        targets_text = ", ".join(
                            sorted(prior_targets[target] for target in overlap)
                        )
                        raise VariationError(
                            "duplicate_assignment_target",
                            f"Circuit {circuit.circuit_id!r} assigns target(s) "
                            f"{targets_text} in more than one assign entry",
                        )
                    next_combinations.append(
                        ({**prior_assignments, **assignments}, (*prior_edits, *edits))
                    )
            combinations = next_combinations

        if random_variation is not None:
            sample_indices: tuple[int | None, ...] = tuple(range(random_variation.runs))
        elif native_variation is not None:
            sample_indices = tuple(range(native_variation.runs))
        else:
            sample_indices = (None,)
        circuit_index = 0
        for assignments, edits in combinations:
            for sample_index in sample_indices:
                expanded.append(
                    ExpandedCase(
                        circuit_id=circuit.circuit_id,
                        case_index=circuit_index,
                        assignments=dict(assignments),
                        edits=edits,
                        random=random_variation,
                        random_index=(
                            random_variation.sample_start + sample_index
                            if random_variation is not None and sample_index is not None
                            else None
                        ),
                        native=native_variation,
                        native_index=(
                            native_variation.sample_start + sample_index
                            if native_variation is not None and sample_index is not None
                            else None
                        ),
                    )
                )
                circuit_index += 1
                check_case_cap(len(expanded), max_cases)
    return expanded


def random_identity(
    variation: RandomVariation, sample_index: int, circuit_id: str
) -> dict[str, Any]:
    """The assignments that name a random case's sample: its index, its seed,
    its entry's id and, with ``simulator_draws``, the seed ngspice draws the
    sample's own random functions from. The job record keeps a case's
    assignments, not the request, so these are what a later reader replays a
    sample from.
    """
    identity: dict[str, Any] = {"_random_run": sample_index}
    if variation.seed is not None:
        identity["_random_seed"] = variation.seed
    if variation.id is not None:
        identity["_random_id"] = variation.id
    if variation.simulator_draws:
        identity["_random_simulator_seed"] = simulator_seed_for(
            variation, circuit_id, sample_index
        )
    return identity


def simulator_seed_for(variation: RandomVariation, circuit_id: str, sample_index: int) -> int:
    """The seed ngspice draws a sample's ``agauss``, ``gauss``, ``aunif`` and
    ``unif`` from, for an entry with ``simulator_draws``.

    Derived from the entry's seed and the sample's stream
    (``random_sample_key``), like the values the server draws, so each corner
    of one sample runs with the same seed and sample k of any run gets k's
    seed again. In ``1..SEED_MAX``: ngspice skips a seed that is not a
    positive ``int``.
    """
    # run_experiments gives every random entry a seed before it expands one.
    assert variation.seed is not None, "a random entry is seeded before expansion"
    key = f"{variation.seed}:{random_sample_key(circuit_id, sample_index)}:simulator"
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big") % SEED_MAX + 1


def _deck_seed_sites(closure: _DeckClosure) -> list[str]:
    """Each option card in the closure that may set ngspice's seed
    (``ngspice_driver.deck_seeds``), as ``file:line``."""
    lexed = [file.lexed(file.text) for file in closure.files]
    return [
        f"{closure.files[index].path.name}:{card.line_start}"
        for index, card, _ in deck_seeds(lexed)
    ]


def _check_deck_seed(closure: _DeckClosure, cases: Sequence[ExpandedCase]) -> None:
    """Refuse a deck that sets ngspice's seed itself when one of its cases
    draws with ``simulator_draws``.

    ngspice reads every seed option and the first in the deck wins (it collects
    them in reverse, ``options.c:inp_getopts``, measured on ngspice-42), so a
    seed the deck sets itself would fix every sample's draws, or be overridden,
    depending on where each sits (``ngspice_driver.deck_seeds``).
    """
    if not any(
        case.random is not None and case.random.simulator_draws
        for case in cases
        if case.circuit_id == closure.circuit_id
    ):
        return
    sites = _deck_seed_sites(closure)
    if sites:
        raise VariationError(
            "deck_sets_simulator_seed",
            f"Circuit {closure.circuit_id!r} sets ngspice's random seed itself "
            f"({', '.join(sites)}), so simulator_draws cannot give each sample its "
            "own; remove that seed option, or drop simulator_draws.",
        )


def _seed_card(case: ExpandedCase) -> str | None:
    """The ``.options seed`` card a case of an entry with ``simulator_draws``
    adds to its deck, or None."""
    if case.random is None or not case.random.simulator_draws:
        return None
    seed = simulator_seed_for(case.random, case.circuit_id, case.random_index or 0)
    return f".options seed={seed}\n"


def random_sample_key(circuit_id: str, sample_index: int) -> str:
    """The stream a random sample draws from: its circuit and sample index.

    Not the case's position in the expanded list, which moves when a corner is
    added, nor its assign values: every case of one sample draws the same
    values, so a sample is the same die at each corner of a sweep.
    """
    return f"{circuit_id}:sample{sample_index}"


def materialize_variants(
    circuit: CircuitDeck,
    cases: list[ExpandedCase],
    output_dir: Path,
) -> list[MaterializedCase]:
    """Write stable ``case-NNNN`` deck variants into a staged circuit directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = circuit.path.suffix if circuit.path.suffix.lower() in RUN_DECK_SUFFIXES else ".cir"
    closure = _build_closure(circuit)
    _check_deck_seed(closure, cases)
    captured_digests = {
        file.path.resolve(): file.sha256
        or hashlib.sha256(encode_spice_text(file.text, file.codec)).hexdigest()
        for file in circuit.includes
    }
    materialized: list[MaterializedCase] = []
    zero_edit_lineage: tuple[SourceLineage, ...] | None = None
    for case in cases:
        if case.circuit_id != circuit.circuit_id:
            continue
        texts = closure.texts()
        unchanged_case = not case.edits and case.random is None
        assignments = dict(case.assignments)
        structured = [edit.instance_edit for edit in case.edits if edit.instance_edit is not None]
        ordinary = tuple(
            edit for edit in case.edits if edit.kind not in {"structured", "instance_param"}
        )
        aliases = tuple(edit for edit in case.edits if edit.kind == "instance_param")
        rules = case.random.rules if case.random is not None else []
        sampler = (
            MCSampler(case.random.seed).derive(
                random_sample_key(case.circuit_id, case.random_index or 0)
            )
            if case.random is not None
            else None
        )
        if not unchanged_case:
            _validate_write_sets(closure, ordinary, ())
            _apply_assignments(closure, texts, ordinary)
        ordinary_rules = [rule for rule in rules if not isinstance(rule, MismatchRule)]
        if ordinary_rules:
            assert sampler is not None
            assignments.update(_apply_random_rules(closure, texts, ordinary_rules, sampler))
        case_closure = closure
        lineage: tuple[SourceLineage, ...] = ()
        mismatch_rules = [rule for rule in rules if isinstance(rule, MismatchRule)]
        needs_editor = closure.semantic_profile is not None and bool(
            structured or aliases or mismatch_rules
        )
        if needs_editor:
            assert closure.semantic_profile is not None
            inputs = _closure_files(closure, texts)
            origins = source_origins(
                _closure_files(closure, closure.texts()), inputs, closure.semantic_profile
            )
            editor = TargetEditor(inputs, closure.semantic_profile, origins=origins)
            as_written = editor.hierarchy
            structured.extend(_legacy_instance_edits(editor.hierarchy, aliases))
            _validate_write_sets(closure, ordinary, structured, editor.hierarchy, rules, origins)
            _require_instance_parameters(editor.hierarchy, structured)
            editor.apply(structured)
            final_files = editor.result()
            if mismatch_rules:
                assert sampler is not None
                final_editor = TargetEditor(
                    final_files, closure.semantic_profile, editor.cloned, editor.output_origins()
                )
                mismatch, draws = _nested_mismatch_edits(
                    final_editor.hierarchy, mismatch_rules, sampler, final_editor
                )
                _require_instance_parameters(final_editor.hierarchy, mismatch)
                final_editor.apply(mismatch)
                final_files = final_editor.result()
                editor = final_editor
            else:
                draws = {}
            lineage = editor.lineage(_refuse_a_changed_m_rewrite(as_written, final_files))
            assignments.update(draws)
            base_files = [
                ClosureFile(
                    file.index,
                    file.path,
                    closure.files[file.index].text if file.index < len(closure.files) else "",
                )
                for file in final_files
            ]
            case_closure = _case_closure(closure, base_files)
            texts = {file.index: file.text for file in final_files}
        else:
            if structured:
                raise VariationError(
                    "semantic_profile_required",
                    "structured targeting requires an explicit semantic_profile",
                )
            if aliases:
                # Refused when the alias resolved (``_resolve_instance_param``);
                # a case expanded elsewhere is refused here by the same rule.
                _refuse_descent_without_profile(
                    closure, f"target {aliases[0].target!r} {_ALIAS_NEEDS_BODY}"
                )
            if mismatch_rules:
                assert sampler is not None
                assignments.update(_apply_random_rules(closure, texts, mismatch_rules, sampler))
            if circuit.record_source_lineage:
                if closure.semantic_profile is None:
                    raise VariationError(
                        "semantic_profile_required",
                        "source lineage requires an explicit semantic_profile",
                    )
                if unchanged_case and zero_edit_lineage is not None:
                    lineage = zero_edit_lineage
                else:
                    lineage = source_lineage(
                        _closure_files(closure, closure.texts()),
                        _closure_files(closure, texts),
                        closure.semantic_profile,
                    )
                    if unchanged_case:
                        zero_edit_lineage = lineage
        if case.random is not None and case.random_index is not None:
            assignments.update(random_identity(case.random, case.random_index, case.circuit_id))
        text, written = _write_case_includes(case_closure, texts, case.case_index)
        seed_card = _seed_card(case)
        if seed_card is not None:
            # Before .END, so no card the lineage above names moves.
            text = inject_card_before_end(text, seed_card, deck=True)
        path = output_dir / f"case-{case.case_index:04d}{suffix}"
        data = encode_spice_text(text, case_closure.files[0].codec)
        written[circuit.path.resolve()] = (path.resolve(), hashlib.sha256(data).hexdigest())
        destinations = {source: destination for source, (destination, _) in written.items()}
        # Each file the case reads, where it reads it, and the digest of those
        # bytes: its own copy where it wrote one, else the shared staged file.
        file_digests = [
            written[source] if source in written else (source, captured_digests[source])
            for source in (file.path.resolve() for file in case_closure.files)
        ]
        lineage = tuple(
            SourceLineage(
                replace(
                    item.case_source,
                    path=str(
                        destinations.get(Path(item.case_source.path), Path(item.case_source.path))
                    ),
                ),
                item.staged_source,
            )
            for item in lineage
        )
        atomic_write_bytes(path, data, durable=True)
        materialized.append(
            MaterializedCase(
                case_id=case.case_id,
                circuit_id=case.circuit_id,
                case_index=case.case_index,
                path=path,
                text=text,
                sha256=file_digests[0][1],
                assignments=assignments,
                source_lineage=lineage,
                file_digests=tuple(file_digests),
                copied_from=tuple(
                    (destination, source) for source, (destination, _) in written.items()
                ),
            )
        )
    return materialized


def _applies(
    variation: AssignVariation | RandomVariation | PdkNativeVariation, circuit_id: str
) -> bool:
    return variation.applies_to is None or circuit_id.casefold() in {
        item.casefold() for item in variation.applies_to
    }


#: A name a ``.param`` card sets: a word, then ``=``.
_PARAM_NAME_RE = re.compile(r"([A-Za-z_][\w.$]*)\s*=")
#: What ends a word of a card that cannot be split into parts.
_UNREAD_WORD_END = re.compile(r"[\s(){}=,\"';]+")


@dataclass(frozen=True)
class _UnreadDeclaration:
    """A card that cannot be split into parts and may declare a target."""

    card: SpiceCard
    error: SpiceLexError
    what: str  # "part", ".model" or ".param"
    name: str = ""  # as the card writes it


def _unread_declarations(card: SpiceCard) -> tuple[set[str], _UnreadDeclaration] | None:
    """The names a card that cannot be split into parts may declare, as it
    writes them, and what the card is; None for a card that can be read or
    declares no target. Every candidate counts, so a name is never missed,
    and a variation of it is refused rather than made on another copy."""
    if card.kind not in ("param", "instance", "model"):
        return None
    try:
        tokenize_body(card.body)
    except SpiceLexError as exc:
        words = [word for word in _UNREAD_WORD_END.split(card.body) if word]
        if card.kind == "param":
            names, what = set(_PARAM_NAME_RE.findall(card.body)), ".param"
        elif card.kind == "instance":
            names, what = ({card.name or words[0]} if words else set()), "part"
        else:
            names, what = ({card.name or words[1]} if len(words) > 1 else set()), ".model"
        return names, _UnreadDeclaration(card, exc, what)
    return None


def _refuse_unread(
    closure: _DeckClosure, pattern: str, *, kinds: tuple[str, ...], what: str, target: str
) -> None:
    """Refuse a target that a card that cannot be split into parts may name
    (``_DeckTargets.unread``): the copy that can be read is not known to be
    the one the circuit runs with, and a glob would leave the card out of a
    set it reports whole. ``pattern`` is case-folded; ``kinds`` are the
    cards that can answer to it. The refusal is the one for a card that
    cannot be read (``spice_lex_views.unreadable_card``), saying why the
    variation needs it."""
    for file in closure.files:
        for name, declarations in file.targets.unread.items():
            names = (name, *(n.casefold() for n in _other_names(name, file.targets.exported)))
            if pattern not in names and not (
                _is_glob(pattern) and any(fnmatch.fnmatchcase(n, pattern) for n in names)
            ):
                continue
            for declared in declarations:
                if declared.what in kinds:
                    raise unreadable_card(
                        declared.card,
                        declared.error,
                        file.path.name,
                        why=(
                            f"In circuit {closure.circuit_id!r}, the {what} {target!r} may "
                            f"name the {declared.what} {declared.name!r} it declares, so the "
                            "variation cannot tell which declaration it edits."
                        ),
                    )


def _param_assignments(card: SpiceCard) -> list[tuple[str, Token]]:
    """The ``name=value`` parts of a ``.param`` card with their names
    (``spice_lex_views.assigned_params``), or none for a card that cannot be
    split into parts (``spice_lex.unreadable_cards``): the names it sets are
    not known, so no variation targets or edits it; a target it may name is
    refused (``_refuse_unread``), and the linter reports it."""
    try:
        return assigned_params(card)
    except SpiceLexError:
        return []


def _deck_targets(text: str, source: Path, depth: int) -> _DeckTargets:
    params: dict[str, list[_Site]] = {}
    components: dict[str, list[_Site]] = {}
    models_by_ref: dict[str, str] = {}
    model_names: dict[str, list[_Site]] = {}
    aliases: dict[str, list[_Site]] = {}
    unread: dict[str, list[_UnreadDeclaration]] = {}
    lexed = _lexed_file(text, depth)
    exported = exported_names(lexed.cards)
    cards = lexed.read
    for card, section in zip(cards, card_sections(cards, source, depth), strict=True):
        if (unread_card := _unread_declarations(card)) is not None:
            names, declared = unread_card
            for name in names:
                unread.setdefault(name.casefold(), []).append(replace(declared, name=name))
            continue
        if card.kind == "param":
            for key, _token in _param_assignments(card):
                params.setdefault(key.casefold(), []).append(_Site(key, card.scope, section))
        elif card.kind == "model" and card.name:
            model_names.setdefault(card.name.casefold(), []).append(
                _Site(card.name, card.scope, section)
            )
        elif card.kind == "instance" and card.name:
            try:
                view = InstanceLine.from_card(card)
            except ValueError:
                continue
            site = _Site(view.ref, card.scope, section)
            components.setdefault(view.ref.casefold(), []).append(site)
            for alias in _other_names(view.ref, exported):
                aliases.setdefault(alias.casefold(), []).append(site)
            if view.model is not None:
                models_by_ref.setdefault(view.ref.casefold(), view.ref)
    return _DeckTargets(
        params=params,
        components=components,
        models_by_ref=models_by_ref,
        model_names=model_names,
        aliases=aliases,
        unread=unread,
        exported=exported,
    )


def _other_names(ref: str, exported: dict[str, str]) -> tuple[str, ...]:
    """Every other name the part ``ref`` answers to as a target: those of the
    name LTspice exported it under (``spice_lex_ops.exported_part``),
    which is ``ref`` itself in LTspice's copy of an export and the name the
    copy records in ngspice's (``spice_lex_ops.exported_names``). ``R§Load``
    answers to ``RLoad`` and ``Load``; ``RLoad`` in ngspice's copy answers to
    ``R§Load`` and ``Load``."""
    part = exported_part(ref, exported)
    names = () if part is None else part.names()
    return tuple(name for name in names if name.casefold() != ref.casefold())


def _build_closure(circuit: CircuitDeck) -> _DeckClosure:
    """Project a deck and its staged includes into one addressable namespace."""
    files = [
        _ClosureFile(
            index=index,
            path=path,
            text=text,
            targets=_deck_targets(text, path, closure_depth(index)),
            codec=codec,
        )
        for index, (path, text, codec) in enumerate(
            [(circuit.path, circuit.text, circuit.codec)]
            + [(include.path, include.text, include.codec) for include in circuit.includes]
        )
    ]
    return _DeckClosure(
        circuit_id=circuit.circuit_id,
        files=tuple(files),
        semantic_profile=circuit.semantic_profile,
        family=circuit.family,
    )


def _select_target_file(
    closure: _DeckClosure,
    matches: list[int],
    *,
    what: str,
    target: str,
) -> int:
    """Resolve an exact-name target that several closure files declare.

    Only exact names come here — a glob or a prefix is a set query and is
    applied to every file it matches, so it has nothing to disambiguate.

    The root deck wins outright: that is where a target resolved before the
    closure was searched at all, so extending the search can only add reach,
    never move an existing target somewhere else. Between two includes there is
    no such tiebreak, so the caller is told which files collided rather than
    handed a silent pick.
    """
    if 0 in matches:
        return 0
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(sorted(closure.files[index].path.name for index in matches))
    raise VariationError(
        "ambiguous_target",
        f"Circuit {closure.circuit_id!r}: {what} {target!r} names one declaration "
        f"but is declared in more than one included file ({names}) and not in the "
        "deck itself; declare it in the deck to say which one the variation means "
        "(a glob or prefix target would instead have been applied to every match)",
    )


def _site_label(site: _Site) -> str:
    where = f".subckt {path_text(site.scope)}" if site.scope else "top level"
    if site.section is not None:
        return f"{where} of section {site.section!r}"
    return where


def _select_site(
    closure: _DeckClosure,
    file_index: int,
    sites: list[_Site],
    *,
    what: str,
    target: str,
) -> _Site:
    """Resolve an exact-name target that one file declares more than once.

    Same precedence as the cross-file rule, one level down: the declaration
    that is unconditionally live at the file's top level wins, because that is
    the one a caller naming the deck's own target means. Two declarations that
    are equally buried — one per ``.subckt``, or one per library section — have
    no such tiebreak, and picking either would edit half a circuit and report
    a whole one.
    """
    if len(sites) == 1:
        return sites[0]
    outermost = [site for site in sites if not site.scope and site.section is None]
    if len(outermost) == 1:
        return outermost[0]
    labels = sorted({_site_label(site) for site in sites})
    # Declarations that share a site have no tiebreak to reach for, so the
    # advice cannot be "move one there" — they are already there.
    if len(labels) == 1:
        where, advice = f"all at {labels[0]}", "give them distinct names"
    else:
        where = f"at {', '.join(labels)}"
        advice = "give them distinct names, or move the one you mean to the file's top level"
    raise VariationError(
        "ambiguous_target",
        f"Circuit {closure.circuit_id!r}: {what} {target!r} has {len(sites)} "
        f"declarations in {closure.files[file_index].path.name} ({where}); a "
        f"variation edits one declaration, so {advice}",
    )


def _resolve_assign_family(
    closure: _DeckClosure,
    variation: AssignVariation,
) -> list[tuple[dict[str, Any], tuple[ResolvedAssignment, ...]]]:
    target_values = list(variation.assign.items())
    structured = {
        canonical_target(item.instance, item.attribute, item.parameter): item
        for item in variation.instances
    }
    if len(structured) != len(variation.instances):
        raise VariationError("duplicate_assignment_target", "duplicate structured assignment")
    if structured and closure.semantic_profile is None:
        raise VariationError(
            "semantic_profile_required",
            "structured targeting requires an explicit semantic_profile",
        )
    target_values.extend((key, item.values) for key, item in structured.items())
    folded_targets = [target.casefold() for target, _ in target_values]
    if len(set(folded_targets)) != len(folded_targets):
        raise VariationError(
            "duplicate_assignment_target",
            f"Circuit {closure.circuit_id!r} assigns the same target more than "
            "once with different casing",
        )
    if variation.combine == "zip":
        rows = zip(*(values for _, values in target_values), strict=True)
    else:
        rows = product(*(values for _, values in target_values))
    family = []
    for row in rows:
        assignments: dict[str, Any] = {}
        edits: list[ResolvedAssignment] = []
        for (target, _), value in zip(target_values, row, strict=True):
            assignments[target] = value
            if target in structured:
                item = structured[target]
                edits.append(
                    ResolvedAssignment(
                        target,
                        "structured",
                        value,
                        instance_edit=InstanceEdit(
                            tuple(item.instance), item.attribute, value, item.parameter
                        ),
                    )
                )
            else:
                edits.extend(_resolve_assignment(closure, target, value))
        family.append((assignments, tuple(edits)))
    return family


def _is_model_swap_target(target: str) -> bool:
    """Whether an ``assign`` target is a ``REF@model`` swap, whose values are
    model names (an ``X1:param`` target is a per-instance mismatch instead)."""
    return ":" not in target and target.casefold().endswith("@model")


def _unmatched_target(closure: _DeckClosure, target: str, message: str) -> VariationError:
    """The ``ambiguous_target`` refusal of a ``target`` that names nothing in
    ``closure``, with what a reading of its files as 8-bit text adds
    (``encoding.unmatched_name_note``)."""
    texts: list[tuple[CircuitPart, str, str]] = [
        ("deck" if file.is_deck else "include", file.text, file.codec) for file in closure.files
    ]
    note = unmatched_name_note(target, texts=texts)
    return VariationError("ambiguous_target", message if note is None else f"{message}. {note}")


def _resolve_assignment(
    closure: _DeckClosure,
    target: str,
    value: ScalarValue,
) -> tuple[ResolvedAssignment, ...]:
    """Bind one assignment to every closure file it edits.

    A ``REF@model`` target is a glob, so it fans out: one edit per file that
    holds a match. An exact ``.param``/component name binds to a single file.
    """
    if ":" in target:
        return _resolve_instance_param(closure, target, value)
    if _is_model_swap_target(target):
        pattern = target[:-6].casefold()
        _refuse_unread(closure, pattern, kinds=("part",), what="model-swap target", target=target)
        edits: list[ResolvedAssignment] = []
        for file in closure.files:
            refs = tuple(
                ref
                for folded, ref in file.targets.models_by_ref.items()
                if fnmatch.fnmatchcase(folded, pattern)
            )
            if refs:
                edits.append(
                    ResolvedAssignment(
                        target=target,
                        kind="model",
                        value=value,
                        refs=refs,
                        file_index=file.index,
                    )
                )
        if not edits:
            raise _unmatched_target(
                closure,
                target,
                f"Circuit {closure.circuit_id!r}: model-swap target {target!r} "
                f"matches no model-bearing component{_closure_scope(closure)}",
            )
        return tuple(edits)

    folded = target.casefold()
    _refuse_unread(closure, folded, kinds=(".param", "part"), what="target", target=target)
    # File precedence is the outer test and kind precedence the inner one: a
    # .param still beats a same-named component, but only within the one file
    # that owns the target, so an include can never shadow the root deck.
    matches = [
        file.index
        for file in closure.files
        if folded in file.targets.params or file.targets.component_sites(folded)
    ]
    if not matches:
        raise _unmatched_target(
            closure,
            target,
            f"Circuit {closure.circuit_id!r}: target {target!r} is neither a declared "
            f".param, a component reference, nor a REF@model/model-glob target"
            f"{_closure_scope(closure)}",
        )
    index = _select_target_file(closure, matches, what="target", target=target)
    targets = closure.files[index].targets
    if folded in targets.params:
        _require_numeric_assignment(closure.circuit_id, target, value)
        site = _select_site(closure, index, targets.params[folded], what="target", target=target)
        return (
            ResolvedAssignment(
                target=target,
                kind="param",
                value=value,
                refs=(site.name,),
                file_index=index,
                site=site,
            ),
        )
    site = _select_site(
        closure, index, targets.component_sites(folded), what="target", target=target
    )
    return (
        ResolvedAssignment(
            target=target,
            kind="component",
            value=value,
            refs=(site.name,),
            file_index=index,
            site=site,
        ),
    )


_INSTANCE_PARAM_RE = re.compile(
    r"^(?P<instance>[A-Za-z][^\s:]*):(?P<param>[A-Za-z_][A-Za-z0-9_]*)$"
)


def _resolve_instance_param(
    closure: _DeckClosure,
    target: str,
    value: ScalarValue,
) -> tuple[ResolvedAssignment, ...]:
    """Bind a per-instance mismatch target such as ``X1:delvto``.

    ``X1:delvto`` names the single MOS device inside ``X1``; ``X1.M0:delvto``
    names one device in a body that holds several, and is required there.
    Only the two parameters the mismatch draw owns are addressable this way —
    anything else would be a general hierarchical-parameter feature, which this
    is not.

    Resolution stops at the shape here. Which inner device the instance names
    is settled once per case, over all such targets together, because the
    patched device subcircuit is cloned once and two independently resolved
    targets would clone it twice.
    """
    match = _INSTANCE_PARAM_RE.match(target)
    if match is None:
        raise VariationError(
            "invalid_instance_param_target",
            f"Circuit {closure.circuit_id!r}: target {target!r} is not a per-instance "
            "parameter target; write INSTANCE:PARAM (for example 'X1:delvto', or "
            "'X1.M0:delvto' when the subcircuit holds more than one device)",
        )
    instance = match.group("instance")
    param = match.group("param").casefold()
    if param not in (VTH_PARAM, MOBILITY_PARAM):
        raise VariationError(
            "invalid_instance_param_target",
            f"Circuit {closure.circuit_id!r}: target {target!r} sets {param!r}, but "
            f"only {VTH_PARAM} (a shift of the signed threshold) and {MOBILITY_PARAM} "
            "(a mobility multiplier) can be set per instance",
        )
    if closure.semantic_profile is None:
        _refuse_descent_without_profile(closure, f"target {target!r} {_ALIAS_NEEDS_BODY}")
    folded = target.casefold()
    _refuse_unread(closure, folded, kinds=(".param", "part"), what="target", target=target)
    clashes = sorted(
        {
            file.path.name
            for file in closure.files
            if folded in file.targets.params or folded in file.targets.components
        }
    )
    if clashes:
        raise VariationError(
            "ambiguous_target",
            f"Circuit {closure.circuit_id!r}: target {target!r} reads as a per-instance "
            f"{param} target but is also declared as a .param or component in "
            f"{', '.join(clashes)}; rename one of them so the target names one thing",
        )
    _require_numeric_assignment(closure.circuit_id, target, value)
    return (
        ResolvedAssignment(
            target=target,
            kind="instance_param",
            value=value,
            refs=(instance,),
            instance_param=param,
        ),
    )


def _closure_files(closure: _DeckClosure, texts: dict[int, str]) -> list[ClosureFile]:
    """Project the closure into the mismatch draw's view of it."""
    return [
        ClosureFile(index=file.index, path=file.path, text=texts[file.index])
        for file in closure.files
    ]


def _closure_scope(closure: _DeckClosure) -> str:
    """Name what was searched, so a miss reads as a miss and not a blind spot."""
    includes = len(closure.files) - 1
    if not includes:
        return " in the deck, which includes no other file"
    return f" in the deck or its {includes} included file(s)"


def _require_numeric_assignment(
    circuit_id: str,
    target: str,
    value: ScalarValue,
) -> None:
    if not isinstance(value, str):
        return
    try:
        parse_plain_value(value)
    except ValueError as exc:
        raise VariationError(
            "invalid_assignment_value",
            f"Circuit {circuit_id!r}: target {target!r} requires a plain "
            f"number or SI-suffix SPICE value, got {value!r}",
        ) from exc


def _is_glob(pattern: str) -> bool:
    """Whether a target holds a wildcard, which makes it a set query."""
    return any(char in pattern for char in "*?[")


def _resolve_random_rule_targets(
    closure: _DeckClosure,
    rule: ComponentRule | ParamRule | ModelRule,
) -> tuple[_RuleTarget, ...]:
    """Bind one random rule to every closure file it perturbs.

    Expansion and materialization both route through here, so a rule can never
    validate against one file and then be applied to another. Mismatch rules do
    not: they are resolved as a set rather than one at a time (see
    ``_apply_mismatch_rules``), through ``_descend`` — which expansion calls
    too, so they get the same guarantee.

    A component glob is a set query: it means every match, and a match set that
    stops at the root deck is a Monte Carlo that varies half the devices while
    reporting a full one. An exact ``.param`` or ``.model`` name is a singular
    reference and still resolves to one file and one declaration inside it —
    and that declaration travels with the target, so the edit lands where
    resolution said it would.
    """
    if isinstance(rule, ComponentRule):
        pattern = rule.target.casefold()
        _refuse_unread(
            closure, pattern, kinds=("part",), what="random component target", target=rule.target
        )
        by_ref: dict[str, list[tuple[_ClosureFile, _Site]]] = {}
        for file in closure.files:
            for folded, sites in file.targets.components.items():
                # A part exported as ``R§Load`` answers to ``RLoad`` and ``Load``
                # too, so a target works on either simulator's copy of the deck.
                names = (
                    folded,
                    *(n.casefold() for n in _other_names(folded, file.targets.exported)),
                )
                if any(fnmatch.fnmatchcase(name, pattern) for name in names):
                    by_ref.setdefault(folded, []).extend((file, site) for site in sites)
        if not by_ref:
            raise _unmatched_target(
                closure,
                rule.target,
                f"Circuit {closure.circuit_id!r}: random component target {rule.target!r} "
                f"matches no component{_closure_scope(closure)}",
            )
        if len(by_ref) > 1 and not _is_glob(pattern):
            # One plain name that is one part's reference and another's other
            # name: no target can mean one of them on both simulators.
            raise VariationError(
                "ambiguous_target",
                f"Circuit {closure.circuit_id!r}: random component target {rule.target!r} "
                f"names {len(by_ref)} components ({', '.join(sorted(by_ref))}); name the "
                "one you mean as the deck writes it",
            )
        _refuse_repeated_reference(closure, rule.target, by_ref)
        refs_by_file: dict[int, set[str]] = {}
        for folded, hits in by_ref.items():
            for file, _ in hits:
                refs_by_file.setdefault(file.index, set()).add(folded)
        return tuple(
            _RuleTarget(file=closure.files[index], refs=frozenset(refs))
            for index, refs in sorted(refs_by_file.items())
        )

    if isinstance(rule, ParamRule):
        what, miss = "random param target", "is not a declared .param"
        sites_by_file = {file.index: file.targets.params for file in closure.files}
    else:
        what, miss = "random model target", "has no .model card"
        sites_by_file = {file.index: file.targets.model_names for file in closure.files}
    folded = rule.target.casefold()
    kinds = (".param",) if isinstance(rule, ParamRule) else (".model",)
    _refuse_unread(closure, folded, kinds=kinds, what=what, target=rule.target)
    matches = [index for index, sites in sites_by_file.items() if folded in sites]
    if not matches:
        raise VariationError(
            "ambiguous_target",
            f"Circuit {closure.circuit_id!r}: {what} {rule.target!r} {miss}"
            f"{_closure_scope(closure)}",
        )
    index = _select_target_file(closure, matches, what=what, target=rule.target)
    site = _select_site(
        closure,
        index,
        sites_by_file[index][folded],
        what=what,
        target=rule.target,
    )
    return (_RuleTarget(file=closure.files[index], site=site),)


def _refuse_repeated_reference(
    closure: _DeckClosure,
    target: str,
    by_ref: dict[str, list[tuple[_ClosureFile, _Site]]],
) -> None:
    """Refuse a glob whose match set holds one reference more than once.

    Every match draws its own value from a stream keyed by the reference, so a
    reference declared at two sites — two ``.subckt`` bodies, or two files — is
    perturbed twice with two different numbers while the receipt records
    whichever was written last. The deck and the receipt then describe
    different circuits. There is no tiebreak to reach for the way an exact
    target has one: the glob asked for every match, and both are matches.
    """
    for hits in by_ref.values():
        if len(hits) < 2:
            continue
        labels = ", ".join(
            sorted({f"{file.path.name} {_site_label(site)}" for file, site in hits})
        )
        raise VariationError(
            "ambiguous_target",
            f"Circuit {closure.circuit_id!r}: random component target {target!r} matches "
            f"{hits[0][1].name!r} at {len(hits)} declarations ({labels}); each match draws "
            "its own value, so one reference declared twice would be perturbed with two "
            "different values and reported with one — give the declarations distinct "
            "references, or narrow the target to the one you mean",
        )


def _apply_assignments(
    closure: _DeckClosure,
    texts: dict[int, str],
    edits: tuple[ResolvedAssignment, ...],
) -> None:
    by_file: dict[int, list[ResolvedAssignment]] = {}
    for edit in edits:
        # A per-instance target is written by the hierarchy editor
        # (``_legacy_instance_edits``); the caller passes none here.
        assert edit.kind != "instance_param"
        by_file.setdefault(edit.file_index, []).append(edit)
    for index, file_edits in by_file.items():
        file = closure.files[index]
        lexed = file.lexed(texts[index])
        cards = lexed.read
        for edit in file_edits:
            if edit.kind == "model":
                for ref in edit.refs:
                    _set_instance_model(cards, ref, str(edit.value))
                continue
            assert edit.site is not None
            if edit.kind == "param":
                _set_param_value_on_cards(cards, edit.site, edit.value, file=file)
            else:
                _set_component_value(cards, edit.site, edit.value, file=file)
        texts[index] = emit(lexed.cards)


def _card_at_site(
    cards: list[SpiceCard],
    matches: list[int],
    site: _Site,
    *,
    file: _ClosureFile,
    what: str,
) -> int:
    """Find the declaration resolution chose among the cards being rewritten.

    Resolution owns the precedence rule — ``_select_site`` — and records where
    it landed; this only looks that place back up. Writing the rule a second
    time here is what would let the two drift, after which an edit lands
    somewhere the receipt does not describe.
    """
    if len(matches) == 1:
        return matches[0]
    sections = card_sections(cards, file.path, file.depth)
    at_site = [
        index
        for index in matches
        if cards[index].scope == site.scope and sections[index] == site.section
    ]
    if len(at_site) == 1:
        return at_site[0]
    raise VariationError(
        "ambiguous_target",
        f"{what} resolved to {_site_label(site)} in {file.path.name}, which now holds "
        f"{len(at_site)} matching declarations",
    )


def _param_tokens(cards: list[SpiceCard], name: str) -> list[tuple[int, Token]]:
    """Every ``name=value`` token any ``.param`` card declares, with its card."""
    target = name.casefold()
    tokens: list[tuple[int, Token]] = []
    for index, card in enumerate(cards):
        if card.kind != "param":
            continue
        for key, token in _param_assignments(card):
            if key.casefold() == target:
                tokens.append((index, token))
    return tokens


def _chosen_param_token(
    cards: list[SpiceCard],
    site: _Site,
    *,
    file: _ClosureFile,
) -> tuple[int, Token] | None:
    """The one ``name=value`` token the site names, with its card.

    ``None`` says no card declares that name any more, which is a different
    answer from "several do" — folding the two together reported a naming
    collision as a missing nominal.
    """
    tokens = _param_tokens(cards, site.name)
    if not tokens:
        return None
    chosen = _card_at_site(
        cards,
        [index for index, _ in tokens],
        site,
        file=file,
        what=f".param {site.name!r}",
    )
    return next((index, token) for index, token in tokens if index == chosen)


def _set_param_value_on_cards(
    cards: list[SpiceCard],
    site: _Site,
    value: ScalarValue,
    *,
    file: _ClosureFile,
) -> None:
    chosen = _chosen_param_token(cards, site, file=file)
    if chosen is None:
        raise VariationError(
            "ambiguous_target",
            f".param {site.name!r} disappeared during expansion",
        )
    index, token = chosen
    cards[index].replace_span(
        token.body_offset,
        token.body_end,
        f"{token.key}={_render_scalar(value)}",
    )


def _instance_view(card: SpiceCard, ref: str, what: str, source: object = None) -> InstanceLine:
    """Read an instance card, naming the reference when the card will not parse.

    A declaration the tokenizer refuses is skipped while the target index is
    built, so the ambiguity guards never see it and cannot tell whether it is a
    second declaration of the reference they cleared. The writer meets it
    anyway, and refuses it as any reader refuses such a card
    (``spice_lex_views.unreadable_card``), saying which reference it was.
    """
    try:
        return InstanceLine.from_card(card)
    except UnreadableCardError as exc:
        raise unreadable_card(
            card,
            exc,
            source,
            why=f"The {what.lower()} {ref!r} cannot be resolved to one declaration.",
        ) from exc


def _instance_cards(cards: list[SpiceCard], ref: str) -> list[int]:
    target = ref.casefold()
    return [
        index
        for index, card in enumerate(cards)
        if card.kind == "instance" and card.name and card.name.casefold() == target
    ]


def _set_component_value(
    cards: list[SpiceCard],
    site: _Site,
    value: ScalarValue,
    *,
    file: _ClosureFile,
) -> None:
    matches = _instance_cards(cards, site.name)
    if not matches:
        raise VariationError(
            "ambiguous_target",
            f"Component {site.name!r} disappeared during expansion",
        )
    chosen = _card_at_site(
        cards,
        matches,
        site,
        file=file,
        what=f"component {site.name!r}",
    )
    try:
        component_value.apply_value_to_instance(cards[chosen], _render_scalar(value))
    except NetlistError as exc:
        raise VariationError("invalid_assignment_value", str(exc)) from exc


def _set_instance_model(
    cards: list[SpiceCard],
    ref: str,
    value: str,
) -> None:
    """Rewrite the model token on every instance carrying ``ref``.

    A model swap arrives from a glob, and a glob means every match — including
    the copies of one reference that a file holding several ``.subckt``
    definitions declares.
    """
    matches = _instance_cards(cards, ref)
    if not matches:
        raise VariationError("ambiguous_target", f"Instance {ref!r} disappeared during expansion")
    for index in matches:
        view = _instance_view(cards[index], ref, "Instance")
        if view.model is None:
            raise VariationError(
                "ambiguous_target",
                f"Instance {ref!r} has no model token to rewrite",
            )
        view.set_model(value)


def _apply_random_rules(
    closure: _DeckClosure,
    texts: dict[int, str],
    rules: Sequence[RandomRule],
    sampler: MCSampler,
) -> dict[str, float]:
    draws: dict[str, float] = {}
    head = _mismatch_head(rules)
    for rule in rules:
        if isinstance(rule, MismatchRule):
            # The whole mismatch set is applied where the first of them sits,
            # so the set keeps its place in declaration order. They share one
            # plan: each plan clones the device subcircuit it patches, and two
            # built one after the other would clone one device twice.
            if rule is not head:
                continue
            # One memo for the set, not one per file: each lookup costs a walk
            # of the whole closure, a mismatch rule asks for one per device,
            # and the closure's .model cards do not move while the rules run —
            # a mismatch edit only adds per-instance variants, under names of
            # their own.
            draws.update(
                _apply_mismatch_rules(
                    closure, texts, rules, sampler, _model_card_lookup(closure, texts)
                )
            )
            continue
        for target in _resolve_random_rule_targets(closure, rule):
            index = target.file.index
            text = texts[index]
            site = target.site
            if isinstance(rule, ComponentRule):
                text, sampled = _apply_component_rule(
                    text, rule, sampler, target.refs, file=target.file
                )
            elif isinstance(rule, ParamRule):
                assert site is not None
                text, sampled = _apply_param_rule(text, rule, sampler, site=site, file=target.file)
            else:
                assert site is not None
                text, sampled = _apply_model_rule(text, rule, sampler, site=site, file=target.file)
            texts[index] = text
            # Draws are keyed by the name of what they perturbed, never by a
            # position in the match list, so merging one file's results into
            # the next one's is order-independent. Two files declaring one
            # reference would collide here, which is why resolution refuses
            # that deck rather than letting the last write win.
            draws.update(sampled)
    return draws


def _model_card_lookup(
    closure: _DeckClosure,
    texts: dict[int, str],
) -> Callable[[str], str | None]:
    """Memoize ``_closure_model_card`` for the span of one mismatch rule.

    The lookup walks every file to see whether a second declaration exists, so
    it costs a full closure parse; a mismatch rule asks it once per device and
    a deck's devices share a handful of models. Caching by name over one rule
    is exact: the rule reads its instances once, before it edits anything, so
    every name it asks for is one that was declared before it started — and the
    variant cards it injects along the way are named for the instance, so they
    can never answer a lookup already in the cache.
    """
    cache: dict[str, str | None] = {}

    def lookup(name: str) -> str | None:
        if name not in cache:
            cache[name] = _closure_model_card(closure, texts, name)
        return cache[name]

    return lookup


def _closure_model_card(closure: _DeckClosure, texts: dict[int, str], name: str) -> str | None:
    """Find the one .model card the closure declares under ``name``.

    A mismatch rule perturbs an instance, and the model that instance names is
    very often the thing the include was factored out for. Two declarations of
    that name — one per corner section of a library, one per file — leave no
    way to tell which set of nominals the instance actually simulates with, so
    the closure says so instead of reading the first one it walks past.

    This reads the live texts rather than the target index staging built. It
    has to: a mismatch rule INJECTS a per-instance variant card and repoints
    its instance at it, so a second rule matching the same device asks for a
    name the index never saw, and answering from the index alone reports a card
    that is right there as missing. Sections are derived only once a second
    declaration turns up, since they feed nothing but that error's label.
    """
    target = name.casefold()
    found: list[tuple[_ClosureFile, list[SpiceCard], int]] = []
    for file in closure.files:
        cards = file.lexed(texts[file.index]).read
        found.extend(
            (file, cards, index)
            for index, card in enumerate(cards)
            if card.kind == "model" and card.name and card.name.casefold() == target
        )
    if not found:
        return None
    if len(found) > 1:
        labels: set[str] = set()
        for file, cards, index in found:
            card = cards[index]
            sections = card_sections(cards, file.path, file.depth)
            labels.add(
                f"{file.path.name} "
                f"{_site_label(_Site(card.name or name, card.scope, sections[index]))}"
            )
        raise VariationError(
            "ambiguous_target",
            f"Circuit {closure.circuit_id!r}: mismatch model {name!r} has "
            f"{len(found)} declarations ({', '.join(sorted(labels))}); the "
            "nominals a mismatch draw perturbs have to come from one card",
        )
    file, cards, index = found[0]
    # Read where it is written, so a card that cannot be read is refused by
    # its own file and line rather than as a copy's first line.
    with reading(file.path.name):
        ModelCard.from_card(cards[index])
    return "".join(cards[index].raw_lines)


def _include_referrers(closure: _DeckClosure) -> dict[int, set[int]]:
    """Map each closure file to the files whose references point at it."""
    by_path = {file.path.resolve(): file.index for file in closure.files}
    referrers: dict[int, set[int]] = {file.index: set() for file in closure.files}
    for file in closure.files:
        for target in staged_reference_targets(
            file.text, file.path, depth=file.depth, family=closure.family
        ):
            index = by_path.get(target)
            if index is not None and index != file.index:
                referrers[index].add(file.index)
    return referrers


def _case_copy_name(case_index: int, name: str) -> str:
    return f"case-{case_index:04d}__{name}"


def _write_case_includes(
    closure: _DeckClosure,
    texts: dict[int, str],
    case_index: int,
) -> tuple[str, dict[Path, tuple[Path, str]]]:
    """Write this case's private copies of the includes it edited.

    Returns the root deck's text, which the caller writes once the copies it
    names exist, and, for each include copied, its source's resolved path with
    the copy's path and the digest of the bytes written there.

    Isolation is by construction: a case only ever creates new ``case-NNNN__``
    files beside the shared staged originals and never writes to a path any
    other case reads, so the staged closure a sibling case consumes cannot move
    under it. Every file on the include chain above an edited one is copied too
    — otherwise the copy would be written and nothing would point at it.

    Every copy is written in its staged file's codec and spells a micro-sign
    suffix ``u``: staging did so for the files it wrote, but an assigned value
    can bring the sign back.
    """
    edited = {index for index, text in texts.items() if text != closure.files[index].text}
    referrers: dict[int, set[int]] = {}
    if edited - {0}:
        # Root-only assignments keep every include in place. Reverse edges
        # are needed only to route callers to a changed dependency's copy.
        current = _case_closure(closure, _closure_files(closure, texts))
        referrers = _include_referrers(current)
    copies = {0}
    pending = list(edited)
    while pending:
        index = pending.pop()
        if index in copies:
            continue
        copies.add(index)
        pending.extend(referrers.get(index, ()))
    renames = {
        closure.files[index].path.resolve(): _case_copy_name(
            case_index, closure.files[index].path.name
        )
        for index in copies
        if index != 0
    }
    written: dict[Path, tuple[Path, str]] = {}
    for index in sorted(copies):
        file = closure.files[index]
        lexed = file.lexed(texts[index])
        # A card the simulator never reads is neither repointed nor folded, as
        # staging left it.
        rewritten = rewrite_staged_reference_cards(
            lexed.read, file.path, renames, depth=file.depth, family=closure.family
        )
        if fold_micro_suffix_cards(lexed.read, closure.family) or rewritten:
            texts[index] = emit(lexed.cards)
        if index == 0:
            continue
        source = file.path.resolve()
        destination = source.with_name(renames[source])
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = encode_spice_text(texts[index], file.codec)
        atomic_write_bytes(destination, data, durable=True)
        written[source] = (destination, hashlib.sha256(data).hexdigest())
    return texts[0], written


def _spec(rule: RandomRuleBase) -> ToleranceSpec:
    return ToleranceSpec(
        tolerance=rule.tolerance,
        distribution=rule.distribution,
        kind=rule.scale,
    )


def _sample_nominal(
    sampler: MCSampler,
    nominal: float,
    spec: ToleranceSpec,
    *,
    stream: str,
) -> float:
    if spec.kind == "relative":
        return sampler.sample(nominal, spec, stream=stream)
    return nominal + sampler.sample_offset(nominal, spec, stream=stream)


def _apply_component_rule(
    text: str,
    rule: ComponentRule,
    sampler: MCSampler,
    refs: frozenset[str],
    *,
    file: _ClosureFile,
) -> tuple[str, dict[str, float]]:
    """Perturb the references resolution matched in this file, one draw each.

    ``refs`` rather than the pattern: resolution already evaluated the glob,
    and evaluating it a second time here is what would let the set that gets
    perturbed differ from the set that gets reported. They are looked up
    among the cards resolution read (``_lexed_file``), so a part of the same
    name the simulator never reads is neither drawn for nor reported.
    """
    lexed = file.lexed(text)
    matched: list[tuple[str, float]] = []
    for card in lexed.read:
        if card.kind != "instance" or not card.name or card.name.casefold() not in refs:
            continue
        view = _instance_view(card, card.name, "Random component target", file.path.name)
        if view.ref[:1].upper() == "K":
            # A coupling value is not a component tolerance: a draw around a
            # value near 1 can leave the range a K card accepts, and a
            # structured edit refuses K for the same reason
            # (component_value.apply_value_to_instance).
            raise VariationError(
                "random_nominal_unavailable",
                f"Random component target {view.ref!r} is a mutual-inductance coupling, "
                "which has no plain numeric nominal to draw around; vary a .param the "
                "coupling reads instead",
            )
        nominal = parse_value(view.value or "")
        if nominal is None:
            raise VariationError(
                "random_nominal_unavailable",
                f"Random component target {view.ref!r} has no plain numeric nominal value "
                f"(its value is {view.value!r}); vary a .param the value reads instead",
            )
        sampled = _sample_nominal(
            sampler,
            nominal,
            _spec(rule),
            stream=f"component:{view.ref}",
        )
        view.set_value(sampled)
        matched.append((view.ref, sampled))
    if not matched:
        raise VariationError(
            "ambiguous_target",
            f"Random component target {rule.target!r} matches no component",
        )
    return emit(lexed.cards), {f"random:component:{ref}": value for ref, value in matched}


def _apply_param_rule(
    text: str,
    rule: ParamRule,
    sampler: MCSampler,
    *,
    site: _Site,
    file: _ClosureFile,
) -> tuple[str, dict[str, float]]:
    lexed = file.lexed(text)
    cards = lexed.read
    chosen = _chosen_param_token(cards, site, file=file)
    nominal = None if chosen is None else parse_value(chosen[1].value or "")
    if nominal is None:
        raise VariationError(
            "random_nominal_unavailable",
            f"Random .param target {rule.target!r} has no plain numeric nominal value",
        )
    sampled = _sample_nominal(
        sampler,
        nominal,
        _spec(rule),
        stream=f"param:{rule.target}",
    )
    _set_param_value_on_cards(cards, site, sampled, file=file)
    return emit(lexed.cards), {f"random:param:{rule.target}": sampled}


def _render_scalar(value: ScalarValue) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _apply_model_rule(
    text: str,
    rule: ModelRule,
    sampler: MCSampler,
    *,
    site: _Site,
    file: _ClosureFile,
) -> tuple[str, dict[str, float]]:
    lexed = file.lexed(text)
    cards = lexed.read
    matches = [
        index
        for index, card in enumerate(cards)
        if card.kind == "model" and card.name and card.name.casefold() == rule.target.casefold()
    ]
    if not matches:
        raise VariationError(
            "ambiguous_target",
            f"Random model target {rule.target!r} has no local .model card",
        )
    chosen = _card_at_site(
        cards,
        matches,
        site,
        file=file,
        what=f"random model target {rule.target!r}",
    )
    with reading(file.path.name):
        view = ModelCard.from_card(cards[chosen])
    perturbations = sample_model_perturbation(
        sampler,
        rule.target,
        view.numeric_params(),
        {rule.param: _spec(rule)},
    )
    if rule.param not in perturbations:
        raise VariationError(
            "random_nominal_unavailable",
            f"Model {rule.target!r} parameter {rule.param!r} has no plain numeric nominal",
        )
    sampled = perturbations[rule.param]
    for param, new_value in perturbations.items():
        view.set_param(param, new_value)
    return emit(lexed.cards), {f"random:model:{rule.target}.{rule.param}": sampled}


def _engine_rule(rule: MismatchRule) -> EngineMismatchRule:
    return EngineMismatchRule(
        prefix=rule.prefix,
        avt=rule.AVT,
        ak=rule.AK,
        distribution=rule.distribution,
        vth_param=rule.vth_param,
        k_param=rule.k_param,
        min_wl_um2=rule.min_wl_um2,
    )


def _flat_mismatch_files(
    closure: _DeckClosure,
    texts: dict[int, str],
    rules: list[MismatchRule],
) -> tuple[tuple[int, ...], ...]:
    """Per rule, in the rules' order, the files holding a top-level match.

    One extraction per file for the whole rule set rather than one per rule:
    the parse is what costs, and every rule asks the same question of the same
    text. A file whose reference index holds nothing any prefix could claim is
    not parsed at all — that index covers every scope while the extraction
    reads top level only, so it can over-admit a file but never hide one.
    """
    prefixes = tuple(rule.prefix.casefold() for rule in rules)
    if not prefixes:
        return ()
    hits: list[list[int]] = [[] for _ in rules]
    for file in closure.files:
        if not any(ref.startswith(prefixes) for ref in file.targets.components):
            continue
        with reading(file.path.name):
            devices = _flat_devices(texts[file.index], deck=file.is_deck)
        for position, rule in enumerate(rules):
            # Sized or not: a rule reaches every device its prefix claims, and
            # one it cannot size is refused (``_rule_devices``), never skipped.
            if any(matches_prefix(ref, rule.prefix) for ref in devices.refs):
                _rule_devices(devices, rule)
                hits[position].append(file.index)
    return tuple(tuple(indexes) for indexes in hits)


def _flat_devices(text: str, *, deck: bool) -> TopLevelMosfets:
    """The top-level ``M`` cards of one file of a deck with no semantic
    profile, sized or not: the one reading of them a mismatch draw makes."""
    from ltspice_mcp.lib.montecarlo import (
        extract_mosfet_instances,  # noqa: TID251 - the one reader of a flat deck's devices
    )

    return extract_mosfet_instances(text, deck=deck)


def _rule_devices(devices: TopLevelMosfets, rule: MismatchRule) -> list[InstanceGeometry]:
    """The devices ``rule`` reaches among ``devices``, each sized; refuse the
    rule when it reaches one this path cannot size.

    Drawn for the others alone, the spread reported would be for fewer
    devices than the rule names, with nothing to say so. The hierarchy path
    of a deck with a profile refuses a device whose W or L it cannot resolve
    the same way (``_nested_mismatch_edits``)."""
    unsized = [item for item in devices.unsized if matches_prefix(item.ref, rule.prefix)]
    if unsized:
        named = "; ".join(f"{item.ref}: {item.reason}" for item in unsized)
        raise VariationError(
            "mismatch_geometry_unresolved",
            f"Mismatch prefix {rule.prefix!r} reaches {len(unsized)} top-level "
            f"device{'s' if len(unsized) != 1 else ''} the server cannot size for a draw "
            f"({named}). On this simulator the server evaluates no expression in a "
            "device's card, so a draw for the other devices alone would report a spread "
            "for fewer devices than the rule names. Give those cards a model and W, L and "
            "m as literal numbers, or narrow the prefix to leave them out.",
        )
    return [item for item in devices.sized if matches_prefix(item.ref, rule.prefix)]


def _mismatch_head(rules: Sequence[RandomRule]) -> MismatchRule | None:
    """The mismatch rule that carries the whole set, or None if there is none."""
    return next((rule for rule in rules if isinstance(rule, MismatchRule)), None)


def _refuse_unreached(
    closure: _DeckClosure,
    rules: list[MismatchRule],
    flat: tuple[tuple[int, ...], ...],
) -> None:
    """Refuse a mismatch rule that reaches no top-level device.

    A rule that quietly matches nothing leaves every run identical while the
    job still reports success — zero measured spread, which reads as a design
    that is insensitive to mismatch rather than one that was never perturbed.
    """
    unmatched = [rule for rule, indexes in zip(rules, flat, strict=True) if not indexes]
    if not unmatched:
        return
    prefixes = ", ".join(repr(rule.prefix) for rule in unmatched)
    raise VariationError(
        "ambiguous_target",
        f"Circuit {closure.circuit_id!r}: mismatch prefix {prefixes} matches no "
        f"top-level device with numeric W/L{_closure_scope(closure)}",
    )


#: Why a per-instance target (``X1:delvto``) is refused on a deck with no
#: semantic profile, for ``_refuse_descent_without_profile``.
_ALIAS_NEEDS_BODY = (
    "sets a mismatch parameter on a device inside a subcircuit, which needs a reading "
    "of the subcircuit's body"
)


def _refuse_descent_without_profile(closure: _DeckClosure, what: str) -> NoReturn:
    """Refuse a mismatch draw for a device inside a subcircuit on a deck with no
    semantic profile: the one decision that such a deck has no way into a
    subcircuit body.

    A deck gets a profile only where the hierarchy reader models its simulator
    (``hierarchy.SUPPORTED_FAMILIES``). Without one the server does not know
    how the simulator reads the body: which ``W`` and ``L`` the device takes,
    how its expressions evaluate, how ``m`` passes down. A draw made on a guess
    at those has the wrong area and so the wrong spread, with nothing to say
    so. The reason is the capability table's (``capabilities``), so the table
    and the refusal cannot drift apart.
    """
    reason = capabilities.gap_reason(closure.family, "hierarchy") or (
        "The simulator that reads this deck is not known, so the server cannot tell "
        "how it reads a subcircuit body. Run the deck on LTspice or ngspice."
    )
    raise VariationError(
        "mismatch_inside_subcircuit_unmodelled",
        f"Circuit {closure.circuit_id!r}: {what}. {reason}",
    )


def _validate_mismatch_rules(closure: _DeckClosure, rules: list[MismatchRule]) -> None:
    """Resolve the mismatch rules of a deck with no semantic profile and refuse
    a miss, before any case is written.

    Such a deck draws for top-level ``M`` cards only. A rule whose prefix
    names an ``X`` instance is refused (``_refuse_descent_without_profile``)
    even when it also reaches top-level devices: drawing for those alone would
    report a spread that leaves out the devices the prefix asked for.
    """
    _refuse_rules_reaching_subcircuits(closure, rules)
    texts = closure.texts()
    _refuse_unreached(closure, rules, _flat_mismatch_files(closure, texts, rules))


def _refuse_rules_reaching_subcircuits(closure: _DeckClosure, rules: list[MismatchRule]) -> None:
    """Refuse, on a deck with no semantic profile, a nested ``instance`` rule
    and a rule whose prefix names an ``X`` instance, even one that also
    reaches top-level devices: drawing for those alone would report a spread
    that leaves out the devices the prefix asked for."""
    nested = [rule.instance for rule in rules if rule.instance is not None]
    if nested:
        _refuse_descent_without_profile(
            closure,
            f"mismatch instance {', '.join(repr(i) for i in nested)} names a device "
            "inside a subcircuit, and a mismatch draw for it needs a reading of the "
            "subcircuit's body",
        )
    reaching = [rule.prefix for rule in rules if _names_subckt_instance(closure, rule)]
    if reaching:
        _refuse_descent_without_profile(
            closure,
            f"mismatch prefix {', '.join(repr(p) for p in reaching)} names a subcircuit "
            "instance, and a mismatch draw for a device inside a subcircuit needs a "
            "reading of its body (or narrow the prefix to top-level M devices)",
        )


def _apply_mismatch_rules(
    closure: _DeckClosure,
    texts: dict[int, str],
    rules: Sequence[RandomRule],
    sampler: MCSampler,
    model_card: Callable[[str], str | None],
) -> dict[str, float]:
    """Perturb every top-level device the mismatch rules of a deck with no
    semantic profile reach (``_validate_mismatch_rules`` refused the rest).

    Each rule is applied on its own, in declaration order: each injects its
    own variant model card and the next rule reads what the one before it
    wrote.
    """
    mismatch_rules = [rule for rule in rules if isinstance(rule, MismatchRule)]
    # Refused when the rules were read (``_validate_mismatch_rules``); a case
    # expanded elsewhere is refused here by the same rule.
    _refuse_rules_reaching_subcircuits(closure, mismatch_rules)
    flat = _flat_mismatch_files(closure, texts, mismatch_rules)
    draws: dict[str, float] = {}
    for rule, indexes in zip(mismatch_rules, flat, strict=True):
        for index in indexes:
            with reading(closure.files[index].path.name):
                text, sampled = _apply_mismatch_rule(
                    texts[index],
                    rule,
                    sampler,
                    model_card=model_card,
                    deck=closure.files[index].is_deck,
                )
            texts[index] = text
            draws.update(sampled)
    _refuse_unreached(closure, mismatch_rules, flat)
    return draws


def _names_subckt_instance(closure: _DeckClosure, rule: MismatchRule) -> bool:
    """Does the rule's prefix name an ``X`` instance anywhere in the closure?"""
    return any(
        ref[:1].casefold() == "x" and matches_prefix(ref, rule.prefix)
        for file in closure.files
        for ref in file.targets.components
    )


def _apply_mismatch_rule(
    text: str,
    rule: MismatchRule,
    sampler: MCSampler,
    *,
    model_card: Callable[[str], str | None],
    deck: bool,
) -> tuple[str, dict[str, float]]:
    """Draw for each top-level device the rule's prefix claims in one file.

    ``deck`` says the file is the deck itself, whose title and cards after
    ``.END`` hold no device the simulator reads (``_ClosureFile.is_deck``).
    """
    engine_rule = _engine_rule(rule)
    instances = _rule_devices(_flat_devices(text, deck=deck), rule)
    if not instances:
        raise VariationError(
            "ambiguous_target",
            f"Mismatch prefix {rule.prefix!r} matches no top-level device with numeric W/L",
        )
    draws: dict[str, float] = {}
    for instance in instances:
        base_card = model_card(instance.model_name)
        if base_card is None:
            raise VariationError(
                "model_missing",
                f"Mismatch instance {instance.ref!r} references missing model "
                f"{instance.model_name!r}",
            )
        nominals = parse_model_params(base_card)
        mismatch = sample_instance_mismatch(sampler, instance, engine_rule)
        overrides: dict[str, float] = {}
        vth_nominal = nominals.get(rule.vth_param.upper())
        if vth_nominal is not None:
            overrides[rule.vth_param] = vth_nominal + mismatch["dvth"]
            draws[f"random:mismatch:{instance.ref}.{rule.vth_param}"] = overrides[rule.vth_param]
        k_nominal = nominals.get(rule.k_param.upper())
        if k_nominal is not None:
            overrides[rule.k_param] = k_nominal * (1.0 + mismatch["dk_over_k"])
            draws[f"random:mismatch:{instance.ref}.{rule.k_param}"] = overrides[rule.k_param]
        if not overrides:
            raise VariationError(
                "random_nominal_unavailable",
                f"Mismatch model {instance.model_name!r} declares neither "
                f"{rule.vth_param!r} nor {rule.k_param!r}",
            )
        variant = variant_model_name(instance.model_name, instance.ref)
        text = inject_card_before_end(
            text,
            render_variant_model_card(base_card, variant, overrides),
            deck=deck,
        )
        text = rewrite_instance_model(text, instance.ref, variant, deck=deck)
    return text, draws


def _legacy_instance_edits(
    hierarchy: Hierarchy, edits: Sequence[ResolvedAssignment]
) -> list[InstanceEdit]:
    result = []
    for edit in edits:
        if edit.kind != "instance_param":
            continue
        alias = edit.refs[0].casefold()
        matches = [
            row for row in hierarchy.instances if path_text(row.instance).casefold() == alias
        ]
        if len(matches) != 1:
            raise VariationError(
                "ambiguous_target",
                f"legacy instance alias {edit.refs[0]!r} is ambiguous or absent; use segment-list instances",
            )
        row = matches[0]
        if row.element == "X":
            children = [
                child
                for child in hierarchy.instances
                if child.element == "M" and child.instance[:-1] == row.instance
            ]
            if len(children) != 1:
                raise VariationError(
                    "ambiguous_target",
                    "legacy wrapper alias requires exactly one direct MOS; use segment-list instances",
                )
            row = children[0]
        if row.element != "M":
            raise VariationError("ambiguous_target", "mismatch alias must select a MOS")
        result.append(InstanceEdit(row.instance, "parameter", edit.value, edit.instance_param))
    return result


def _require_instance_parameters(hierarchy: Hierarchy, edits: Sequence[InstanceEdit]) -> None:
    """Refuse every edit of ``edits`` that writes ``delvto`` or ``mulu0`` on a
    device's card where the simulator that reads ``hierarchy`` is known not to
    apply it to the device's model, or is not known to
    (``subckt_mismatch.require_instance_parameter``). Asked of every edit
    before an editor applies it, whichever spelling made it (a structured
    ``instances`` target, the ``X1:delvto`` alias, a mismatch draw), so no
    draw is run that changes nothing and no run is started that the simulator
    stops on."""
    rows = {tuple(s.casefold() for s in row.instance): row for row in hierarchy.instances}
    for edit in edits:
        parameter = (edit.parameter or "").casefold()
        if edit.attribute != "parameter" or parameter not in (VTH_PARAM, MOBILITY_PARAM):
            continue
        row = rows.get(tuple(s.casefold() for s in edit.instance))
        if row is None:
            # The editor refuses an instance its hierarchy does not hold.
            continue
        require_instance_parameter(row, hierarchy.profile.simulator, parameter)


@dataclass(frozen=True)
class _WriteClaim:
    source: tuple[str, int]
    instance: tuple[str, ...] | None
    fields: set[str]
    label: str


def _original_source_key(
    row: ResolvedInstance, origins: dict[tuple[str, int], Source] | None
) -> tuple[str, int]:
    source = (origins or {}).get((row.source.path, row.source.line), row.source)
    return source.path, source.line


def _validate_write_sets(
    closure: _DeckClosure,
    edits: Sequence[ResolvedAssignment],
    structured: Sequence[InstanceEdit],
    hierarchy: Hierarchy | None = None,
    random_rules: Sequence[RandomRule] = (),
    origins: dict[tuple[str, int], Source] | None = None,
) -> None:
    claims: list[_WriteClaim] = []
    cards = {file.index: file.lexed(file.text).read for file in closure.files}
    for edit in edits:
        if edit.kind in {"structured", "instance_param"}:
            continue
        file = closure.files[edit.file_index]
        selected = (
            [
                c
                for c in cards[file.index]
                if c.kind == "instance"
                and c.name
                and c.name.casefold() in {r.casefold() for r in edit.refs}
            ]
            if edit.kind == "model"
            else [_claim_card(cards[file.index], edit.site, file, parameter=edit.kind == "param")]
        )
        for card in selected:
            if edit.kind == "param":
                fields = {"parameter:" + edit.refs[0].casefold()}
            else:
                attribute = "model" if edit.kind == "model" else "value"
                fields = apply_edit(
                    copy.deepcopy(card), InstanceEdit((card.name or "",), attribute, edit.value)
                )
            claims.append(
                _WriteClaim((str(file.path.resolve()), card.line_start), None, fields, edit.target)
            )
    for rule in random_rules:
        if isinstance(rule, MismatchRule):
            continue
        for target in _resolve_random_rule_targets(closure, rule):
            selected = (
                [
                    c
                    for c in cards[target.file.index]
                    if c.kind == "instance" and c.name and c.name.casefold() in target.refs
                ]
                if isinstance(rule, ComponentRule)
                else [
                    _claim_card(
                        cards[target.file.index],
                        target.site,
                        target.file,
                        parameter=isinstance(rule, ParamRule),
                    )
                ]
            )
            for card in selected:
                fields = (
                    {"value"}
                    if isinstance(rule, ComponentRule)
                    else {
                        "parameter:"
                        + (rule.target if isinstance(rule, ParamRule) else rule.param).casefold()
                    }
                )
                claims.append(
                    _WriteClaim(
                        (str(target.file.path.resolve()), card.line_start),
                        None,
                        fields,
                        f"random:{rule.target}",
                    )
                )
    if hierarchy is not None:
        for edit in structured:
            row = select(hierarchy, edit.instance)
            card = lex(row.raw + "\n").cards[0]
            fields = apply_edit(card, edit)
            claims.append(
                _WriteClaim(
                    _original_source_key(row, origins),
                    tuple(p.casefold() for p in row.instance),
                    fields,
                    edit.target,
                )
            )
    for index, claim in enumerate(claims):
        for other in claims[:index]:
            same = claim.source == other.source and (
                claim.instance is None
                or other.instance is None
                or claim.instance == other.instance
            )
            # Ordinary writes were checked before random rules ran. Only
            # structured claims can conflict at this stage.
            if hierarchy is not None and claim.instance is None and other.instance is None:
                continue
            if same and claim.fields & other.fields:
                raise VariationError(
                    "overlapping_assignment",
                    f"overlapping writes {claim.label!r} and {other.label!r}: {sorted(claim.fields & other.fields)}",
                )
    if hierarchy is not None:
        runtime_claims = [claim for claim in claims if claim.instance is not None]
        for claim in claims:
            ancestors = (
                [select(hierarchy, claim.instance)]
                if claim.instance is not None
                else [
                    row
                    for row in hierarchy.instances
                    if _original_source_key(row, origins) == claim.source
                ]
            )
            for ancestor in ancestors:
                if ancestor.element != "X":
                    continue
                path = tuple(p.casefold() for p in ancestor.instance)
                for child in runtime_claims:
                    assert child.instance is not None
                    if len(child.instance) > len(path) and child.instance[: len(path)] == path:
                        raise VariationError(
                            "hierarchy_write_conflict",
                            f"ancestor write {claim.label!r} conflicts with descendant {child.label!r}",
                        )


def _refuse_a_changed_m_rewrite(
    as_written: Hierarchy, final_files: Sequence[ClosureFile]
) -> Hierarchy | None:
    """Refuse a case whose edits change what ngspice builds where nothing asked.

    ngspice rewrites a subcircuit for ``m`` according to which of its callers
    write ``m`` and where they sit in the deck (``hierarchy_expr.card_copies``).
    An edit that writes ``m`` on one call, or a private subcircuit copy that
    only the X lines on its path call, can move that rewrite, so a card the
    case does not edit builds another number of copies than the deck as
    written, or ngspice stops. Every card whose own ``m`` and whose ancestors'
    ``m`` no edit wrote must build what it did; a card whose count is unknown
    on either side (an element letter not measured) is not compared. Returns
    the edited deck's hierarchy when it resolved one, for the lineage to reuse.
    """
    profile = as_written.profile
    if profile.simulator != "ngspice":
        return None
    from ltspice_mcp.lib.instance_targeting import captured_hierarchy

    try:
        edited = captured_hierarchy(final_files, profile)
    except MultiplierRewriteStop as exc:
        raise VariationError(
            "multiplier_rewrite_changed",
            f"the edits this case needs, private subcircuit copies included, would leave "
            f"a deck ngspice cannot run. {exc}",
        ) from exc
    if not as_written.m_rewritten and not edited.m_rewritten:
        return edited
    rows = {row.instance: row for row in edited.instances}
    written = {row.instance: dict(row.parameters).get("m") for row in as_written.instances}
    now = {path: dict(row.parameters).get("m") for path, row in rows.items()}
    for row in as_written.instances:
        other = rows.get(row.instance)
        if other is None or row.multiplier is None or other.multiplier is None:
            continue
        before, after = row.multiplier.value, other.multiplier.value
        if before is None or after is None or before == after:
            continue
        lineage = [row.instance[:depth] for depth in range(1, len(row.instance) + 1)]
        if any(written.get(path) != now.get(path) for path in lineage):
            continue
        raise VariationError(
            "multiplier_rewrite_changed",
            _rewrite_change_message(row, other, as_written, edited, written),
        )
    return edited


def _rewrite_change_message(
    row: ResolvedInstance,
    other: ResolvedInstance,
    as_written: Hierarchy,
    edited: Hierarchy,
    written: Mapping[tuple[str, ...], NumericFact | None],
) -> str:
    """Why a card no edit writes would build another count, and a fix that keeps it."""
    card = path_text(row.instance)
    body = row.source.definition or "the top level"
    change = (
        f"{card}, which no edit writes, would build {_copies_text(other.multiplier)} "
        f"where the deck as written builds {_copies_text(row.multiplier)}"
    )
    was = (row.source.definition or "").casefold() in as_written.m_rewritten
    now = (other.source.definition or "").casefold() in edited.m_rewritten
    calls = [
        path_text(row.instance[:depth])
        for depth in range(1, len(row.instance))
        if written.get(row.instance[:depth]) is None
    ]
    if was and not now:
        return (
            f"ngspice rewrites {body} for m because one of its callers writes m, but the "
            f"private copy this case gives {path_text(row.instance[:-1])} has no caller "
            f"that does, so {change}. Write m=1 on {', '.join(calls) or 'its X line'}: "
            "each card then builds what it does as written, and the copy is rewritten too"
        )
    hint = (
        "In ngspice's HSPICE modes (ngbehavior hsa) the appended m multiplies a card's own "
        "m instead, so a caller that writes no m keeps its cards' own m; every other count "
        "then follows that mode too"
        if not multiplies_m(as_written.profile.ngbehavior)
        else f"Write on {card} the m it should build"
    )
    return (
        f"the edits this case needs change whether ngspice rewrites {body} for m, which "
        f"replaces the m of every card in it for every caller, so {change}. {hint}"
    )


def _copies_text(fact: NumericFact | None) -> str:
    if fact is None or fact.value is None:
        return "an unknown number of copies"
    return f"{fact.value:g} cop{'y' if fact.value == 1 else 'ies'}"


def _path_multiplier(row: ResolvedInstance) -> float:
    """How many parallel copies of ``row`` the simulator builds from its one card.

    Hierarchy discovery reads it with the simulator's rule
    (``hierarchy_expr.card_copies``): LTspice ignores ``m`` on an X line at any
    depth, and ngspice passes an X line's ``m`` down to the cards of a
    subcircuit that does not declare ``m``, replacing each card's own ``m`` or,
    in its HSPICE modes, multiplying it. A deck with no semantic profile gets
    no draw inside a subcircuit (``_refuse_descent_without_profile``). All the copies
    share one mismatch draw, so the area the draw stands for is this many
    times W·L. An ``m`` written but not resolvable to a positive number
    refuses the rule: drawn as one copy, the sigma would be too large.
    """
    multiplier = row.multiplier
    if multiplier is None or multiplier.value is None:
        why = "is unknown" if multiplier is None else multiplier.reason
        raise VariationError(
            "mismatch_geometry_unresolved",
            f"multiplier {why}, so the mismatch area of {path_text(row.instance)} is unknown",
        )
    return multiplier.value


def _takes_model_copy(row: ResolvedInstance, simulator: str) -> bool:
    """Whether ``row`` takes its draw as its own copy of its model; refuse one it cannot take.

    A top-level device gets its own copy of its model with the draw applied,
    and so does a device inside a subcircuit on LTspice, which takes neither
    ``mulu0`` nor ``delvto`` on BSIM3 (recorded: ``deck/mos_delvto_*``,
    ``deck/mos_mulu0_*``). A copy needs one model definition. Inside a
    subcircuit, ngspice takes the draw as ``delvto`` and ``mulu0`` on the
    device's card, which needs a BSIM3 or BSIM4 model.
    """
    if len(row.instance) > 1 and simulator == "ngspice":
        # Whether ngspice applies them to this model is asked as each is
        # written (``_instance_parameter_edit``).
        return False
    if row.model_source is None or len(row.model_family) != 1:
        raise VariationError(
            "model_missing",
            f"mismatch on {path_text(row.instance)} gives it its own copy of its .model "
            "card, which needs one exact model definition; a binned model has one per "
            "size bin",
        )
    return True


def _nested_mismatch_edits(
    hierarchy: Hierarchy, rules: Sequence[MismatchRule], sampler: MCSampler, editor: TargetEditor
) -> tuple[list[InstanceEdit], dict[str, float]]:
    # Sizes each device by the hierarchy reader, which evaluates its W, L and
    # m as the simulator does; a deck with no profile evaluates none and
    # refuses a device it cannot size (``_rule_devices``). Both refuse, never
    # skip, a device whose size is not read.
    edits: list[InstanceEdit] = []
    draws: dict[str, float] = {}
    claimed: set[tuple[str, ...]] = set()
    simulator = hierarchy.profile.simulator
    nominals_by_model: dict[tuple[str, int], dict[str, float]] = {}
    for rule in rules:
        if rule.instance is not None:
            selected = select(hierarchy, rule.instance)
            rows = [
                row
                for row in hierarchy.instances
                if row.element == "M"
                and (
                    row.instance == selected.instance
                    or row.instance[: len(selected.instance)] == selected.instance
                )
            ]
        else:
            roots = [
                row.instance
                for row in hierarchy.instances
                if matches_prefix(row.reference, rule.prefix)
            ]
            rows = [
                row
                for row in hierarchy.instances
                if row.element == "M" and any(row.instance[: len(root)] == root for root in roots)
            ]
        if not rows:
            raise VariationError(
                "mismatch_target_missing", "mismatch rule reaches no MOS instances"
            )
        for row in rows:
            if row.instance in claimed:
                raise VariationError(
                    "overlapping_mismatch_rules", f"multiple mismatch rules claim {row.instance}"
                )
            claimed.add(row.instance)
            model_copy = _takes_model_copy(row, simulator)
            geometry = dict(row.geometry)
            width, length = geometry["w"].value, geometry["l"].value
            if width is None or length is None:
                raise VariationError(
                    "mismatch_geometry_unresolved", f"final W/L unresolved for {row.instance}"
                )
            parameters = dict(row.parameters)
            if any(name in parameters for name in (VTH_PARAM, MOBILITY_PARAM)):
                raise VariationError(
                    "preexisting_mismatch", f"{row.instance} already has mismatch parameters"
                )
            delta = sample_instance_mismatch(
                sampler,
                InstanceGeometry(
                    canonical_target(row.instance, "mismatch"),
                    row.model_name or "",
                    width,
                    length,
                    _path_multiplier(row),
                ),
                _engine_rule(rule),
            )
            if model_copy:
                assert row.model_source is not None
                source = (row.model_source.path, row.model_source.line)
                if source not in nominals_by_model:
                    nominals_by_model[source] = parse_model_params(row.model_family[0].raw)
                nominals = nominals_by_model[source]
                overrides = {}
                for parameter, enabled, additive in (
                    (rule.vth_param, rule.AVT > 0, True),
                    (rule.k_param, rule.AK > 0, False),
                ):
                    if not enabled:
                        continue
                    nominal = nominals.get(parameter.upper())
                    if nominal is None:
                        raise VariationError(
                            "random_nominal_unavailable",
                            f"Mismatch model lacks numeric {parameter}",
                        )
                    value = (
                        nominal + delta["dvth"] if additive else nominal * (1 + delta["dk_over_k"])
                    )
                    overrides[parameter] = value
                    draws[canonical_target(row.instance, "model_parameter", parameter)] = value
                if overrides:
                    edits.append(editor.clone_model(row, overrides))
            else:
                for parameter, value, enabled in (
                    (VTH_PARAM, delta["dvth"], rule.AVT > 0),
                    (MOBILITY_PARAM, 1 + delta["dk_over_k"], rule.AK > 0),
                ):
                    if enabled:
                        edit = InstanceEdit(row.instance, "parameter", value, parameter)
                        edits.append(edit)
                        draws[edit.target] = value
    return edits, draws


def _case_closure(closure: _DeckClosure, files: Sequence[ClosureFile]) -> _DeckClosure:
    return replace(
        closure,
        files=tuple(
            _ClosureFile(
                file.index,
                file.path,
                file.text,
                _deck_targets(file.text, file.path, file.depth),
                # A file a structured edit cloned is new, and written as UTF-8.
                closure.files[file.index].codec if file.index < len(closure.files) else "utf-8",
            )
            for file in files
        ),
    )


def _claim_card(
    cards: list[SpiceCard], site: _Site | None, file: _ClosureFile, *, parameter: bool = False
) -> SpiceCard:
    assert site is not None
    matches = [
        i
        for i, card in enumerate(cards)
        if (
            (not parameter and card.name and card.name.casefold() == site.name.casefold())
            or (
                parameter
                and card.kind == "param"
                and any(
                    key.casefold() == site.name.casefold()
                    for key, _token in _param_assignments(card)
                )
            )
        )
    ]
    return cards[_card_at_site(cards, matches, site, file=file, what="write claim")]
