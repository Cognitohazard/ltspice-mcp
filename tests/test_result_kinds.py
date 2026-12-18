"""The stepped LTspice kinds against the recordings that establish them.

Each kind names its recordings; each of those decodes as that kind on every
build that recorded it, and every stepped LTspice raw in the recordings is of
some kind, so a stepped result recorded later needs a kind before it passes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.decoded_raw import PlotDescriptor
from ltspice_mcp.lib.raw_header import RawHeaderError
from ltspice_mcp.lib.result_kinds import STEPPED_KINDS, SteppedKind
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._asc_ops import inspect_one
from tests.conftest import SyncApi


def _cases(kind: SteppedKind) -> list[tuple[str, str]]:
    """The (build, raw) pairs a kind names: a case id on every build that has
    its raw, or ``<build>:<case id>`` on that build alone."""
    pairs = []
    for name in kind.recorded:
        build, _, case_id = name.rpartition(":")
        builds = [build] if build else rec.BUILDS
        pairs += [(b, case_id) for b in builds if rec.has(b, f"{case_id}.raw")]
    return pairs


def _stepped_raws() -> list[tuple[str, str]]:
    """Every recorded LTspice raw whose header marks it stepped, less those of
    a grid cell the build refused (``rec.refused_raws``)."""
    found = []
    for build in rec.BUILDS:
        for entry in rec.manifest(build)["cases"].values():
            for output in entry["outputs"]:
                if not output.endswith(".raw"):
                    continue
                stem = output.removesuffix(".raw")
                if stem in rec.refused_raws(build):
                    continue
                flags = rec.header_fields(build, stem).get("Flags", [""])[0].split()
                if "stepped" in flags:
                    found.append((build, stem))
    return sorted(found)


@pytest.mark.parametrize("kind", STEPPED_KINDS, ids=lambda kind: kind.name)
def test_each_kind_names_recordings_that_exist(kind: SteppedKind):
    named = {name.rpartition(":")[2] for name in kind.recorded}
    assert {case_id for _, case_id in _cases(kind)} == named


@pytest.mark.parametrize(
    ("kind", "build", "case_id"),
    [(kind, build, case_id) for kind in STEPPED_KINDS for build, case_id in _cases(kind)],
    ids=lambda value: value.name if isinstance(value, SteppedKind) else str(value),
)
def test_a_recording_decodes_as_the_kind_that_names_it(
    kind: SteppedKind, build: str, case_id: str, tmp_path: Path
):
    descriptor = rec.decode(build, case_id, tmp_path).raw.descriptor
    assert descriptor.stepped_kind == kind.name
    assert descriptor.analysis in kind.analyses
    if kind.step_values == "raw":
        assert descriptor.step_variables
        assert {name for step in descriptor.steps for name, _ in step.parameters} == {
            _step_name(descriptor, variable) for variable in descriptor.step_variables
        }
    else:
        assert descriptor.step_variables == ()
    assert (descriptor.axis is not None) == (kind.axis == "raw")


_STEPPED_OPS = ("op", "text_op", "tf", "text_tf", "ac_one", "noise_one")

#: Stepped raws whose first variable holds a stepped source's value, which
#: LTspice declares with the source's quantity (``voltage``) and
#: ``raw_header.leading_parameters`` does not take for a step variable (it takes
#: one of a type in ``raw_header.STEPPED_VALUE_TYPES``), so they decode with no
#: kind. A fix fails the test until the raw leaves this set.
LEADING_SOURCE_STEP_HAS_NO_KIND = frozenset(
    ("ltspice" + build, f"raw/layout_grid_{analysis}_source")
    for build in ("26", "17")
    for analysis in _STEPPED_OPS
)


#: Stepped raws of a run killed in its second step, whose samples run past
#: the point count its header declares, which the raw header check refuses
#: whole (``test_recorded_run_end_kinds.py`` pins each route that refuses it).
KILLED_STEPPED_RAW_REFUSED = frozenset(
    (build, "raw/tran_step_killed") for build in ("ltspice26", "ltspice17")
)


@pytest.mark.parametrize(("build", "stem"), _stepped_raws())
def test_every_stepped_recording_is_of_a_kind(build: str, stem: str, tmp_path: Path):
    if (build, stem) in rec.HEADER_REFUSED | KILLED_STEPPED_RAW_REFUSED:
        with pytest.raises(RawHeaderError):
            rec.decode(build, stem, tmp_path)
        return
    kind = rec.decode(build, stem, tmp_path).raw.descriptor.stepped_kind
    if (build, stem) in LEADING_SOURCE_STEP_HAS_NO_KIND:
        assert kind is None
    else:
        assert kind is not None


def test_each_raw_pinned_without_a_kind_is_a_stepped_recording():
    """The pins name only raws the test above runs, so they can only shrink."""
    stepped = set(_stepped_raws())
    assert stepped >= LEADING_SOURCE_STEP_HAS_NO_KIND
    assert stepped >= rec.HEADER_REFUSED
    assert stepped >= KILLED_STEPPED_RAW_REFUSED


#: The recordings of the kinds that keep each step's values in the raw.
POINT_A_STEP = [
    pair for kind in STEPPED_KINDS if kind.step_values == "raw" for pair in _cases(kind)
]


def _step_name(descriptor: PlotDescriptor, variable: str) -> str:
    """The name a step variable's values are held under: the deck's ``.step``
    name, ``temp`` for the variable LTspice declares ``temperature``."""
    (declared,) = [trace.declared_type for trace in descriptor.traces if trace.name == variable]
    return "temp" if declared == "temperature" else variable


def _step_variable(build: str, case_id: str, scratch: Path) -> str:
    (variable,) = rec.decode(build, case_id, scratch).raw.descriptor.step_variables
    return variable


@pytest.mark.parametrize(("build", "case_id"), POINT_A_STEP)
def test_the_api_reads_a_step_variable_as_a_step_value(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """Its values are in the steps and it is no signal; asked for as one, it
    says where its values are."""
    descriptor = rec.decode(build, case_id, work_dir / "decoded").raw.descriptor
    (variable,) = descriptor.step_variables
    loaded = SyncApi(state_no_sim).load_raw(rec.stage_run(build, case_id, work_dir / "run"))
    assert variable not in loaded.signals
    assert len(loaded.steps) == rec.declared_points(build, case_id)
    assert all(_step_name(descriptor, variable) in step for step in loaded.steps)
    with pytest.raises(ApiCallError, match="stepped value, not a signal") as refused:
        loaded.trace(variable)
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)


@pytest.mark.parametrize(("build", "case_id"), POINT_A_STEP)
async def test_inspect_lists_no_step_variable_among_the_signals(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    variable = _step_variable(build, case_id, work_dir / "decoded")
    raw = rec.stage_run(build, case_id, work_dir / "run")
    listed = await inspect_one(
        state_no_sim, {"kind": "results", "view": "signals", "path": str(raw)}
    )
    names = [row["name"] for row in listed["signals"]]
    assert names and variable not in names
