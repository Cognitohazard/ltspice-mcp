"""A log's ``.step`` lines are read one way, for the log and for its raw.

``log_parser.read_step_line`` is the one reader: the log's step rows and the
step values the raw decoder binds to each sweep both come from it, so the two
cannot name a step differently.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_parser import StepParameter, parse_step_iterations, read_step_line
from ltspice_mcp.lib.raw_header import RawHeaderError
from tests import _ltspice_recorded as rec
from tests._source_scan import PACKAGE, parsed


@pytest.mark.parametrize(
    ("line", "parameters", "only_parameters"),
    [
        (".step r=1000", [("r", "1000", 1000.0)], True),
        (".step r=1000, c=1e-07", [("r", "1000", 1000.0), ("c", "1e-07", 1e-7)], True),
        # The two builds' stepped temperature, the unit after the number.
        (".step temp=-40°", [("temp", "-40°", -40.0)], True),
        (".step temp=-40°C", [("temp", "-40°C", -40.0)], True),
        ("  .STEP r=5k  ", [("r", "5k", None)], True),
        # A stepped model parameter is named with its model, on both builds.
        (".step dm(is)=1e-14", [("dm(is)", "1e-14", 1e-14)], True),
        (".step dm(is)=1e-014, r=1k", [("dm(is)", "1e-014", 1e-14), ("r", "1k", None)], True),
        (".step x=1 and more", [("x", "1", 1.0)], False),
        ("step r=1", None, None),
        ("Measurement: x", None, None),
    ],
)
def test_a_step_line_reads_as_its_parameters(
    line: str,
    parameters: list[tuple[str, str, float | None]] | None,
    only_parameters: bool | None,
):
    step = read_step_line(line)
    if parameters is None:
        assert step is None
        return
    assert step is not None
    assert step.parameters == tuple(StepParameter(*parameter) for parameter in parameters)
    assert step.only_parameters is only_parameters


def _stepped_sweeps() -> list[tuple[str, str]]:
    """Every recorded run with a raw whose log has a step line, less those of
    a grid cell the build refused (``rec.refused_raws``)."""
    runs = []
    for build in rec.BUILDS:
        for case_id, entry in sorted(rec.manifest(build)["cases"].items()):
            log = rec.recorded(build, f"{case_id}.log")
            if not rec.has(build, f"{case_id}.raw") or entry["stopped"] or not log.is_file():
                continue
            if case_id in rec.refused_raws(build):
                continue
            if any(read_step_line(line) for line in read_spice_text(log).splitlines()):
                runs.append((build, case_id))
    return runs


_MODEL_STEPPED = {
    "ltspice26": ("ac", "dc", "fra", "noise", "text_ac", "text_dc", "text_fra", "text_noise"),
    "ltspice17": ("ac", "dc", "noise", "text_ac", "text_dc"),
}

#: Runs that step a model parameter, whose log prints each step as
#: ``.step dm(is)=1e-14``: ``log_parser.read_step_line`` does not read a name
#: with parentheses, so their steps section is refused as not completely
#: decoded. A fix fails the test until the run leaves this set.
MODEL_STEP_LINE_NOT_READ = frozenset(
    {
        *(
            (build, f"raw/layout_grid_{analysis}_model")
            for build, analyses in _MODEL_STEPPED.items()
            for analysis in (*analyses, "tran", "text_tran")
        ),
        *(
            (build, f"raw/step_grid_{spacing}_model")
            for build in _MODEL_STEPPED
            for spacing in ("decade", "linear", "list", "octave")
        ),
    }
)


@pytest.mark.parametrize(("build", "case_id"), _stepped_sweeps())
def test_the_raws_steps_are_the_logs_step_lines(build: str, case_id: str, tmp_path: Path):
    if (build, case_id) in rec.HEADER_REFUSED:
        with pytest.raises(RawHeaderError):
            rec.decode(build, case_id, tmp_path)
        return
    parsed = rec.decode(build, case_id, tmp_path)
    if (build, case_id) in MODEL_STEP_LINE_NOT_READ:
        with pytest.raises(ResultError, match="not completely decoded"):
            parsed.logs.value("steps")
        return
    rows = parsed.logs.value("steps")
    assert rows == parse_step_iterations(rec.recorded(build, f"{case_id}.log"))
    if parsed.raw.descriptor.step_status == "matched":
        assert [dict(step.parameters) for step in parsed.raw.descriptor.steps] == rows


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_run_stepped_over_a_model_parameter_has_its_steps_by_the_models_name(
    build: str, tmp_path: Path
):
    parsed = rec.decode(build, "raw/step_grid_list_model", tmp_path)
    assert parsed.raw.descriptor.step_status == "matched"
    steps = [dict(step.parameters) for step in parsed.raw.descriptor.steps]
    assert [list(step) for step in steps] == [["dm(is)"], ["dm(is)"]]
    assert [step["dm(is)"] for step in steps] == pytest.approx([1e-14, 1e-13])


def test_the_corpus_has_stepped_sweeps_on_both_builds():
    assert {build for build, _ in _stepped_sweeps()} == set(rec.BUILDS)


def test_each_run_pinned_as_unread_is_a_stepped_sweep():
    """The pins name only runs the test above reads, so they can only shrink."""
    sweeps = set(_stepped_sweeps())
    assert sweeps >= MODEL_STEP_LINE_NOT_READ
    assert sweeps >= rec.HEADER_REFUSES_CODE_PAGE_PLOT_NAME


def _step_patterns() -> dict[str, list[str]]:
    """Every string constant of the package that is a regex reading ``.step``."""
    found: dict[str, list[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(parsed(path)):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.search(r"\\\.step", node.value, re.I)
            ):
                found.setdefault(path.relative_to(PACKAGE).as_posix(), []).append(node.value)
    return found


def test_only_the_log_parser_reads_a_step_line():
    assert list(_step_patterns()) == ["lib/log_parser.py"]
