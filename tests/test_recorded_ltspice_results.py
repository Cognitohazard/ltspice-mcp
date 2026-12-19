"""The server's reading of a run's output, held against what LTspice wrote.

Every expectation here comes from ``tests/fixtures/ltspice_recorded``: the raw
and log files LTspice 26 and LTspice XVII each left for the same decks. They
go through the decoder the server runs on a live result, so a header field, a
flag, a table or a message one build writes and the server cannot read fails
here, on a machine with no LTspice.
"""

from __future__ import annotations

import cmath
import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

from ltspice_mcp.api import ApiCallError, ApiValidationError
from ltspice_mcp.errors import NoAxisError, OtherRawNotWritten, ResultError, recovery_hint
from ltspice_mcp.lib import metrics, services, trace_names
from ltspice_mcp.lib.decoded_raw import DecodedRaw
from ltspice_mcp.lib.device_names import (
    owner_path,
    parse_device_param,
    path_text,
    table_device_path,
)
from ltspice_mcp.lib.encoding import (
    decode_spice_bytes_with_encoding,
    encode_spice_text,
    read_spice_text,
)
from ltspice_mcp.lib.experiment_types import PARTIAL_RAW_KEY
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.log_decode import decode_logs
from ltspice_mcp.lib.log_parser import (
    answered_measurements,
    classify_failure_code,
    count_op_iterations,
    extract_error_context,
    extract_log_diagnostics,
    measurement_cards,
    parse_measurements,
    parse_step_iterations,
    parse_temperatures,
    read_device_op_points,
    read_log_text,
)
from ltspice_mcp.lib.metrics import aggregate_log_measurements
from ltspice_mcp.lib.raw_header import preflight_raw
from ltspice_mcp.lib.raw_parser import (
    build_simulation_summary,
    get_step_count,
    may_hold_compressed_transient,
    raw_writer_command,
    read_partial_raw_progress,
    run_log_path,
)
from ltspice_mcp.lib.recipes import (
    MeasurementsRecipe,
    StabilityRecipe,
    StepSelector,
    ValueRecipe,
)
from ltspice_mcp.lib.result_observations import coarse_compressed_waveform, deck_tran_max_step
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.lib.spice_validator import validate_directive
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analysis, inspect_tools
from ltspice_mcp.tools.analyze import (
    AnalyzeResultsInput,
    AnalyzeSourceInput,
    handle_analyze_results,
    render_attached_analysis,
)
from ltspice_mcp.tools.experiments import AttachedAnalysis, attached_analysis_callback
from tests import _ltspice_recorded as rec
from tests._asc_ops import inspect_one
from tests._ltspice_recorded import declared_points, header_fields
from tests._recorded_grids import grid
from tests.conftest import SyncApi, make_experiment_job
from tests.ltspice_recorder import INPUTS, raw_header_text, split_raw
from tests.test_decoded_raw import assert_every_plot_classified
from tests.test_log_decode import LIMITS as DECODE_LIMITS
from tests.test_log_decode import capture as capture_log


def _header_reader_refuses(build: str, case_id: str) -> bool:
    """Whether the results-layout grid declares the run's own raw unread on
    ``build``: the build refused the cell, or the header reader refuses its
    file. The cell gives the reason, and its test pins each route."""
    for cell in grid("results-layout").cells_of(case_id):
        if cell.item != "raw":
            continue
        if build in cell.refused:
            return True
        if any(
            entry["build"] == build and entry["route"] == "header dialect"
            for entry in cell.extra.get("differs", ())
        ):
            return True
    return False


def complete_raws(build: str) -> list[str]:
    """Every recorded run that ended by itself and left a raw with samples in
    it, less those the results-layout grid declares unread. A raw that declares
    no variable holds no sample (``test_a_result_with_no_signal``)."""
    cases = rec.manifest(build)["cases"]
    return sorted(
        case_id
        for case_id, entry in cases.items()
        if f"{case_id}.raw" in entry["outputs"]
        and entry["outputs"][f"{case_id}.raw"]["bytes"] > 0
        and not entry["stopped"]
        and declared_points(build, case_id) > 0
        and declared_names(build, case_id)
        and not _header_reader_refuses(build, case_id)
    )


def declared_names(build: str, case_id: str) -> list[str]:
    text = raw_header_text(rec.recorded(build, f"{case_id}.raw").read_bytes())
    return re.findall(r"(?m)^\t\d+\t([^\t\r\n]+)\t", text)


ALL_COMPLETE = [(build, case_id) for build in rec.BUILDS for case_id in complete_raws(build)]


# --------------------------------------------------------------------------
# Every raw decodes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("build", "case_id"), ALL_COMPLETE)
def test_every_recorded_raw_decodes_to_the_traces_its_header_declares(
    build: str, case_id: str, tmp_path: Path
):
    """Binary and text, four-byte and eight-byte, real and complex, stepped,
    windowed, uncompressed, converted to Fast Access, with subcircuits; and
    each plot is read as an analysis the readers know."""
    parsed = rec.decode(build, case_id, tmp_path)
    # A stepped plot that opens with its stepped values lists them as step
    # values, not signals.
    signals = parsed.raw.get_trace_names()
    assert [*parsed.raw.descriptor.step_variables, *signals] == declared_names(build, case_id)
    assert parsed.raw.dialect == "ltspice"
    assert_every_plot_classified(parsed.raw)
    if parsed.raw.descriptor.step_status == "unresolved":
        return  # a stepped operating point: see TestSteppedRuns
    points = declared_points(build, case_id)
    for name in declared_names(build, case_id):
        held = sum(len(parsed.raw.get_wave(name, step)) for step in parsed.raw.get_steps())
        assert held == points, name


@pytest.mark.parametrize(("build", "case_id"), ALL_COMPLETE)
def test_every_recorded_raw_is_recognised_as_ltspices(build: str, case_id: str):
    path = rec.recorded(build, f"{case_id}.raw")
    command = raw_writer_command(path)
    assert command is not None
    assert "LTspice" in command


@pytest.mark.parametrize("build", rec.BUILDS)
class TestRawLayouts:
    """What each analysis stores, read back to the circuit's own numbers."""

    def wave(self, parsed, name: str, step: int = 0) -> np.ndarray:
        lowered = {trace.lower(): trace for trace in parsed.raw.get_trace_names()}
        return np.asarray(parsed.raw.get_wave(lowered[name.lower()], step))

    def test_a_transient_axis_is_time_in_seconds_and_never_negative(
        self, build: str, tmp_path: Path
    ):
        """LTspice marks some stored time points by their sign; XVII's raw for
        this deck holds two such. The decoded axis is plain time."""
        parsed = rec.decode(build, "raw/tran", tmp_path)
        time = np.asarray(parsed.raw.get_axis(0))
        assert time[0] == 0.0
        assert time[-1] == pytest.approx(1e-3)
        assert np.all(np.diff(time) > 0)
        out = self.wave(parsed, "V(out)")
        # RC = 100 us: after ten time constants the output is within 5e-5 of 1.
        assert out[-1] == pytest.approx(1.0, abs=1e-4)
        measured = parsed.logs.value("measurements")["measurements"]["vfinal"]["values"][0]
        assert float(np.interp(0.9e-3, time, out)) == pytest.approx(measured, abs=2e-5)

    def test_xvii_stores_some_time_points_negative(self, build: str):
        _, payload = split_raw(rec.recorded(build, "raw/tran.raw").read_bytes())
        record = np.dtype([("t", "<f8"), ("v", "<f4", 5)])
        stored = np.frombuffer(payload, dtype=record)["t"]
        assert bool((stored < 0).any()) == (rec.generation(build) == "xvii")

    def test_a_windowed_transient_is_offset_to_its_real_start(self, build: str, tmp_path: Path):
        """``.tran 0 2m 1m`` stores time from zero and the start in ``Offset``."""
        assert float(header_fields(build, "raw/tran_window")["Offset"][0]) == pytest.approx(1e-3)
        parsed = rec.decode(build, "raw/tran_window", tmp_path)
        time = np.asarray(parsed.raw.get_axis(0))
        assert (time[0], time[-1]) == pytest.approx((1e-3, 2e-3))
        # The source steps at 1.2 ms, so the output is still zero at the start.
        assert self.wave(parsed, "V(out)")[0] == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("case_id", ["raw/tran_double", "raw/tran_uncompressed"])
    def test_double_precision_and_uncompressed_runs_read_like_any_other(
        self, build: str, case_id: str, tmp_path: Path
    ):
        flags = header_fields(build, case_id)["Flags"][0].split()
        assert ("double" in flags) == (case_id == "raw/tran_double")
        assert ("nocompression" in flags) == (case_id == "raw/tran_uncompressed")
        parsed = rec.decode(build, case_id, tmp_path)
        assert self.wave(parsed, "V(out)")[-1] == pytest.approx(1.0, abs=1e-4)

    def test_an_ac_raw_is_complex_with_a_real_frequency_axis(self, build: str, tmp_path: Path):
        parsed = rec.decode(build, "raw/ac", tmp_path)
        frequency = np.real(np.asarray(parsed.raw.get_axis(0)))
        assert (frequency[0], frequency[-1]) == pytest.approx((10.0, 1e5))
        out = self.wave(parsed, "V(out)")
        at_corner = out[int(np.argmin(np.abs(frequency - 1e3)))]
        # R = 1k, C = 159.15 nF: the corner is 1 kHz, where the gain is 1/sqrt(2) at -45 degrees.
        assert abs(at_corner) == pytest.approx(1 / math.sqrt(2), rel=1e-5)
        assert math.degrees(math.atan2(at_corner.imag, at_corner.real)) == pytest.approx(
            -45, abs=1e-3
        )

    @pytest.mark.parametrize(
        ("case_id", "plain", "steps"),
        [
            ("raw/ac_numdgt7", "raw/ac", 1),
            ("raw/ac_numdgt15", "raw/ac", 1),
            ("raw/step_ac_one_freq_numdgt7", "raw/step_ac_one_freq", 3),
        ],
    )
    def test_an_ac_raw_marked_double_reads_as_the_same_run_without_it(
        self, build: str, case_id: str, plain: str, steps: int, tmp_path: Path
    ):
        """Under ``.options numdgt`` above 6 both builds mark an AC plot
        ``double``, and store it as they store any complex plot, 16 bytes a
        value: the samples are those of the run without the option."""
        assert "double" in header_fields(build, case_id)["Flags"][0].split()
        assert "double" not in header_fields(build, plain)["Flags"][0].split()
        marked = rec.decode(build, case_id, tmp_path)
        unmarked = rec.decode(build, plain, tmp_path)
        assert marked.raw.get_trace_names() == unmarked.raw.get_trace_names()
        for step in range(steps):
            for name in ("V(in)", "V(out)"):
                assert self.wave(marked, name, step) == pytest.approx(
                    self.wave(unmarked, name, step), rel=1e-12
                )

    def test_a_dc_sweep_has_the_swept_source_for_its_axis(self, build: str, tmp_path: Path):
        parsed = rec.decode(build, "raw/dc", tmp_path)
        sweep = np.asarray(parsed.raw.get_axis(0))
        assert list(sweep) == pytest.approx([0, 1, 2, 3, 4, 5])
        assert list(self.wave(parsed, "V(out)")) == pytest.approx(list(sweep / 2))

    def test_a_noise_raw_holds_the_resistors_thermal_noise(self, build: str, tmp_path: Path):
        fields = header_fields(build, "raw/noise")
        assert fields["Plotname"] == ["Noise Spectral Density - (V/Hz½ or A/Hz½)"]
        parsed = rec.decode(build, "raw/noise", tmp_path)
        assert parsed.raw.descriptor.analysis == "noise"
        # 4kTR for 1k at 27 degrees is (4.07 nV)^2 per hertz, well below the corner.
        assert self.wave(parsed, "V(onoise)")[0] == pytest.approx(4.071e-9, rel=2e-3)
        assert {name.lower() for name in parsed.raw.get_trace_names()} == {
            "frequency",
            "gain",
            "v(r1)",
            "v(onoise)",
            "v(inoise)",
        }

    def test_an_operating_point_is_one_point_with_no_axis(self, build: str, tmp_path: Path):
        values = rec.operating_point(build, "raw/op", tmp_path)
        assert values["v(in)"] == pytest.approx(5.0)
        assert values["v(out)"] == pytest.approx(4.0)
        assert values["i(r1)"] == pytest.approx(1e-3)

    def test_a_card_with_m_is_that_many_copies_of_one_device(self, build: str, tmp_path: Path):
        """``m=4`` on a MOSFET card draws four times one copy's current: the
        parallel copies of one card that a mismatch draw's area of m·W·L
        stands for."""
        values = rec.operating_point(build, "raw/mos_multiplier", tmp_path)
        assert values["i(v1)"] != 0.0
        assert values["i(v4)"] == pytest.approx(4 * values["i(v1)"], rel=1e-6)

    def test_m_on_an_x_line_is_ignored_at_any_depth_and_m_mult_passes_down(
        self, build: str, tmp_path: Path
    ):
        """Both builds build one copy for ``m=4`` on an X line one or two
        levels above the device, where ngspice builds four, and four for an
        inner ``m={mult}`` set from one or two levels up."""
        one = rec.operating_point(build, "raw/subckt_multiplier", tmp_path / "one")
        assert one["i(vx)"] == one["i(v1)"]
        assert one["i(vp)"] == pytest.approx(4 * one["i(v1)"], rel=1e-6)
        two = rec.operating_point(build, "deck/subckt_multiplier_nested", tmp_path / "two")
        assert two["i(vo)"] == two["i(vi)"] == two["i(v1)"]
        assert two["i(vp)"] == pytest.approx(4 * two["i(v1)"], rel=1e-6)

    def test_a_transfer_function_is_one_point_of_gain_and_two_impedances(
        self, build: str, tmp_path: Path
    ):
        """1k over 4k: gain 0.8, 5k seen by the source, 800 ohms at the output."""
        assert header_fields(build, "raw/tf")["Plotname"] == ["Transfer Function"]
        values = sorted(rec.operating_point(build, "raw/tf", tmp_path).values())
        assert values == pytest.approx([0.8, 800.0, 5000.0])

    @pytest.mark.parametrize("case_id", ["raw/op_one_subckt", "raw/op_subckt"])
    def test_a_deck_with_subcircuits_reads_like_any_other(
        self, build: str, case_id: str, tmp_path: Path
    ):
        """LTspice 26 adds a ``Backannotation`` header line for each
        subcircuit instance, so a deck with two has the field twice."""
        instances = 1 if case_id == "raw/op_one_subckt" else 2
        written = header_fields(build, case_id).get("Backannotation", [])
        assert len(written) == (0 if rec.generation(build) == "xvii" else instances)
        values = rec.operating_point(build, case_id, tmp_path)
        assert values["v(in)"] == pytest.approx(4.0)
        assert values["v(a)"] == pytest.approx(2.0 if instances == 1 else 1.6)

    def test_a_fast_access_raw_holds_the_same_samples_trace_by_trace(
        self, build: str, tmp_path: Path
    ):
        assert "fastaccess" in header_fields(build, "raw/tran_fastaccess")["Flags"][0].split()
        converted = rec.decode(build, "raw/tran_fastaccess", tmp_path / "converted")
        original = rec.decode(build, "raw/tran", tmp_path / "original")
        for name in original.raw.get_trace_names():
            assert np.array_equal(self.wave(converted, name), self.wave(original, name)), name

    def test_the_text_raw_of_the_setting_holds_the_samples_of_the_binary_one(
        self, build: str, tmp_path: Path
    ):
        """LTspice 26 has a setting that asks for a text raw; XVII has only the
        switch. Run on the same settings, the text holds the binary's samples."""
        if rec.generation(build) == "xvii":
            pytest.skip("LTspice XVII writes a text raw only for the -ascii switch")
        text = rec.decode(build, "raw/tran_as_text_setting", tmp_path / "text")
        binary = rec.decode(build, "raw/tran", tmp_path / "binary")
        for name in binary.raw.get_trace_names():
            assert self.wave(text, name) == pytest.approx(
                self.wave(binary, name), rel=1e-6, abs=1e-12
            )

    @pytest.mark.parametrize("case_id", ["raw/tran_as_text", "raw/ac_as_text"])
    def test_a_text_raw_is_eight_bit_with_crlf_line_ends(self, build: str, case_id: str):
        """Every other raw has a UTF-16 header. A text raw, from either build,
        is 8-bit text throughout, header included."""
        path = rec.recorded(build, f"{case_id}.raw")
        data = path.read_bytes()
        assert b"\x00" not in data
        assert b"\r\nValues:\r\n" in data
        assert b"\n" not in data.replace(b"\r\n", b"")
        (plot,) = preflight_raw(path, limits=rec.RAW_LIMITS).plots
        assert (plot.storage, plot.encoding, plot.dialect) == ("values", "utf-8", "ltspice")


#: ``raw/step_ac_one_freq``'s steps, and the gain of its first-order low-pass
#: (1 nF) at 100 kHz in each.
ONE_FREQUENCY_STEPS = [{"r": 1000.0}, {"r": 2000.0}, {"r": 4000.0}]
ONE_FREQUENCY_GAINS = [
    1 / (1 + 2j * math.pi * 100e3 * step["r"] * 1e-9) for step in ONE_FREQUENCY_STEPS
]


@pytest.mark.parametrize("build", rec.BUILDS)
class TestSteppedRuns:
    def test_each_step_is_found_and_matched_to_its_log_line(self, build: str, tmp_path: Path):
        for case_id, name, values in (
            ("raw/step_tran", "r", [1000.0, 2000.0, 4000.0]),
            ("raw/step_ac", "r", [1000.0, 2000.0, 4000.0]),
            ("raw/step_dc", "r", [1000.0, 3000.0]),
        ):
            parsed = rec.decode(build, case_id, tmp_path / case_id.replace("/", "-"))
            assert parsed.raw.descriptor.step_status == "matched", case_id
            assert parsed.raw.get_steps() == list(range(len(values))), case_id
            assert parsed.logs.value("steps") == [{name: value} for value in values], case_id
            assert "stepped" in header_fields(build, case_id)["Flags"][0].split()

    def test_a_stepped_temperature_is_read_with_or_without_its_unit(
        self, build: str, tmp_path: Path
    ):
        """LTspice 26 logs ``.step temp=-40°``; XVII logs ``.step temp=-40°C``."""
        text = read_spice_text(rec.recorded(build, "raw/step_temp.log"))
        suffix = "°C" if rec.generation(build) == "xvii" else "°"
        assert f".step temp=-40{suffix}" in text.replace("\r", "").split("\n")
        expected = [{"temp": -40.0}, {"temp": 27.0}, {"temp": 125.0}]
        assert parse_step_iterations(text=text) == expected
        parsed = rec.decode(build, "raw/step_temp", tmp_path)
        assert parsed.raw.descriptor.step_status == "matched"
        assert parsed.logs.value("steps") == expected
        # 1 V across 1k with tc1 = 0.01 per degree from 27.
        for step, temperature in enumerate((-40, 27, 125)):
            current = np.asarray(parsed.raw.get_wave("I(R1)", step))[-1]
            assert current == pytest.approx(1 / (1000 * (1 + 0.01 * (temperature - 27))), rel=1e-5)

    def test_two_stepped_parameters_share_a_line(self, build: str):
        text = read_spice_text(rec.recorded(build, "log/step_two_params.log"))
        assert parse_step_iterations(text=text) == [
            {"r": 1000.0, "c": 1e-7},
            {"r": 2000.0, "c": 1e-7},
            {"r": 1000.0, "c": 2e-7},
            {"r": 2000.0, "c": 2e-7},
        ]

    def test_a_stepped_operating_point_stores_every_step(self, build: str, tmp_path: Path):
        """One point a step, with the stepped parameter as the first variable.

        The log names no step values for it, so the raw's own parameter column
        is the record: every step is read, with its value.
        """
        assert declared_points(build, "raw/step_op") == 3
        assert declared_names(build, "raw/step_op")[0] == "v"
        _, payload = split_raw(rec.recorded(build, "raw/step_op.raw").read_bytes())
        record = np.dtype([("v", "<f8"), ("rest", "<f4", 5)])
        stored = np.frombuffer(payload, dtype=record)
        assert list(stored["v"]) == [1.0, 2.0, 3.0]
        # V(out) is four fifths of the source, the second variable after the parameter.
        assert list(stored["rest"][:, 1]) == pytest.approx([0.8, 1.6, 2.4])
        parsed = rec.decode(build, "raw/step_op", tmp_path)
        assert parsed.raw.descriptor.step_status == "matched"
        assert parsed.raw.steps == [{"v": 1.0}, {"v": 2.0}, {"v": 3.0}]
        assert parsed.raw.get_steps(v=2.0) == [1]
        for step, level in enumerate((0.8, 1.6, 2.4)):
            assert list(parsed.raw.get_wave("V(out)", step)) == pytest.approx([level])
        log = read_spice_text(rec.recorded(build, "raw/step_op.log"))
        assert not [line for line in log.splitlines() if line.startswith(".step")]

    def test_the_api_reads_an_operating_point_as_one_number_a_step(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """``value`` is a one-point trace's number, per step; a trace of more
        points is refused rather than cut to its first."""
        api = SyncApi(state_no_sim)

        def load(case_id: str):
            staged = work_dir / build / f"{Path(case_id).name}.raw"
            staged.parent.mkdir(exist_ok=True)
            staged.write_bytes(rec.recorded(build, f"{case_id}.raw").read_bytes())
            return api.load_raw(staged)

        alone = load("raw/op")
        assert alone.value("V(out)") == pytest.approx(4.0)
        assert isinstance(alone.value("V(out)"), float)
        assert alone.value("V(in,out)") == pytest.approx(1.0)
        stepped = load("raw/step_op")
        assert [stepped.value("V(out)", step=step) for step in range(3)] == pytest.approx(
            [0.8, 1.6, 2.4]
        )
        # A stepped .ac at one frequency holds a complex point a step.
        one_frequency = load("raw/step_ac_one_freq")
        assert one_frequency.steps == ONE_FREQUENCY_STEPS
        values = [one_frequency.value("V(out)", step=step) for step in range(3)]
        assert all(isinstance(value, complex) for value in values)
        assert values == pytest.approx(ONE_FREQUENCY_GAINS, rel=1e-5)
        with pytest.raises(ApiCallError, match="points") as refused:
            load("raw/tran").value("V(out)")
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)

    def test_a_stepped_ac_at_one_frequency_stores_a_point_a_step_as_an_operating_point_does(
        self, build: str, tmp_path: Path
    ):
        """At one frequency the plot has no frequency at all: it opens with the
        stepped parameter and holds one point a step, and the log names no
        steps. So the steps are the raw's own, as a stepped .op's are, and
        never found by the axis starting over."""
        header = header_fields(build, "raw/step_ac_one_freq")
        assert header["Plotname"] == ["AC Analysis"]
        assert "stepped" in header["Flags"][0].split()
        assert header["No. Points"] == ["3"]
        assert declared_names(build, "raw/step_ac_one_freq")[:2] == ["r", "V(in)"]
        log = read_spice_text(rec.recorded(build, "raw/step_ac_one_freq.log"))
        assert not [line for line in log.splitlines() if line.startswith(".step")]

        parsed = rec.decode(build, "raw/step_ac_one_freq", tmp_path)
        assert parsed.raw.descriptor.step_status == "matched"
        assert parsed.raw.steps == ONE_FREQUENCY_STEPS
        for step, expected in enumerate(ONE_FREQUENCY_GAINS):
            (gain,) = parsed.raw.get_wave("V(out)", step)
            assert gain == pytest.approx(expected, rel=1e-5)

    def test_a_stepped_ac_at_one_frequency_cut_part_way_reads_with_no_axis(
        self, build: str, tmp_path: Path
    ):
        """A run stopped part way is read as a full read reads its plot: the
        stepped parameter the plot opens with is not an axis to report."""
        whole = rec.recorded(build, "raw/step_ac_one_freq.raw").read_bytes()
        cut = tmp_path / "step_ac_one_freq.raw"
        cut.write_bytes(whole[:-1])

        progress = read_partial_raw_progress(cut, "ltspice")

        assert progress is not None
        assert (progress.points, progress.axis, progress.last_axis_value) == (2, None, None)

    async def test_signal_stats_on_a_point_a_step_points_at_the_value_recipe(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """A stepped .ac at one frequency has one point a step, which has no
        statistics to take; the refusal names the recipe that reads it."""
        raw = rec.stage_run(build, "raw/step_ac_one_freq", work_dir)
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [{"key": "s", "metric": "signal_stats", "signal": "V(out)"}],
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None
        [failure] = data["failures"]
        assert "value recipe" in failure["message"]

    async def test_the_value_recipe_reads_a_step_at_one_frequency_without_at(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """No frequency is stored, so ``value`` reads a step's one point as it
        reads an operating point's, and a read at a frequency says to leave
        ``at`` out rather than calling the run an operating point."""
        raw = rec.stage_run(build, "raw/step_ac_one_freq", work_dir)
        source = services.source_for_raw_path(raw, state_no_sim)
        for step, gain in enumerate(ONE_FREQUENCY_GAINS):
            result = await metrics.value(
                source, ValueRecipe(key="g", metric="value", expr="V(out)"), step, state_no_sim
            )
            assert result["magnitude_linear"] == pytest.approx(abs(gain), rel=1e-5)
            assert result["phase_deg"] == pytest.approx(math.degrees(cmath.phase(gain)), abs=1e-3)
        at_a_frequency = ValueRecipe(key="g", metric="value", expr="V(out)", at="100k")
        with pytest.raises(NoAxisError, match="value recipe and no 'at'"):
            await metrics.value(source, at_a_frequency, 0, state_no_sim)

    def test_a_stepped_operating_points_summary_counts_its_steps(self, build: str, tmp_path: Path):
        """The run's summary no longer says only the first step is read."""
        parsed = rec.decode(build, "raw/step_op", tmp_path)
        summary = build_simulation_summary(parsed.raw, parsed.logs, step=2)
        assert summary["step_count"] == 3
        assert not any("Stepped .op" in warning for warning in summary.get("warnings", []))

    @pytest.mark.parametrize("case_id", ["raw/step_temp", "raw/step_temp_op"])
    def test_each_steps_summary_reports_that_steps_temperature(
        self, build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The log's header names one step's temperature: LTspice 26 prints
        the first step's before the run, XVII the last step's after it. Each
        step's summary reports its own."""
        header = parse_temperatures(rec.recorded(build, f"{case_id}.log"))[0]
        assert header == (-40.0 if rec.generation(build) == "current" else 125.0)
        raw = rec.stage_run(build, case_id, work_dir)
        reply = SyncApi(state_no_sim).analyze_results(
            sources=[{"path": str(raw), "label": "dut"}],
            recipes=[{"key": "s", "metric": "summary"}],
            all_steps=True,
            include={"fields": ["step_values", "value.temp_c", "value.tnom_c"]},
        )
        rows = reply["results"]["s"]["values"]
        assert [row["step_values"] for row in rows] == [
            {"temp": -40.0},
            {"temp": 27.0},
            {"temp": 125.0},
        ]
        assert [row["value"] for row in rows] == [
            {"temp_c": -40.0, "tnom_c": 27.0},
            {"temp_c": 27.0, "tnom_c": 27.0},
            {"temp_c": 125.0, "tnom_c": 27.0},
        ]


#: What each build stored of ``raw/compress_*``, an RC charge over 5 ms: the
#: points, and for a run reported as coarse, its widest gap (from, to) in s.
COMPRESSION: dict[tuple[str, str], tuple[int, tuple[float, float] | None]] = {
    ("ltspice26", "raw/compress_1mv"): (1046, None),
    ("ltspice26", "raw/compress_1mv_off"): (1046, None),
    ("ltspice26", "raw/compress_1mv_maxstep"): (122, None),
    ("ltspice26", "raw/compress_1v"): (1046, None),
    ("ltspice17", "raw/compress_1mv"): (13, (2.7415e-3, 3.5569e-3)),
    ("ltspice17", "raw/compress_1mv_off"): (1078, None),
    ("ltspice17", "raw/compress_1mv_maxstep"): (13, (3.8243e-3, 4.6993e-3)),
    ("ltspice17", "raw/compress_1v"): (24, (3.3177e-3, 3.6400e-3)),
}


@pytest.mark.parametrize(("build", "case_id"), list(COMPRESSION))
def test_xvii_stores_a_compressed_transient_in_a_few_points_and_26_in_all(
    build: str, case_id: str
):
    """With compression on, XVII kept a few points of the charge, at 1 mV and
    1 V and even under a 50 us maximum step; LTspice 26 kept every point. Off,
    both keep every point and say so in the flags."""
    points, _ = COMPRESSION[build, case_id]
    assert declared_points(build, case_id) == points
    flags = header_fields(build, case_id)["Flags"][0].split()
    assert ("nocompression" in flags) == case_id.endswith("_off")


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(
    ("case_id", "may_be"),
    [("raw/compress_1mv", True), ("raw/compress_1mv_off", False), ("raw/ac", False)],
)
def test_a_header_says_whether_a_raw_may_hold_a_compressed_transient(
    build: str, case_id: str, may_be: bool
):
    """Read off the first plot's header alone, so a reader that only needs the
    compression fact decodes nothing else."""
    assert may_hold_compressed_transient(rec.recorded(build, f"{case_id}.raw")) is may_be


@pytest.mark.parametrize("build", rec.BUILDS)
def test_xvii_measures_a_compressed_run_apart_from_an_uncompressed_one(build: str):
    """XVII's own .meas results move with compression, though less than a
    straight line between the stored points would; 26's do not move."""
    compressed = first_values(build, "raw/compress_1mv")
    uncompressed = first_values(build, "raw/compress_1mv_off")
    # A 1 mV charge with a 1 ms time constant from a 1 us ramp, read at 1 ms.
    assert uncompressed["vat"] == pytest.approx(1e-3 * (1 - math.exp(-0.9995)), rel=1e-5)
    if rec.generation(build) == "xvii":
        assert compressed["vat"] != pytest.approx(uncompressed["vat"], rel=1e-3)
        assert compressed["vavg"] != pytest.approx(uncompressed["vavg"], rel=1e-5)
    else:
        assert compressed == uncompressed


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_gap_no_wider_than_the_decks_maximum_step_is_not_coarse(build: str, tmp_path: Path):
    """XVII's 50 us maximum step still left a gap of most of a millisecond,
    which is reported; the same gap under a deck that asked for steps up to
    1 ms is what the deck asked for."""
    deck = deck_tran_max_step(INPUTS / "raw/compress_1mv_maxstep.cir")
    assert deck == pytest.approx(50e-6)
    raw = rec.decode(build, "raw/compress_1mv_maxstep", tmp_path).raw
    found = coarse_compressed_waveform(raw, max_step=deck)
    _, gap = COMPRESSION[build, "raw/compress_1mv_maxstep"]
    if gap is None:
        assert found is None
        return
    assert found is not None
    assert (found["gap_from_s"], found["gap_to_s"]) == pytest.approx(gap, rel=1e-4)
    assert coarse_compressed_waveform(raw, max_step=1e-3) is None


@pytest.mark.parametrize(("build", "case_id"), list(COMPRESSION))
async def test_analyze_results_reports_a_transient_compression_left_coarse(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """A recipe that reads the run's samples says where compression left it
    coarse, once however many recipes read it."""
    points, gap = COMPRESSION[build, case_id]
    request = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"path": str(rec.stage_run(build, case_id, work_dir)), "label": "dut"}],
            "recipes": [
                {"key": "v", "metric": "value", "expr": "V(out)", "at": "1m"},
                {"key": "s", "metric": "signal_stats", "signal": "V(out)"},
            ],
        }
    )
    data = (await handle_analyze_results(request, state_no_sim)).structured_content
    assert data is not None
    assert "failures" not in data
    found = [o for o in data["observations"] if o["code"] == "coarse_compressed_waveform"]
    if gap is None:
        assert found == []
        return
    (observation,) = found
    evidence = observation["evidence"]
    assert (evidence["run"], evidence["step"], evidence["points"]) == ("dut", 0, points)
    assert evidence["span_s"] == pytest.approx(5e-3)
    assert (evidence["gap_from_s"], evidence["gap_to_s"]) == pytest.approx(gap, rel=1e-4)
    assert "plotwinsize=0" in observation["detail"]


#: The same charge under a maximum step of a fifth of the run, 1 ms: the
#: points each build stored, the widest gap between them being that step.
WIDE_MAX_STEP_POINTS = {"ltspice26": 32, "ltspice17": 12}


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_job_whose_deck_asked_for_wide_steps_is_not_reported_coarse(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """Read through the job that ran it, the run is judged against its own
    deck: a 1 ms gap is the step the deck allowed, on both builds."""
    case_id = "raw/compress_1mv_wide_maxstep"
    assert declared_points(build, case_id) == WIDE_MAX_STEP_POINTS[build]
    raw = rec.decode(build, case_id, work_dir / "decoded").raw
    gap = coarse_compressed_waveform(raw)
    assert gap is not None
    assert gap["gap_to_s"] - gap["gap_from_s"] == pytest.approx(1e-3, rel=1e-6)

    job = make_experiment_job(
        state_no_sim,
        job_id="exp_wide",
        raw=rec.stage_run(build, case_id, work_dir / "run"),
        netlist=INPUTS / f"{case_id}.cir",
    )
    request = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"job_id": job.job_id, "label": "dut"}],
            "recipes": [{"key": "v", "metric": "value", "expr": "V(out)", "at": "1m"}],
        }
    )
    data = (await handle_analyze_results(request, state_no_sim)).structured_content
    assert data is not None
    assert "failures" not in data
    assert [
        o for o in data.get("observations", []) if o["code"] == "coarse_compressed_waveform"
    ] == []


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_one_frequency_ac_is_read_at_its_decks_frequency(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """A stepped .ac at one frequency stores none; its deck's .ac list 100k is
    the frequency, given with that source when the run's deck is known, and
    each step's gain is the low-pass's there. Read by path, with no deck, no
    frequency is given."""
    case_id = "raw/step_ac_one_freq"
    raw = rec.stage_run(build, case_id, work_dir / "run")
    job = make_experiment_job(
        state_no_sim, job_id="exp_one_freq", raw=raw, netlist=INPUTS / f"{case_id}.cir"
    )

    async def values(source: dict[str, str]) -> list[dict[str, Any]]:
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [source],
                "all_steps": True,
                "recipes": [{"key": "v", "metric": "value", "expr": "V(out)"}],
                "include": {"per_run": True},
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None and "failures" not in data
        return data["results"]["v"]["per_run"]["items"]

    rows = await values({"job_id": job.job_id})
    assert [row["step_values"] for row in rows] == ONE_FREQUENCY_STEPS
    for row, gain in zip(rows, ONE_FREQUENCY_GAINS, strict=True):
        value = row["value"]
        assert (value["actual_x"], value["actual_x_source"]) == (100e3, "deck")
        assert value["magnitude_linear"] == pytest.approx(abs(gain), rel=1e-5)
    by_path = await values({"path": str(raw)})
    assert all("actual_x" not in row["value"] for row in by_path)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_one_frequency_noise_is_read_a_step_at_a_time(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """A stepped .noise at one frequency holds one point a step, as the .ac
    does, and the value recipe reads each with no 'at': the thermal noise of
    r through the RC low-pass (100 nF) at 1 kHz, at 27 °C."""
    request = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"path": str(rec.stage_run(build, "raw/step_noise_one_freq", work_dir))}],
            "all_steps": True,
            "recipes": [{"key": "n", "metric": "value", "expr": "V(onoise)"}],
            "include": {"per_run": True},
        }
    )
    data = (await handle_analyze_results(request, state_no_sim)).structured_content
    assert data is not None and "failures" not in data
    rows = data["results"]["n"]["per_run"]["items"]
    assert [row["step_values"] for row in rows] == ONE_FREQUENCY_STEPS
    for row in rows:
        r = row["step_values"]["r"]
        gain = abs(1 / (1 + 2j * math.pi * 1e3 * r * 100e-9))
        density = math.sqrt(4 * 1.380649e-23 * 300.15 * r) * gain
        assert row["value"]["value"] == pytest.approx(density, rel=1e-3)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_measurements_only_call_reports_a_transient_compression_left_coarse(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """No recipe here reads the samples, but XVII computed its .meas results
    from the few points it kept, so the call still says so."""
    _, gap = COMPRESSION[build, "raw/compress_1mv"]
    raw = rec.stage_run(build, "raw/compress_1mv", work_dir)
    request = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"path": str(raw), "label": "dut"}],
            "recipes": [{"key": "m", "metric": "measurements"}],
        }
    )
    data = (await handle_analyze_results(request, state_no_sim)).structured_content
    assert data is not None
    found = [o for o in data["observations"] if o["code"] == "coarse_compressed_waveform"]
    if gap is None:
        assert found == []
        return
    (observation,) = found
    assert observation["evidence"]["gap_from_s"] == pytest.approx(gap[0], rel=1e-4)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_every_reader_of_a_raw_says_compression_left_it_coarse(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """The Python API, plot_waveform and inspect's results report it as
    analyze_results does."""
    _, gap = COMPRESSION[build, "raw/compress_1mv"]
    raw = rec.stage_run(build, "raw/compress_1mv", work_dir)
    plot = await analysis.handle_plot_waveform(
        analysis.PlotWaveformInput(path=str(raw), signals=["V(out)"], open=False),
        state_no_sim,
    )
    listed = await inspect_one(
        state_no_sim, {"kind": "results", "view": "signals", "path": str(raw)}
    )
    assert plot.structured_content is not None
    readers = {
        "plot_waveform": plot.structured_content.get("observations", []),
        "inspect": listed.get("observations", []),
    }
    for reader, observations in readers.items():
        codes = [o["code"] for o in observations]
        assert ("coarse_compressed_waveform" in codes) == (gap is not None), reader


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_reader_finds_a_step_parameter_whatever_its_case(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/step_tran`` steps ``r``, and each reader that takes a step
    parameter's name from a caller finds it as ``R``: the Python API's steps,
    a step chosen by its axis in analyze_results, and group_by.
    plot_waveform's is the next test."""
    raw = rec.stage_run(build, "raw/step_tran", work_dir)
    loaded = SyncApi(state_no_sim).load_raw(path=raw)
    assert [step["R"] for step in loaded.steps] == [1000.0, 2000.0, 4000.0]
    assert [step.get("R") for step in loaded.steps] == [1000.0, 2000.0, 4000.0]

    def analyzed(**selection: Any) -> dict[str, Any]:
        return SyncApi(state_no_sim).analyze_results(
            sources=[{"path": str(raw), "label": "run"}],
            recipes=[{"metric": "value", "key": "v", "expr": "V(out)", "at": "0.9m"}],
            include={"per_run": True},
            **selection,
        )

    (row,) = analyzed(step={"axis": "R", "value": "2k"})["results"]["v"]["per_run"]["items"]
    assert row["step_index"] == 1
    groups = analyzed(all_steps=True, group_by=["R"])["results"]["v"]["groups"]
    assert [group["by"] for group in groups] == [{"R": 1000.0}, {"R": 2000.0}, {"R": 4000.0}]


def says_subcircuit_pin(text: str) -> None:
    """``text`` says IN is a pin of x1, lists x1's pins, and names the current."""
    assert "is a pin of subcircuit instance x1" in text.lower(), text
    assert "pins are in, out" in text.lower(), text
    assert "ix(x1:in) is the current into the pin" in text.lower(), text


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_reader_says_a_subcircuit_pin_is_its_parents_net(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``export/hier_plain_top_run`` holds ``V(n001)`` and ``V(out)``, the
    parent's nets on block ``x1``'s pins IN and OUT, and ``Ix(x1:in)``, the
    current into IN, but no ``V(x1:in)``. Every reader of a signal says that
    IN is a pin, lists the pins in the order the instance line lists their
    nets (the raw's ``Backannotation`` line), and names the current: the
    Python API's trace, a node pair, and analyze_results on this operating
    point. plot_waveform's is the next test."""
    raw = rec.stage_run(build, "export/hier_plain_top_run", work_dir)
    loaded = SyncApi(state_no_sim).load_raw(path=raw)
    for asked in ("V(x1:in)", "V(X1:IN)", "V(x1:in,out)"):
        with pytest.raises(ApiCallError) as refused:
            loaded.trace(asked)
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)
        says_subcircuit_pin(str(refused.value))
    analyzed = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"metric": "value", "key": "v", "expr": "V(x1:in)"}],
    )
    (failure,) = analyzed["failures"]
    says_subcircuit_pin(failure["message"])
    # A name inside the block that is no pin of it gets no such hint.
    with pytest.raises(ApiCallError) as refused:
        loaded.trace("V(x1:mid)")
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    assert "is a pin" not in str(refused.value)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_plot_waveform_says_a_subcircuit_pin_is_its_parents_net(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """plot_waveform charts no operating point, so its case is the transient
    ``raw/subckt_names_tran``: TOP is a pin of ``xa``, whose current XVII
    writes as ``Ix(a:TOP)`` and with no ``Backannotation`` line, so only
    LTspice 26's reply lists the pins."""
    raw = rec.stage_run(build, "raw/subckt_names_tran", work_dir)
    with pytest.raises(ResultError) as refused:
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), signals=["V(xa:top)"], open=False),
            state_no_sim,
        )
    text = str(refused.value).lower()
    assert "'top' is a pin of subcircuit instance xa" in text, text
    current = "ix(a:top)" if build == "ltspice17" else "ix(xa:top)"
    assert f"{current} is the current into the pin" in text, text
    assert ("pins are top, out" in text) == (build != "ltspice17"), text


def refusals_of(state: SessionState, raw: Path, asked: str, *, at: str | None = None) -> list[str]:
    """What each reader of a signal by name says of ``asked``, which must read
    no trace of ``raw``: the Python API's trace, a read of that signal alone
    (refused by the parser process), and the value recipe through
    analyze_results, read off an operating point's bias point or at ``at``."""
    api = SyncApi(state)
    texts = []
    with pytest.raises(ApiCallError) as refused:
        api.load_raw(path=raw).trace(asked)
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    texts.append(str(refused.value))
    with pytest.raises(ApiCallError) as refused:
        api.load_raw(path=raw, signals=[asked])
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    texts.append(str(refused.value))
    recipe = {"metric": "value", "key": "v", "expr": asked, **({"at": at} if at else {})}
    analyzed = api.analyze_results(sources=[{"path": str(raw), "label": "run"}], recipes=[recipe])
    (failure,) = analyzed["failures"]
    texts.append(failure["message"])
    return texts


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_reader_says_a_deck_instances_pin_is_its_parents_net(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/op_one_subckt`` calls ``X1 in a div``, so pin OUT of x1 is net
    ``a``, and the raw holds ``V(a)`` and the current into the pin but no
    ``V(x1:out)``. Every reader says OUT is a pin and names the current, as
    for a sheet's block above; only LTspice 26 writes a ``Backannotation``
    line for a deck's instance, so only its refusals list the pins."""
    raw = rec.stage_run(build, "raw/op_one_subckt", work_dir)
    current = "ix(1:out)" if rec.generation(build) == "xvii" else "ix(x1:out)"
    for text in refusals_of(state_no_sim, raw, "V(x1:out)"):
        lowered = text.lower()
        assert "'out' is a pin of subcircuit instance x1" in lowered, text
        assert f"{current} is the current into the pin" in lowered, text
        assert ("pins are top, out" in lowered) == (rec.generation(build) != "xvii"), text


SCHEMATIC_REFERENCE = (
    "LTspice names a part placed on a schematic by its reference, without the X "
    "its netlist line adds in front."
)
DECK_INSTANCE_X = "An instance a deck calls with X keeps that X in the names a result gives it."
XVII_DROPS_X = (
    "The LTspice build that wrote this result names each subcircuit instance "
    "without the X that starts its name in the netlist."
)
SCHEMATIC_KEEPS_X = (
    "LTspice keeps the X of a schematic part whose reference starts with one, "
    "and of an instance a deck line calls with X."
)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_reader_names_a_schematic_part_by_its_reference(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``export/hier_plain_top_run`` places block X1 on a sheet. Its netlist
    line calls it ``X§X1`` on LTspice 26 and ``XX1`` on XVII, and each build's
    raw names it by its reference, ``Ix(x1:in)``. The netlist's spelling
    ``Ix(xx1:in)`` names nothing as the result writes it, so on either build
    it reads the part's trace (``device_names.instance_readings``)."""
    raw = rec.stage_run(build, "export/hier_plain_top_run", work_dir)
    api = SyncApi(state_no_sim)
    loaded = api.load_raw(path=raw)
    (written,) = [name for name in loaded.signals if name.lower() == "ix(x1:in)"]
    assert loaded.trace("Ix(xx1:in)") == pytest.approx(loaded.trace(written))
    assert written in api.load_raw(path=raw, signals=["Ix(xx1:in)"]).signals


#: Names that miss a trace of ``raw/subckt_names_tran_saved`` only by the X of
#: an instance on their path, and per build generation the trace the refusal
#: names, what the result names otherwise, and why. None where the build
#: reads the name: XVII writes ``Id(a:Mdrv)`` itself, and reads ``xin`` with
#: its X dropped as the ``in`` it writes (``device_names._select``).
DECK_X_SPELLINGS: dict[str, dict[str, tuple[str, str, str] | None]] = {
    "Id(a:Mdrv)": {
        "current": ("Id(xa:Mdrv)", "'a' as 'xa'", DECK_INSTANCE_X),
        "xvii": None,
    },
    "I(a:xin:Rin)": {
        "current": ("I(xa:xin:Rin)", "'a' as 'xa'", DECK_INSTANCE_X),
        "xvii": None,
    },
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("asked", list(DECK_X_SPELLINGS))
def test_every_reader_names_a_deck_instances_trace_by_its_x(
    build: str, asked: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/subckt_names_tran_saved`` holds the devices inside ``Xa`` and
    ``Xa``'s ``Xin``: LTspice 26 names them with each instance's X
    (``Id(xa:Mdrv)``) and XVII without (``Id(a:Mdrv)``). A name that differs
    from one of them only by an instance's X reads no trace, and every reader
    names the one it reads instead and says why. plot_waveform's is the next
    test."""
    raw = rec.stage_run(build, "raw/subckt_names_tran_saved", work_dir)
    expected = DECK_X_SPELLINGS[asked][rec.generation(build)]
    if expected is None:
        assert SyncApi(state_no_sim).load_raw(path=raw).trace(asked).size > 0
        return
    trace, named, why = expected
    for text in refusals_of(state_no_sim, raw, asked, at="0.5u"):
        assert f"{trace} is in this result, which names {named}." in text, text
        assert why in text, text


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_plot_waveform_names_a_deck_instances_trace_by_its_x(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    raw = rec.stage_run(build, "raw/subckt_names_tran_saved", work_dir)
    expected = DECK_X_SPELLINGS["I(a:xin:Rin)"][rec.generation(build)]
    if expected is None:
        plotted = await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), signals=["I(a:xin:Rin)"], open=False),
            state_no_sim,
        )
        assert plotted.structured_content is not None
        assert plotted.structured_content["traces"], plotted.structured_content
        return
    trace, named, why = cast("tuple[str, str, str]", expected)
    with pytest.raises(ResultError) as refused:
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), signals=["I(a:xin:Rin)"], open=False),
            state_no_sim,
        )
    assert f"{trace} is in this result, which names {named}. {why}" in str(refused.value)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_reason_for_an_instances_x_is_the_rule_of_the_results_source(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """The reason given for an instance's X is the rule of where the result
    came from. A sheet's block X1 is ``x1`` on LTspice 26 because its
    reference starts with X, so ``Ix(1:in)`` gets the schematic's rule and
    not a deck's; on XVII it is netlist ``XX1`` without its X. A deck's
    ``Xa`` is ``xa`` on LTspice 26, so ``Id(xxa:Mdrv)`` adds an X no rule
    puts there: the trace is named with no reason. On XVII, where ``Xa`` is
    ``a``, that name is two X from any trace and is named nothing."""
    sheet = rec.stage_run(build, "export/hier_plain_top_run", work_dir / "sheet")
    deck = rec.stage_run(build, "raw/subckt_names_tran_saved", work_dir / "deck")
    reasons = (SCHEMATIC_REFERENCE, SCHEMATIC_KEEPS_X, DECK_INSTANCE_X, XVII_DROPS_X)
    xvii = rec.generation(build) == "xvii"
    expected = (
        f"Ix(x1:IN) is in this result, which names '1' as 'x1'. {XVII_DROPS_X}"
        if xvii
        else f"Ix(x1:in) is in this result, which names '1' as 'x1'. {SCHEMATIC_KEEPS_X}"
    )
    for text in refusals_of(state_no_sim, sheet, "Ix(1:in)"):
        assert expected in text, text
        assert DECK_INSTANCE_X not in text, text
    for text in refusals_of(state_no_sim, deck, "Id(xxa:Mdrv)", at="0.5u"):
        assert ("is in this result" in text) == (not xvii), text
        if not xvii:
            assert "Id(xa:Mdrv) is in this result, which names 'xxa' as 'xa'." in text, text
        assert not any(reason in text for reason in reasons), text


#: A pin asked for under its instance's other X: the instance as the refusal
#: names it, the current into the pin, the pins the raw lists for it (None
#: where it lists none), how the result names the instance and why, per
#: build generation. XVII reads either spelling of these instances, so its
#: refusal is the plain pin note under the name as asked.
X_SPELLED_PINS: dict[tuple[str, str], dict[str, tuple[str, str, str | None, str, str]]] = {
    ("export/hier_plain_top_run", "V(xx1:in)"): {
        "current": ("xx1", "Ix(x1:in)", "in, out", "", ""),
        "xvii": ("xx1", "Ix(x1:IN)", "in, out", "", ""),
    },
    ("raw/subckt_names_tran_saved", "V(a:out)"): {
        "current": ("xa", "Ix(xa:out)", "top, out", "'a' as 'xa'", DECK_INSTANCE_X),
        "xvii": ("a", "Ix(a:OUT)", None, "", ""),
    },
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(("case_id", "asked"), list(X_SPELLED_PINS))
def test_every_reader_says_a_pin_is_its_parents_net_under_either_x(
    build: str, case_id: str, asked: str, state_no_sim: SessionState, work_dir: Path
):
    """A pin asked for under its sheet part's netlist spelling
    (``V(xx1:in)``), or under a deck instance's name without its X
    (``V(a:out)``), is still a pin: every reader says so under the instance's
    name in the result, says how the result names it and why, lists its pins
    where the raw does, and names the current into it."""
    raw = rec.stage_run(build, case_id, work_dir)
    instance, current, pins, named, why = X_SPELLED_PINS[case_id, asked][rec.generation(build)]
    pin = asked[asked.index(":") + 1 : -1]
    at = None if case_id.startswith("export/") else "0.5u"
    for text in refusals_of(state_no_sim, raw, asked, at=at):
        assert f"'{pin}' is a pin of subcircuit instance {instance}," in text, text
        assert f"{current} is the current into the pin." in text, text
        assert (f"{instance}'s pins are {pins}," in text) == (pins is not None), text
        if named:
            assert f"This result names {named}. {why}" in text, text
        else:
            assert "This result names" not in text, text


UNLABELLED_NETS = (
    "This result is a schematic's, and LTspice names a net that has no label N001, N002, ..."
)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_reader_says_a_schematics_unlabelled_nets_are_named_n001(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``export/hier_plain_top_run`` drives block X1 from V1 over a wire with
    no label, which each build's raw holds as ``V(n001)``. A name the sheet
    gives no net, ``V(inp)``, reads nothing, and every reader says how LTspice
    named the sheet's unlabelled nets, lists them, and says a label names one:
    a single node, and a pair's node."""
    raw = rec.stage_run(build, "export/hier_plain_top_run", work_dir)
    texts = refusals_of(state_no_sim, raw, "V(inp)")
    with pytest.raises(ApiCallError) as refused:
        SyncApi(state_no_sim).load_raw(path=raw).trace("V(inp,out)")
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    texts.append(str(refused.value))
    for text in texts:
        assert f"{UNLABELLED_NETS}: here V(n001)." in text, text
        assert "Put a net label inp on the net and run it again to read V(inp)." in text, text


@pytest.mark.parametrize(("build", "case_id"), ALL_COMPLETE)
def test_a_result_is_known_as_a_schematics_by_its_title(build: str, case_id: str, tmp_path: Path):
    """Whether a run was of a sheet, which is when its unlabelled nets are
    N001, …, is read off the raw's title: XVII writes a deck's first line,
    which a sheet's export writes as ``* <sheet>.asc``, and LTspice 26 the
    path of the deck it ran, a sheet's exported ``.net``. Every recorded run
    of a sheet reads as one, and every run of a deck as none."""
    header = rec.decode(build, case_id, tmp_path).raw.header
    assert trace_names.from_schematic(header) == rec.CASES.case(case_id).source.endswith(".asc")


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_device_inside_a_schematic_part_is_named_under_its_reference(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``export/sheet_part_names`` places a stock NMOS given a Prefix of X
    as MB1, running a subcircuit that wraps an NMOS card M1, and calls the
    same subcircuit from a directive as XMB2. LTspice 26 names the device
    inside the part by the part's reference and the one inside the deck's
    instance with its X; XVII names both without the X. On either build the
    netlist's spelling of the part's device names nothing as written, and
    reads it (``device_names.instance_readings``)."""
    if not rec.has(build, "export/sheet_part_names.raw"):
        pytest.skip(rec.CASES.behaviours["sheet-part-trace-names"].pending)
    raw = rec.stage_run(build, "export/sheet_part_names", work_dir)
    loaded = SyncApi(state_no_sim).load_raw(path=raw)
    names = loaded.signals
    deck = "Id(mb2:M1)" if rec.generation(build) == "xvii" else "Id(xmb2:M1)"
    assert {"Id(mb1:M1)", deck} <= set(names), names
    assert loaded.trace("Id(xmb1:M1)") == pytest.approx(loaded.trace("Id(mb1:M1)"))


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_plot_waveform_finds_a_step_parameter_whatever_its_case(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    raw = rec.stage_run(build, "raw/step_tran", work_dir)
    plot = await analysis.handle_plot_waveform(
        analysis.PlotWaveformInput(
            path=str(raw),
            signals=["V(out)"],
            step=StepSelector(axis="R", value="2k"),
            open=False,
        ),
        state_no_sim,
    )
    assert plot.structured_content is not None
    assert plot.structured_content["steps_plotted"] == 1


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_api_says_compression_left_a_raw_coarse(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    _, gap = COMPRESSION[build, "raw/compress_1mv"]
    raw = SyncApi(state_no_sim).load_raw(rec.stage_run(build, "raw/compress_1mv", work_dir))
    codes = [o["code"] for o in raw.observations]
    assert ("coarse_compressed_waveform" in codes) == (gap is not None)


@pytest.mark.parametrize("run", ["step_tran_op_raw", "step_ac_op_raw"])
def test_the_api_says_why_26s_op_raw_of_a_stepped_run_has_no_steps(
    run: str, state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26 wrote one point and no step variable, so trace() is refused
    with the cause and where to read an operating point a step."""
    raw = rec.stage_run("ltspice26", f"raw/{run}.op", work_dir)
    loaded = SyncApi(state_no_sim).load_raw(raw)
    with pytest.raises(ApiCallError, match="does not say which step") as refused:
        loaded.trace(loaded.signals[0])
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    assert "run .op under the same .step" in str(refused.value)


def _step_count_reply(state: SessionState, raw: Path) -> dict[str, Any]:
    """What ``analyze_results`` answers for a raw's summary, which counts its
    steps: the one value, or the one failure."""
    reply = SyncApi(state).analyze_results(
        sources=[{"path": str(raw), "label": "raw"}],
        recipes=[{"key": "summary", "metric": "summary"}],
        include={"fields": ["value"]},
    )
    if reply.get("failures"):
        [failure] = reply["failures"]
        return failure
    [row] = reply["results"]["summary"]["values"]
    return row["value"]


def _steps_refused(state: SessionState, raw: Path, decoded: DecodedRaw) -> str:
    """The reason every reader of how many steps ``raw`` has gives for not
    counting them: the tools' step count, the API's ``step_count`` and
    ``steps``, and ``analyze_results``. Each gives the same one: the
    decoder's, naming the log a reader of the path looked for where there is
    none (``raw_parser.run_log_path``)."""
    log = run_log_path(raw)
    if not log.is_file():
        decoded = decoded.without_log(log.name)
    with pytest.raises(ResultError) as counted:
        get_step_count(decoded)
    reason = str(counted.value)
    loaded = SyncApi(state).load_raw(raw)
    for read in (lambda: loaded.step_count, lambda: loaded.steps):
        with pytest.raises(ApiCallError) as refused:
            read()
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)
        assert str(refused.value) == reason
    assert reason in _step_count_reply(state, raw)["message"]
    return reason


@pytest.mark.parametrize("run", ["step_tran_op_raw", "step_ac_op_raw"])
def test_no_reader_counts_steps_in_26s_op_raw_of_a_stepped_run(
    run: str, state_no_sim: SessionState, work_dir: Path, tmp_path: Path
):
    """The run took three steps and LTspice 26 wrote one point, with nothing
    that says whose step it is: no reader counts its steps, none as zero."""
    raw = rec.stage_run("ltspice26", f"raw/{run}.op", work_dir)
    decoded = rec.decode("ltspice26", f"raw/{run}.op", tmp_path).raw
    reason = _steps_refused(state_no_sim, raw, decoded)
    assert "does not say which step" in reason
    assert "run .op under the same .step" in reason


@pytest.mark.parametrize("build", rec.BUILDS)
def test_no_reader_counts_steps_in_a_stepped_sweep_read_without_its_log(
    build: str, state_no_sim: SessionState, work_dir: Path, tmp_path: Path
):
    """A stepped transient's step values are in its log, and a raw read
    alone cannot be split into steps by them."""
    raw = work_dir / "step_tran.raw"
    raw.write_bytes(rec.recorded(build, "raw/step_tran.raw").read_bytes())
    decoded = rec.decode_file(raw, tmp_path).raw
    assert "Step boundaries are unresolved" in _steps_refused(state_no_sim, raw, decoded)


def test_every_reader_counts_the_step_of_xviis_op_raw_of_a_stepped_run(
    state_no_sim: SessionState, work_dir: Path, tmp_path: Path
):
    """XVII writes the same file's one point after the stepped ``r`` it was
    solved at, so it is one step that says which it is, and every reader
    counts that one."""
    raw = rec.stage_run("ltspice17", "raw/step_tran_op_raw.op", work_dir)
    decoded = rec.decode("ltspice17", "raw/step_tran_op_raw.op", tmp_path).raw
    loaded = SyncApi(state_no_sim).load_raw(raw)
    assert loaded.step_count == len(loaded.steps) == get_step_count(decoded) == 1
    assert loaded.steps == [dict(step.parameters) for step in decoded.descriptor.steps]
    assert list(loaded.steps[0]) == ["r"]
    assert _step_count_reply(state_no_sim, raw)["step_count"] == 1


def test_the_apis_log_readers_say_a_stopped_cases_results_end_early(
    state_no_sim: SessionState, work_dir: Path
):
    """A stopped case that kept its raw is read with the partial_raw
    observation; the log readers carry it as load_raw does."""
    raw = rec.stage_run("ltspice26", "raw/compress_1mv", work_dir)
    job = make_experiment_job(state_no_sim, job_id="exp_stopped", raw=raw)
    case = job.cases[0]
    case.status, case.failure_code = "failed", "run_timeout"
    held = {"points": 600, "axis": "time", "last_axis_value": 2.5e-3}
    case.failure_evidence = {PARTIAL_RAW_KEY: held}
    api = SyncApi(state_no_sim)

    measured = api.measurements(job_id=job.job_id)
    ops = api.device_op_points(job_id=job.job_id)
    loaded = api.load_raw(job_id=job.job_id)

    assert measured["measurements"]["vat"] is not None
    for result in (measured, ops, loaded):
        [read] = result.observations
        assert read["code"] == "partial_raw"
        assert read["evidence"]["last_axis_value"] == pytest.approx(2.5e-3)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_run_stopped_part_way_reports_the_records_it_holds(build: str):
    """The header's point count is whatever LTspice last wrote there; the
    samples after it say how far the run got."""
    path = rec.recorded(build, "raw/tran_killed.raw")
    _, payload = split_raw(path.read_bytes())
    held = len(payload) // 12  # an eight-byte time and one four-byte trace
    progress = read_partial_raw_progress(path, "ltspice")
    assert progress is not None
    assert progress.header_complete
    assert progress.points == held
    assert progress.plot == "Transient Analysis"
    assert progress.last_axis_value is not None
    assert progress.last_axis_value > 0
    # A read of the file reads the points its header declares, and the
    # bytes after them are left unread, and counted.
    declared = declared_points(build, "raw/tran_killed")
    (plot,) = preflight_raw(path, limits=rec.RAW_LIMITS).plots
    assert plot.point_count == declared
    assert plot.bytes_not_read == len(payload) - declared * 12


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_operating_point_raw_beside_a_transient_is_one_point(build: str):
    (plot,) = preflight_raw(
        rec.recorded(build, "raw/tran_op_raw.op.raw"), limits=rec.RAW_LIMITS
    ).plots
    assert (plot.plot_name, plot.point_count, plot.flags) == ("Operating Point", 1, ("real",))


# --------------------------------------------------------------------------
# Logs
# --------------------------------------------------------------------------


def log_cases(build: str) -> list[tuple[str, dict]]:
    return [
        (case_id, entry)
        for case_id, entry in rec.manifest(build)["cases"].items()
        if f"{case_id}.log" in entry["outputs"]
    ]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_log_is_eight_bit_unless_xvii_did_not_finish_the_run(build: str):
    """LTspice 26 writes every log as UTF-8. XVII writes UTF-16 while it runs
    and rewrites the log as 8-bit text when the run completes, except where the
    log holds the Arabic-Indic digit of the ``number_grid_*nonascii_digit*``
    decks, which cp1252 has no byte for. So the log of a run that failed or
    was stopped stays UTF-16, and so does the finished log of each of those
    decks; no other finished log does."""
    seen: dict[str, int] = {}
    kept_for_a_character: set[str] = set()
    for case_id, entry in log_cases(build):
        data = rec.recorded(build, f"{case_id}.log").read_bytes()
        finished = entry["exit_code"] == 0 and not entry["stopped"]
        if not data:
            # A build that crashed before its first line has no encoding to read.
            assert not finished, case_id
            continue
        text, encoding = decode_spice_bytes_with_encoding(data)
        seen[encoding] = seen.get(encoding, 0) + 1
        if rec.generation(build) == "xvii":
            if finished and encoding == "utf-16-le":
                assert "\u0663" in text, case_id
                kept_for_a_character.add(case_id)
            else:
                assert (encoding == "utf-16-le") == (not finished), case_id
        else:
            assert encoding == "utf-8", case_id
        assert not data.startswith((b"\xff\xfe", b"\xef\xbb\xbf")), case_id
    if rec.generation(build) == "xvii":
        # A degree sign is the one byte B0, which is not UTF-8.
        assert seen.get("cp1252", 0) >= 1
        assert seen["utf-16-le"] >= 10
        assert kept_for_a_character == set(NONASCII_DIGIT_LOGS)


#: The decks whose finished XVII log stays UTF-16, each for the digit ``٣``
#: (U+0663) in it, which cp1252 has no byte for.
NONASCII_DIGIT_LOGS = (
    "deck/number_grid_braces_nonascii_digit",
    "deck/number_grid_nonascii_digit_letter_digits",
    "deck/number_grid_nonascii_digit_nothing",
    "deck/number_grid_nonascii_digit_r_digits",
    "deck/number_grid_nonascii_digit_suffix",
    "deck/number_grid_nonascii_digit_suffix_digits",
)


@pytest.mark.parametrize("case_id", NONASCII_DIGIT_LOGS)
def test_a_finished_xvii_log_kept_as_utf16_reads_alike_on_every_route(
    case_id: str, tmp_path: Path
):
    """Each route that decodes a log reads a finished XVII log that stayed
    UTF-16 as the text XVII wrote: the error line that names the digit, with
    no NUL or replacement character."""
    build = next(b for b in rec.BUILDS if rec.generation(b) == "xvii")
    log = rec.recorded(build, f"{case_id}.log")
    text = read_spice_text(log)
    (error,) = [line for line in text.splitlines() if line.startswith("Error on line 2 :")]
    assert "\u0663" in error

    captured, directory = capture_log(tmp_path, source=log)
    decoded = decode_logs(captured, directory, limits=DECODE_LIMITS)
    reads = {
        "read_spice_text": text,
        "read_log_text": read_log_text(log),
        "error_context": extract_error_context(log),
        "diagnostics": "\n".join(extract_log_diagnostics(log)["errors"]),
        "measurements": "\n".join(parse_measurements(log)["errors"] or ()),
        "parser_worker": json.dumps(
            [decoded["error_context"], decoded["diagnostics"], decoded["measurements"]],
            ensure_ascii=False,
        ),
    }
    for route, read in reads.items():
        assert error in read, route
        assert "\x00" not in read and "\ufffd" not in read, route


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_run_whose_title_holds_a_byte_cp1252_lacks_is_read(build: str, tmp_path: Path):
    """XVII copies a deck's title line into its log as the bytes it was given.
    A title saved in a double-byte code page holds bytes cp1252 gives no
    character (81, 8D, 8F, 90, 9D), and a log holding one was refused as
    undecodable, the run's result with it. LTspice 26 names the deck's path
    there instead."""
    case_id = "deck/bytes_outside_cp1252"
    title = (INPUTS / rec.CASES.case(case_id).source).read_bytes().split(b"\n")[0]
    assert {0x81, 0x8D, 0x8F, 0x90, 0x9D} <= set(title)
    log = rec.recorded(build, f"{case_id}.log")
    assert (title in log.read_bytes()) == (rec.generation(build) == "xvii")
    assert rec.operating_point(build, case_id, tmp_path)["v(b)"] == pytest.approx(0.5)
    assert extract_log_diagnostics(log)["errors"] == []
    assert parse_measurements(log)["measurements"] == {}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_temperature_lines_are_read(build: str):
    text = read_spice_text(rec.recorded(build, "raw/op.log"))
    assert parse_temperatures(text=text) == (27.0, 27.0)
    hot = read_spice_text(rec.recorded(build, "deck/options_temp.log"))
    assert parse_temperatures(text=hot) == (50.0, 27.0)


def answered(build: str, data: Any, deck: Path) -> Any:
    """A recorded log's measurement table as every reader returns it, each
    entry naming the field holding its result, read with the build's own
    rules and the case's deck."""
    producer = Producer("ltspice", rec.manifest(build)["reported_build"], None)
    return answered_measurements(data, producer, measurement_cards(deck))


def first_values(build: str, case_id: str) -> dict[str, float]:
    """The first value of each measurement in a recorded log, by name."""
    data = cast(dict[str, Any], parse_measurements(rec.recorded(build, f"{case_id}.log")))
    return {name: entry["values"][0] for name, entry in data["measurements"].items()}


@pytest.mark.parametrize("build", rec.BUILDS)
class TestMeasurements:
    def measured(self, build: str, case_id: str) -> dict[str, Any]:
        return cast(dict[str, Any], parse_measurements(rec.recorded(build, f"{case_id}.log")))

    def test_every_form_is_read_to_the_circuits_own_numbers(self, build: str):
        """RC = 100 us charging to 1 V over 1 ms, from a 1 us edge."""
        data = self.measured(build, "log/meas_forms")
        assert data["failed_measurements"] == []
        value = {name: entry["values"][0] for name, entry in data["measurements"].items()}
        assert set(value) == {
            "m_max", "m_min", "m_pp", "m_avg", "m_rms", "m_integ", "m_find", "m_when",
            "m_findwhen", "m_trigtarg", "m_param", "m_deriv", "m_nokind", "m_expr",
        }  # fmt: skip
        tau = 100e-6
        assert value["m_max"] == pytest.approx(1 - math.exp(-10), abs=2e-5)
        assert value["m_min"] == 0.0
        assert value["m_pp"] == value["m_max"]
        assert value["m_find"] == pytest.approx(1 - math.exp(-5), abs=2e-4)
        assert value["m_trigtarg"] == pytest.approx(tau * math.log(9), rel=5e-3)
        assert value["m_param"] == pytest.approx(2 * value["m_max"], rel=1e-5)
        assert value["m_expr"] == pytest.approx(2 * value["m_find"] + 1, rel=1e-5)
        assert value["m_nokind"] == 1.0
        entries = data["measurements"]
        assert (entries["m_avg"]["range_from"], entries["m_avg"]["range_to"]) == (0.0, 0.0005)
        assert entries["m_find"]["at"] == 0.0005
        assert (entries["m_trigtarg"]["range_from"], entries["m_trigtarg"]["range_to"]) == (
            pytest.approx(tau * math.log(1 / 0.9), abs=2e-6),
            pytest.approx(tau * math.log(10), abs=2e-6),
        )

    def test_a_crossing_is_reported_as_the_time_it_happened(self, build: str):
        """A WHEN measurement prints the level it looked for and the time it
        found it; the time is the result."""
        data = parse_measurements(rec.recorded(build, "log/meas_forms.log"))
        flat, _, _, _ = aggregate_log_measurements(
            answered(build, data, INPUTS / "log/meas_forms.cir")
        )
        assert flat["m_when"][0] == pytest.approx(100e-6 * math.log(2), abs=3e-6)
        assert data["measurements"]["m_when"]["values"] == [0.5]

    def printed(self, build: str, case_id: str) -> dict[str, str]:
        """Each measurement's result line as the log prints it, by name, lower case."""
        text = read_log_text(rec.recorded(build, f"{case_id}.log"))
        return {
            name: rest.strip().lower()
            for name, rest in re.findall(r"^([a-z][a-z0-9_]*): (.*)$", text, re.M)
        }

    def test_a_when_threshold_is_printed_as_written_with_the_crossing_at(self, build: str):
        """After ``=`` LTspice prints a WHEN's threshold as the deck writes it: a
        parameter, an expression or another measurement. XVII evaluates a
        braced threshold; LTspice 26 prints the braces. The crossing follows
        ``AT``, and the server reads it from there."""
        case_id = "log/meas_when_threshold_tran"
        printed = self.printed(build, case_id)
        xvii = rec.generation(build) == "xvii"
        written = {
            name: line.rsplit(" at ", 1)[0] for name, line in printed.items() if name != "vmax"
        }
        assert written == {
            "t_number": "v(out)=0.5",
            "t_param": "v(out)=vth",
            "t_expr": "v(out)=1/sqrt(4)",
            "t_braced": "v(out)=0.5" if xvii else "v(out)={vth}",
            "t_meas": "v(out)=vmax/2",
        }
        data = parse_measurements(rec.recorded(build, f"{case_id}.log"))
        flat, _, _, _ = aggregate_log_measurements(
            answered(build, data, INPUTS / f"{case_id}.cir")
        )
        crossing, half_max = flat["t_number"][0], flat["t_meas"][0]
        assert crossing is not None and half_max is not None
        assert crossing == pytest.approx(100e-6 * math.log(2), abs=3e-6)
        assert flat["t_param"][0] == flat["t_expr"][0] == crossing
        assert crossing == float(printed["t_param"].rsplit(" at ", 1)[1])
        # Half the maximum is just under 0.5, so it is crossed just before.
        assert crossing - 1e-7 < half_max < crossing

    @pytest.mark.parametrize(
        "case_id", ["log/meas_when_threshold_tran", "log/meas_when_threshold_ac"]
    )
    def test_a_when_against_a_non_number_fails_only_its_own_entry(
        self, build: str, case_id: str, tmp_path: Path
    ):
        """LTspice prints a crossing for each WHEN of these runs (all but XVII's
        ``f_param``, which it fails). Where the threshold it prints after ``=``
        is a parameter, an expression, a braced expression or another
        measurement, the server's log decoder fails that entry alone: its value
        is null and it carries the line LTspice printed and the reason, with the
        crossing as its ``at``. Every measurement the log printed has an entry,
        and every other one reads. The same measurements stepped print a table
        of crossings, which it reads."""
        printed = self.printed(build, case_id)
        whens = {name: line for name, line in printed.items() if name[1] == "_"}
        assert whens and all(" at " in line for line in whens.values())
        plain = rec.decode_log(build, case_id, tmp_path / "plain").section("measurements")
        assert plain["status"] == "parsed"
        entries = plain["value"]["measurements"]
        assert set(printed) <= set(entries)
        unreadable = set()
        for name, line in whens.items():
            threshold, crossing = line.split("=", 1)[1].rsplit(" at ", 1)
            entry = entries[name]
            assert entry["at"] == float(crossing), name
            try:
                float(threshold)
            except ValueError:
                unreadable.add(name)
                assert entry["values"] == [None], name
                assert entry["unreadable"]["line"].lower() == f"{name}: {line}"
                assert threshold in entry["unreadable"]["reason"].lower()
            else:
                assert "unreadable" not in entry and entry["values"][0] is not None, name
        assert unreadable and len(unreadable) < len(entries)
        # A measurement LTspice itself FAIL'ed is listed as failed, not as unreadable.
        failed = set(plain["value"]["failed_measurements"])
        assert not failed & unreadable
        assert all("unreadable" not in entries[name] for name in failed)
        others = [entry for name, entry in entries.items() if name not in unreadable | failed]
        assert all(entry["values"][0] is not None for entry in others)
        stepped = rec.decode_log(build, f"{case_id}_step", tmp_path / "stepped")
        assert stepped.section("measurements")["status"] == "parsed"

    def test_a_threshold_printed_in_braces_fails_only_its_own_entry(self, build: str):
        """LTspice 26 prints ``t_braced: V(out)={vth} AT ...``, a line
        spicelib's reader does not match. The server's parser still gives the
        measurement an entry: unreadable, with the line and the reason, and the
        crossing as its ``at``, as for the same threshold printed as ``vth``.
        XVII prints ``v(out)=0.5``, which it reads. Either way the crossing is
        the measurement's result."""
        case_id = "log/meas_when_threshold_tran"
        data = parse_measurements(rec.recorded(build, f"{case_id}.log"))
        entries = cast(dict[str, Any], data["measurements"])
        braced, param = entries["t_braced"], entries["t_param"]
        assert braced["at"] == param["at"]
        if rec.generation(build) == "xvii":
            assert braced["values"] == [0.5]
            assert "unreadable" not in braced
        else:
            assert braced["values"] == [None]
            assert braced["unreadable"]["line"] == "t_braced: V(out)={vth} AT 6.98157501917e-05"
            assert "'{vth}'" in braced["unreadable"]["reason"]
        assert list(data["measurements"]) == [
            "t_number", "t_param", "t_expr", "t_braced", "vmax", "t_meas",
        ]  # fmt: skip
        flat, _, _, _ = aggregate_log_measurements(
            answered(build, data, INPUTS / f"{case_id}.cir")
        )
        assert flat["t_braced"] == flat["t_param"] == flat["t_number"]

    def test_only_xvii_fails_an_ac_when_against_a_parameter(self, build: str):
        """``WHEN mag(V(out))=k`` with ``.param k=0.70710678``: XVII prints it
        FAIL'ed, alone and stepped. LTspice 26 finds the 1 kHz corner, as for
        the same number written out."""
        xvii = rec.generation(build) == "xvii"
        for case_id in ("log/meas_when_threshold_ac", "log/meas_when_threshold_ac_step"):
            assert self.measured(build, case_id)["failed_measurements"] == (
                ["f_param"] if xvii else []
            )
        case_id = "log/meas_when_threshold_ac"
        flat, _, _, _ = aggregate_log_measurements(
            answered(
                build,
                parse_measurements(rec.recorded(build, f"{case_id}.log")),
                INPUTS / f"{case_id}.cir",
            )
        )
        assert flat["f_number"][0] == pytest.approx(1000.0, rel=1e-3)
        assert flat["f_param"] == ([None] if xvii else flat["f_number"])

    @pytest.mark.parametrize("analysis", ["tran", "ac"])
    def test_a_stepped_when_table_is_headed_by_the_threshold_as_written(
        self, build: str, analysis: str
    ):
        """A stepped run prints a table per measurement. A WHEN's column is
        headed by its threshold as written (XVII evaluates a braced one), and
        its rows are each step's crossing, which the server reads."""
        case_id = f"log/meas_when_threshold_{analysis}_step"
        text = read_log_text(rec.recorded(build, f"{case_id}.log"))
        heads = {
            name: head.strip().lower()
            for name, head in re.findall(
                r"^Measurement: (\S+)\r?\n\s*step\t([^\r\n]*)", text, re.M
            )
        }
        xvii = rec.generation(build) == "xvii"
        if analysis == "tran":
            assert heads == {
                "t_number": "v(out)=0.5",
                "t_param": "v(out)=vth",
                "t_expr": "v(out)=1/sqrt(4)",
                "t_braced": "v(out)=0.5" if xvii else "v(out)={vth}",
                "vmax": "max(v(out))\tfrom\tto",
                "t_meas": "v(out)=vmax/2",
            }
            same = ("t_number", "t_param", "t_expr", "t_braced")
            expected = pytest.approx([100e-6 * math.log(2), 200e-6 * math.log(2)], abs=3e-6)
        else:
            parameter = {} if xvii else {"f_param": "mag(v(out))=k"}
            assert heads == {
                "f_number": "mag(v(out))=0.70710678",
                **parameter,
                "f_expr": "mag(v(out))=1/sqrt(2)",
                "g0": "mag(v(out))\tat",
                "f_meas": "mag(v(out))=g0/sqrt(2)",
            }
            same = ("f_number", *parameter, "f_expr")
            expected = pytest.approx([1000.0, 500.0], rel=1e-3)
        entries = self.measured(build, case_id)["measurements"]
        for name in same:
            assert entries[name]["values"] == expected, name

    def test_a_failed_measurement_is_named_and_the_others_kept(self, build: str):
        data = self.measured(build, "log/meas_failed")
        assert data["failed_measurements"] == ["never", "depends"]
        assert data["measurements"]["never"]["values"] == [None]
        assert data["measurements"]["before"]["values"][0] == pytest.approx(1.0, abs=1e-4)
        assert data["measurements"]["after"]["values"] == [0.0]

    def test_complex_results_are_read_as_magnitudes(self, build: str):
        data = self.measured(build, "log/meas_ac")
        value = {name: entry["values"][0] for name, entry in data["measurements"].items()}
        # The log prints (-3.0103dB,-45°); the corner of the low-pass is 1 kHz.
        assert value["g1k"] == pytest.approx(1 / math.sqrt(2), rel=1e-5)
        assert value["gmax"] == pytest.approx(1.0, abs=1e-4)
        assert data["measurements"]["fc"]["at"] == pytest.approx(1000.0, rel=1e-5)

    def test_a_real_result_keeps_its_sign(self, build: str):
        """A function that returns a real number is printed in the same polar
        form, and a negative one at an angle of 180: ph(V(out)) at the corner
        of the low-pass is (33.0643dB,180°), which is -45."""
        value = first_values(build, "deck/meas_functions")
        assert value["g_ph"] == pytest.approx(-45.0, rel=1e-4)
        assert value["g_re"] == pytest.approx(0.5, rel=1e-5)
        assert value["g_im"] == pytest.approx(-0.5, rel=1e-5)
        assert value["g_mag"] == pytest.approx(1 / math.sqrt(2), rel=1e-5)

    @pytest.mark.parametrize("form", ["polar", "cartesian"])
    def test_meascplxfmt_changes_the_print_and_not_the_numbers(self, build: str, form: str):
        """Polar prints (magnitude,angle°) in plain units and cartesian prints
        (real,imaginary), where the default prints dB: V(out) of the low-pass
        at its 1 kHz corner reads as its magnitude, and a real result as its
        signed value, in either."""
        data = self.measured(build, f"log/meas_cplxfmt_{form}")
        assert data["failed_measurements"] == []
        value = {name: entry["values"][0] for name, entry in data["measurements"].items()}
        assert value == pytest.approx(
            {
                "g": 1 / math.sqrt(2),
                "g_mag": 1 / math.sqrt(2),
                "g_neg": -1 / math.sqrt(2),
                "g_ph": -45.0,
                "g_re": 0.5,
            },
            rel=1e-5,
        )
        printed = rec.recorded(build, f"log/meas_cplxfmt_{form}.log").read_bytes()
        assert b"dB" not in printed.replace(b"\x00", b"")

    def test_stepped_tables_are_read_per_step(self, build: str):
        data = self.measured(build, "log/meas_step")
        entries = data["measurements"]
        assert data["step_count"] == 3
        assert entries["s_max"]["values"] == pytest.approx([0.99996, 0.99327, 0.39332], abs=2e-5)
        # A column that is the same for every step is reported once.
        assert entries["s_find"]["at"] == 0.0005
        assert entries["s_avg"]["range_to"] == 0.0005
        assert len(entries["s_rise"]["range_from"]) == 3
        assert entries["s_param"]["values"] == pytest.approx(
            [2 * v for v in entries["s_max"]["values"]], rel=1e-5
        )
        # XVII takes few points on the first edge and interpolates between them.
        assert entries["s_rise"]["values"] == pytest.approx(
            [r * 100e-9 * math.log(0.9 / 0.7) for r in (1e3, 2e3, 2e4)], rel=6e-2
        )

    def test_a_step_where_a_measurement_fails(self, build: str):
        """With 20k the output never reaches 0.5 V inside the run. LTspice 26
        prints ``failed`` for that step. XVII prints 0, which the log does not
        tell apart from a crossing at time zero."""
        crossing = self.measured(build, "log/meas_step")["measurements"]["s_when"]["values"]
        assert crossing[:2] == pytest.approx(
            [1e3 * 100e-9 * math.log(2), 2e3 * 100e-9 * math.log(2)], abs=3e-6
        )
        assert crossing[2] == (0.0 if rec.generation(build) == "xvii" else None)

    async def test_a_zero_xvii_may_have_printed_for_a_failure_is_not_an_answer(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The measurements recipe gives no number for a step whose row XVII
        printed 0, and names the step as not established, which its
        statistics count as such and not as a failure; LTspice 26, which
        prints ``failed``, has its failure counted. A bare log path names no
        build, so it may be XVII's: its zero is not established either."""
        log = work_dir / "meas_step.log"
        log.write_bytes(rec.recorded(build, "log/meas_step.log").read_bytes())
        result = await metrics.measurements(
            services.resolve_analysis_source(state_no_sim, log_file=str(log)),
            MeasurementsRecipe(key="meas", metric="measurements"),
            None,
            state_no_sim,
        )
        assert "observations" not in result
        stats = result["stats"]["s_when"]
        assert stats["valid_count"] == 2
        assert stats["min"] > 0
        if rec.generation(build) == "xvii":
            assert stats["failure_count"] == 0
            assert stats["no_number"] == {"not_established": 1}
            assert result["not_established"]["s_when"]["steps"] == [2]
            assert "failed_measurements" not in result
        else:
            assert stats["failure_count"] == 1
            assert stats["no_number"] == {}
            assert "not_established" not in result
            assert result["failed_measurements"] == ["s_when"]

    async def test_a_jobs_recorded_build_decides_whether_a_zero_is_an_answer(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """A job's case records the build its run named: on XVII the step that
        read 0 is not established, over every step and on that step's row,
        and the row of a step that measured names nothing."""
        if rec.generation(build) != "xvii":
            pytest.skip("only XVII prints 0 for a failed step")
        log = rec.stage_run(build, "log/meas_step", work_dir).with_suffix(".log")
        source = services.resolve_analysis_source(state_no_sim, log_file=str(log))
        recipe = MeasurementsRecipe(key="meas", metric="measurements")
        recorded = replace(source, simulator_version=rec.manifest(build)["reported_build"])
        whole, first, last = await metrics.measurement_rows(
            recorded, recipe, [None, 0, 2], state_no_sim
        )
        for result in (whole, last):
            assert result["not_established"]["s_when"]["steps"] == [2]
            assert "observations" not in result
        assert last["stats"]["s_when"]["valid_count"] == 0
        assert "not_established" not in first
        assert first["stats"]["s_when"]["valid_count"] == 1

    def read_steps(self, log: Path, state: SessionState, **selection: Any) -> dict[str, Any]:
        """The measurements recipe's reply over a log, steps chosen."""
        return SyncApi(state).analyze_results(
            sources=[{"path": str(log), "label": "log"}],
            recipes=[{"metric": "measurements", "key": "meas"}],
            include={"per_run": True},
            **selection,
        )

    def test_each_steps_row_is_read_with_its_step_values(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """Row n of every table is the step the n-th ``.step`` line names, so
        each step's row comes back with that line's values."""
        log = rec.stage_run(build, "log/meas_step", work_dir).with_suffix(".log")
        reply = self.read_steps(log, state_no_sim, all_steps=True)
        rows = reply["results"]["meas"]["per_run"]["items"]
        table = self.measured(build, "log/meas_step")["measurements"]
        assert [row["step_index"] for row in rows] == [0, 1, 2]
        assert [row["step_values"] for row in rows] == [{"r": 1e3}, {"r": 2e3}, {"r": 2e4}]
        for index, row in enumerate(rows):
            assert row["value"]["measured"]["s_max"] == table["s_max"]["values"][index]
            assert row["value"]["measured"]["s_rise"] == table["s_rise"]["values"][index]
        failed = rows[2]["value"]
        if rec.generation(build) == "xvii":
            # XVII prints 0 for the crossing it never found, as it prints a
            # crossing at 0 s: the row gives no number and names the step.
            assert failed["measured"]["s_when"] is None
            assert failed["not_established"]["s_when"]["steps"] == [2]
            assert "failed_measurements" not in failed
        else:
            assert failed["measured"]["s_when"] is None
            assert failed["failed_measurements"] == ["s_when"]

    def test_one_step_is_chosen_by_its_value(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        log = rec.stage_run(build, "log/step_temp", work_dir).with_suffix(".log")
        reply = self.read_steps(log, state_no_sim, step={"axis": "temp", "value": 27})
        (row,) = reply["results"]["meas"]["per_run"]["items"]
        assert (row["step_index"], row["step_values"]) == (1, {"temp": 27.0})
        # 1 V across 1 kohm at the nominal temperature.
        assert row["value"]["measured"]["ir"] == pytest.approx(1e-3, rel=1e-6)

    def test_two_stepped_parameters_pair_each_row(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The second .step line steps r first, under each c."""
        log = rec.stage_run(build, "log/step_two_params", work_dir).with_suffix(".log")
        rows = self.read_steps(log, state_no_sim, all_steps=True)["results"]["meas"]["per_run"][
            "items"
        ]
        assert [row["step_values"] for row in rows] == [
            {"r": 1e3, "c": 1e-7},
            {"r": 2e3, "c": 1e-7},
            {"r": 1e3, "c": 2e-7},
            {"r": 2e3, "c": 2e-7},
        ]
        vend = [row["value"]["measured"]["vend"] for row in rows]
        # One time constant: r*c is the same for the middle two.
        assert vend[1] == pytest.approx(vend[2], rel=2e-4)
        assert vend[0] > vend[1] > vend[3]
        groups = self.read_steps(log, state_no_sim, all_steps=True, group_by=["c"])["results"][
            "meas"
        ]["groups"]
        assert [(group["by"], group["count"]) for group in groups] == [
            ({"c": 1e-7}, 2),
            ({"c": 2e-7}, 2),
        ]

    def test_a_step_parameter_is_found_by_the_decks_spelling(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The deck steps ``Rv`` and both builds log ``.step rv=...``, so the
        rows carry ``rv``; a step chosen by ``Rv``, and rows grouped by ``Rv``,
        still find it."""
        case_id = "log/meas_when_threshold_tran_step"
        assert ".step param Rv" in (INPUTS / f"{case_id}.cir").read_text(encoding="utf-8")
        assert ".step rv=2000" in read_log_text(rec.recorded(build, f"{case_id}.log"))
        log = rec.stage_run(build, case_id, work_dir).with_suffix(".log")
        reply = self.read_steps(log, state_no_sim, step={"axis": "Rv", "value": "2k"})
        (row,) = reply["results"]["meas"]["per_run"]["items"]
        assert (row["step_index"], row["step_values"]) == (1, {"rv": 2000.0})
        groups = self.read_steps(log, state_no_sim, all_steps=True, group_by=["Rv"])["results"][
            "meas"
        ]["groups"]
        assert [(group["by"], group["count"]) for group in groups] == [
            ({"Rv": 1000.0}, 1),
            ({"Rv": 2000.0}, 1),
        ]

    def test_rows_the_step_lines_do_not_number_are_refused(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """Without one ``.step`` line per row, a row's step is unknown; the
        statistics over every row still read."""
        log = work_dir / "meas_step.log"
        text, codec = decode_spice_bytes_with_encoding(
            rec.recorded(build, "log/meas_step.log").read_bytes()
        )
        kept = (line for line in text.splitlines(keepends=True) if not line.startswith(".step"))
        log.write_bytes(encode_spice_text("".join(kept), codec))
        (failure,) = self.read_steps(log, state_no_sim, all_steps=True)["failures"]
        assert "hold 3 steps and its .step lines name 0" in failure["message"]
        assert self.read_steps(log, state_no_sim)["outcome"] == "complete"

    def test_a_directive_that_does_not_parse(self, build: str):
        """LTspice 26 stops before the run and says where; XVII runs, reports
        the directive and takes the measurements around it. The directive
        check and the lint refuse the parenthesis left open before either."""
        card = next(c for c in rec.deck_cards("log/meas_bad_syntax.cir") if c.name == "broken")
        error = validate_directive(card.body, "LTspice")
        assert error is not None
        assert error.rule_name == "meas_unclosed_paren"
        assert _lint_refusals("log/meas_bad_syntax") == [
            ("meas-unclosed-paren-ltspice", ".meas tran broken FIND V(out AT 0.5m")
        ]
        log = rec.recorded(build, "log/meas_bad_syntax.log")
        diagnostics = extract_log_diagnostics(log)
        if rec.generation(build) == "xvii":
            assert diagnostics["errors"] == ["Error: FIND can not be evaluated over an interval."]
            assert set(parse_measurements(log)["measurements"]) == {"before", "after"}
        else:
            assert rec.entry(build, "log/meas_bad_syntax")["exit_code"] == 1
            (block,) = diagnostics["errors"]
            assert block.splitlines()[0].endswith('(7): Expected ")" here.')
            (failed,) = diagnostics["meas_errors"]
            assert failed["directive"] == ".meas tran broken FIND V(out AT 0.5m"
            # The relayed failure carries the directive check's fix.
            assert failed["suggestion"] == error.suggestion


#: How long log/meas_trig runs: two whole periods of its 1 kHz sine of amplitude 1.
_TWO_PERIODS = 2e-3
_W = 2 * math.pi * 1e3
#: 2*pi*1k*time read as an angle in degrees, in radians.
_W_AS_DEGREES = _W * math.pi / 180


def _integral_of_sin_times_sin(a: float, b: float, end: float) -> float:
    """The integral of sin(a*t)*sin(b*t) from 0 to ``end``, for a != b."""
    return (math.sin((a - b) * end) / (a - b) - math.sin((a + b) * end) / (a + b)) / 2


def _integral_of_sin_times_cos(a: float, b: float, end: float) -> float:
    """The integral of sin(a*t)*cos(b*t) from 0 to ``end``, for a != b."""
    return ((1 - math.cos((a + b) * end)) / (a + b) + (1 - math.cos((a - b) * end)) / (a - b)) / 2


@pytest.mark.parametrize("build", rec.BUILDS)
class TestMeasurementAngleUnit:
    """The unit of a trig function's angle inside a .meas.

    Read in radians, as a B source reads it, INTEG V(s)*sin(2*pi*1k*time) over
    the deck's two periods is 1 ms and INTEG V(s)*cos(2*pi*1k*time) is 0. On
    both builds' own defaults a .meas reads the angle in degrees; the
    RadianMeasure setting ("Use radian measure in waveform expressions")
    turns it to radians. A B source is in radians either way.
    """

    def test_on_the_defaults_a_measurement_reads_angles_in_degrees(self, build: str):
        value = first_values(build, "log/meas_trig")
        assert value["m_sin_30"] == pytest.approx(0.5)
        assert value["m_cos_pi"] == pytest.approx(math.cos(math.radians(math.pi)), rel=1e-5)
        assert value["m_tan_45"] == pytest.approx(1.0)
        assert value["m_asin"] == pytest.approx(30.0)
        assert value["m_acos"] == pytest.approx(60.0)
        assert value["m_atan"] == pytest.approx(45.0)
        assert value["m_atan2"] == pytest.approx(45.0)
        assert value["m_atan2_deg"] == pytest.approx(45 * 180 / math.pi, rel=1e-5)
        # The integrals the deck asked for are 1 ms and 0. Read in degrees,
        # 2*pi*1k*time is a 17.45 Hz sine, and the results are these instead.
        assert value["m_sin"] == pytest.approx(
            _integral_of_sin_times_sin(_W, _W_AS_DEGREES, _TWO_PERIODS), rel=2e-3
        )
        assert value["m_cos"] == pytest.approx(
            _integral_of_sin_times_cos(_W, _W_AS_DEGREES, _TWO_PERIODS), rel=2e-3
        )
        assert value["m_sin_fo"] == value["m_sin"]

    def test_with_the_setting_a_measurement_reads_angles_in_radians(self, build: str):
        value = first_values(build, "log/meas_trig_radian")
        assert value["m_sin"] == pytest.approx(_TWO_PERIODS / 2, rel=1e-3)
        assert value["m_sin_fo"] == value["m_sin"]
        assert value["m_cos"] == pytest.approx(0.0, abs=1e-8)
        assert value["m_sin_30"] == pytest.approx(math.sin(30), rel=1e-5)
        assert value["m_cos_pi"] == pytest.approx(-1.0)
        assert value["m_tan_45"] == pytest.approx(math.tan(45), rel=1e-5)
        assert value["m_asin"] == pytest.approx(math.asin(0.5), rel=1e-5)
        assert value["m_acos"] == pytest.approx(math.acos(0.5), rel=1e-5)
        assert value["m_atan"] == pytest.approx(math.pi / 4, rel=1e-5)
        assert value["m_atan2"] == pytest.approx(math.pi / 4, rel=1e-5)
        assert value["m_atan2_deg"] == pytest.approx(45.0, rel=1e-5)

    def test_time_pi_and_the_hyperbolic_functions_do_not_depend_on_it(self, build: str):
        for case_id in ("log/meas_trig", "log/meas_trig_radian"):
            value = first_values(build, case_id)
            assert value["m_time"] == pytest.approx(1e-3)
            assert value["m_pi"] == pytest.approx(math.pi, rel=1e-5)
            assert value["m_sinh"] == pytest.approx(math.sinh(1), rel=1e-5)
            assert value["m_tanh"] == pytest.approx(math.tanh(1), rel=1e-5)

    def test_a_b_source_works_in_radians_whatever_the_setting(self, build: str, tmp_path: Path):
        raw = rec.decode(build, "log/meas_trig", tmp_path).raw
        time = np.abs(raw.get_wave("time", 0))
        assert np.allclose(raw.get_wave("V(batan2)", 0), math.pi / 4)
        assert np.allclose(raw.get_wave("V(bcospi)", 0), -1.0)
        area = float(np.trapezoid(raw.get_wave("V(bsin)", 0), time))
        assert area == pytest.approx(_TWO_PERIODS / 2, rel=1e-3)
        # The log's measurements of the B-source nodes take no angle, so the
        # setting leaves them as they were.
        default = first_values(build, "log/meas_trig")
        radian = first_values(build, "log/meas_trig_radian")
        names = {"b_cos", "b_sin", "b_atan2", "b_cos_pi"}
        assert {name: default[name] for name in names} == {name: radian[name] for name in names}
        assert default["b_sin"] == pytest.approx(_TWO_PERIODS / 2, rel=1e-3)
        assert default["b_cos"] == pytest.approx(0.0, abs=1e-8)

    def test_ph_gives_degrees_unless_the_setting_says_radians(self, build: str):
        """At the corner of the RC low-pass the phase is -45 degrees."""
        phase = first_values(build, "log/meas_phase")["g_ph"]
        assert phase == pytest.approx(-45.0, rel=1e-5)
        phase = first_values(build, "log/meas_phase_radian")["g_ph"]
        assert phase == pytest.approx(-math.pi / 4, rel=1e-5)

    def test_the_lint_refuses_the_measurements_the_setting_changes_and_no_other(self, build: str):
        default = first_values(build, "log/meas_trig")
        radian = first_values(build, "log/meas_trig_radian")
        changed = {
            name
            for name in default
            if not math.isclose(default[name], radian[name], rel_tol=1e-6, abs_tol=1e-9)
        }
        deck = INPUTS / "log/meas_trig.cir"
        findings = lint_deck(read_spice_text(deck), deck, "ltspice", "LTspice")
        assert {f["subject"] for f in findings if f["rule_id"] == "meas-trig-degrees"} == changed


@pytest.mark.parametrize("build", rec.BUILDS)
def test_db_of_a_complex_voltage_is_its_complex_logarithm(build: str):
    """At the corner of the RC low-pass the gain is -3.0103 dB. db(V(out)) is
    20*log10 of the complex voltage, printed as (17.4507dB,-113.81°), so it
    reads as that number's magnitude with the gain as its real part.
    db(mag(V(out))) and re(db(V(out))) are the gain. A WHEN on either form
    finds the corner."""
    data = parse_measurements(rec.recorded(build, "log/meas_db.log"))
    value = {name: entry["values"][0] for name, entry in data["measurements"].items()}
    gain_db = 20 * math.log10(1 / math.sqrt(2))
    complex_log = complex(gain_db, 20 * (-math.pi / 4) / math.log(10))
    assert value["g_db"] == pytest.approx(abs(complex_log), rel=1e-4)
    assert value["g_db_mag"] == pytest.approx(gain_db, rel=1e-4)
    assert value["g_re_db"] == pytest.approx(gain_db, rel=1e-4)
    assert value["g_mag"] == pytest.approx(1 / math.sqrt(2), rel=1e-5)
    for name in ("f_db_mag", "f_db"):
        assert data["measurements"][name].get("at") == pytest.approx(1000.0, rel=1e-5)


def _lint_refusals(case_id: str) -> list[tuple[str, str]]:
    """The (rule, subject) of each blocking lint finding on a recorded input deck."""
    deck = INPUTS / f"{case_id}.cir"
    findings = lint_deck(read_spice_text(deck), deck, "ltspice", "LTspice")
    return [(f["rule_id"], f["subject"]) for f in findings if f["severity"] == "error"]


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("name", ["e", "k", "pi", "q"])
def test_a_measurement_named_for_a_constant(build: str, name: str):
    """The constants of the expression evaluator cannot name a .meas. LTspice 26
    refuses the deck and runs nothing; XVII names the constant and takes the
    other measurement. The directive check and the lint refuse the name
    before either."""
    case_id = f"log/meas_name_{name}"
    card = next(card for card in rec.deck_cards(f"{case_id}.cir") if card.name == name)
    error = validate_directive(card.body, "LTspice")
    assert error is not None
    assert error.rule_name == "meas_reserved_name"
    assert _lint_refusals(case_id) == [("meas-name-ltspice", name)]
    log = rec.recorded(build, f"{case_id}.log")
    diagnostics = extract_log_diagnostics(log)
    if rec.generation(build) == "xvii":
        assert diagnostics["errors"] == [f'Error: "{name}" is a reserved constant name.']
        assert set(parse_measurements(log)["measurements"]) == {"after"}
    else:
        assert rec.entry(build, case_id)["exit_code"] == 1
        (failed,) = diagnostics["meas_errors"]
        assert "Expected a name that is not a reserved name here." in failed["raw_block"]
        # The relayed failure carries the directive check's fix.
        assert failed["suggestion"] == error.suggestion


@pytest.mark.parametrize("build", rec.BUILDS)
def test_names_that_look_reserved_and_are_not(build: str):
    cards = [card for card in rec.deck_cards("log/meas_name_other.cir") if card.kind == "meas"]
    for card in cards:
        assert validate_directive(card.body, "LTspice") is None, card.body
    assert _lint_refusals("log/meas_name_other") == []
    assert set(first_values(build, "log/meas_name_other")) == {card.name for card in cards}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_fourier_block_is_read_with_its_harmonics_and_distortion(build: str, tmp_path: Path):
    """LTspice 26 prints the partial and the total distortion on a line each.
    XVII prints one line, ``Total Harmonic Distortion: 13.60%(13.61%)``, whose
    first figure is read."""
    fourier = rec.decode_log(build, "log/fourier", tmp_path).value("fourier")
    by_signal = {block["signal"].lower(): block for block in fourier}
    assert set(by_signal) == {"v(out)", "v(in)"}
    clipped, clean = by_signal["v(out)"], by_signal["v(in)"]
    assert clipped["fundamental_frequency"] == 1000.0
    assert clipped["thd"] == pytest.approx(13.6, abs=0.05)
    assert clean["thd"] == pytest.approx(0.0, abs=0.1)
    assert [h["number"] for h in clipped["harmonics"]] == list(range(1, 10))
    assert [h["number"] for h in clean["harmonics"]] == list(range(1, 6))
    assert clean["harmonics"][0]["magnitude"] == pytest.approx(1.0, abs=1e-3)
    if rec.generation(build) == "xvii":
        assert clipped["phd"] is None
    else:
        assert clipped["phd"] == pytest.approx(13.61, abs=0.01)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_number_after_a_fourier_frequency_is_the_harmonic_count(build: str, tmp_path: Path):
    """The deck has ``.four 1k V(out)`` and ``.four 1k 5 V(in)`` on a run five
    periods long. The 5 makes V(in)'s table five harmonics where V(out)'s has
    the default nine, and leaves both on one period: read as a period count it
    would have printed ``N-Period=5`` beside nine harmonics. No deck here gives
    a second number, so the period count's place is not recorded."""
    fourier = rec.decode_log(build, "log/fourier", tmp_path).value("fourier")
    counts = {block["signal"].lower(): len(block["harmonics"]) for block in fourier}
    assert counts == {"v(out)": 9, "v(in)": 5}
    # The decoder does not keep the period count, so it is read off the log.
    text = read_spice_text(rec.recorded(build, "log/fourier.log"))
    assert re.findall(r"N-Period=(\d+)", text) == ["1", "1"]


def _fourier_phases(build: str, signal: str, scratch: Path) -> dict[int, tuple[float, float]]:
    """``{harmonic: (magnitude, phase in degrees)}`` of one recorded block."""
    fourier = rec.decode_log(build, "log/fourier", scratch).value("fourier")
    (block,) = [block for block in fourier if block["signal"].lower() == signal]
    return {h["number"]: (h["magnitude"], h["phase"]) for h in block["harmonics"]}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_fourier_phase_is_read_in_the_builds_own_convention(build: str, tmp_path: Path):
    """``V(in)`` is ``SINE(0 1 1k)``, sin(2*pi*1k*t) at zero phase, and the two
    builds report its fundamental at different phases: XVII at 0 degrees, the
    phase of a sine, and LTspice 26 at 90. The server passes each through as
    printed, so a ``.four`` phase means what the build that wrote it means; the
    ``tone`` recipe states its own reference instead (guide section 'signals')."""
    (_, phase) = _fourier_phases(build, "v(in)", tmp_path)[1]
    expected = 0.0 if rec.generation(build) == "xvii" else 90.0
    assert phase == pytest.approx(expected, abs=0.05)


def test_no_constant_offset_turns_one_builds_fourier_phase_into_the_others(tmp_path: Path):
    """On the clipped sine every harmonic strong enough to read keeps
    ``phase(26) = 90 - phase(XVII)`` (mod 360), while adding 90 degrees to
    XVII's phase leaves every even harmonic half a turn out. So a ``.four``
    phase cannot be carried from one build to the other by an offset. The
    input's symmetry makes a sign flip and a half-period shift of the time
    origin fit equally well, so this pins the relation, not which of the two
    the builds do."""
    builds = {rec.generation(build): build for build in rec.BUILDS}
    if set(builds) != {"current", "xvii"}:
        pytest.skip("needs a recording from LTspice 26 and from XVII")
    current = _fourier_phases(builds["current"], "v(out)", tmp_path / "current")
    xvii = _fourier_phases(builds["xvii"], "v(out)", tmp_path / "xvii")
    strong = [n for n, (magnitude, _) in xvii.items() if magnitude > 5e-3]
    assert {2, 4, 6} <= set(strong)

    def wrapped(degrees: float) -> float:
        return (degrees + 180.0) % 360.0 - 180.0

    for n in strong:
        assert abs(wrapped(current[n][1] - (90.0 - xvii[n][1]))) < 2.0, n
        offset_miss = abs(wrapped(current[n][1] - (xvii[n][1] + 90.0)))
        assert abs(offset_miss - (180.0 if n % 2 == 0 else 0.0)) < 2.0, n


@pytest.mark.parametrize("build", rec.BUILDS)
class TestDeviceOperatingPoints:
    """The block of semiconductor operating points in an ``.op`` log."""

    def test_which_deck_gets_the_block(self, build: str):
        """LTspice 26 prints it only under ``.options logopinfo``. XVII prints
        it for every ``.op`` and does not know the option at all."""

        def has_block(case_id: str) -> bool:
            text = read_spice_text(rec.recorded(build, f"{case_id}.log"))
            return "Semiconductor Device Operating Points:" in text

        if rec.generation(build) == "xvii":
            assert has_block("log/device_op_off")
            assert rec.entry(build, "log/device_op")["exit_code"] == 1
            text = read_spice_text(rec.recorded(build, "log/device_op.log"))
            assert 'unrecognized option: "logopinfo"' in text
        else:
            assert has_block("log/device_op")
            assert not has_block("log/device_op_off")
        # Never for a transient, option or not.
        assert not has_block("log/device_op_tran")

    def test_the_option_is_added_only_for_a_build_that_knows_it(self, build: str, tmp_path: Path):
        """The server adds ``.options logopinfo`` to an ``.op`` deck so that the
        block is printed. On XVII that turns a deck that runs into one that
        does not, and the block is printed without it."""
        from ltspice_mcp.lib.runner_base import inject_logopinfo

        deck = tmp_path / "deck.cir"
        deck.write_bytes((INPUTS / "raw/op.cir").read_bytes())
        run = inject_logopinfo(deck, rec.launcher(build), "job")
        if rec.generation(build) == "xvii":
            assert run == deck
        else:
            assert run != deck
            assert b".options logopinfo\n.end" in run.read_bytes()

    def test_the_block_is_read_for_every_device(self, build: str, tmp_path: Path):
        case_id = _device_op_case(build)
        points = rec.decode_log(build, case_id, tmp_path).value("device_op")
        assert points == read_device_op_points(rec.recorded(build, f"{case_id}.log"))
        assert points["@d1[id]"] == pytest.approx(2.32e-3)
        assert points["@q1[gm]"] == pytest.approx(1.15e-2)
        assert points["@m1[gm]"] == pytest.approx(5.86e-4)
        assert points["@m1[vth]"] == pytest.approx(0.7)
        # The MOSFET inside X1: LTspice 26 names it by its path, XVII by its
        # element letter, X1 without its X and M1 without its letter.
        inner = "@m:1:1[gm]" if rec.generation(build) == "xvii" else "@x1:m1[gm]"
        assert points[inner] == pytest.approx(8.64e-4)

    def test_the_api_reads_the_block_by_device(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """``api.device_op_points`` is the same table, by device and parameter,
        a device inside a subcircuit by its path."""
        case_id = _device_op_case(build)
        log = work_dir / "device_op.log"
        log.write_bytes(rec.recorded(build, f"{case_id}.log").read_bytes())

        points = SyncApi(state_no_sim).device_op_points(log)

        assert points["m1"]["gm"] == pytest.approx(5.86e-4)
        assert points["q1"]["gm"] == pytest.approx(1.15e-2)
        assert points["d1"]["id"] == pytest.approx(2.32e-3)
        assert points["x1.m1"]["gm"] == pytest.approx(8.64e-4)
        # Every value of the table, and nothing else.
        flat = read_device_op_points(log)
        assert sum(len(params) for params in points.values()) == len(flat)

    def test_the_table_prints_three_significant_digits_whatever_numdgt_says(self, build: str):
        for case_id in (_device_op_case(build), _device_op_case(build, numdgt=True)):
            points = read_device_op_points(rec.recorded(build, f"{case_id}.log"))
            assert len(points) > 20, case_id
            assert all(value == float(f"{value:.2e}") for value in points.values()), case_id

    def test_save_does_not_store_a_device_parameter_in_the_raw(self, build: str):
        """LTspice 26 refuses ``@m1[gm]`` in ``.save`` and writes no raw; XVII
        runs and stores only the node it asked for beside them."""
        if rec.generation(build) == "xvii":
            assert declared_names(build, "raw/op_save_device") == ["V(d)"]
        else:
            log = read_spice_text(rec.recorded(build, "raw/op_save_device.log"))
            assert "syntax error" in log
            assert not rec.has(build, "raw/op_save_device.raw")

    async def test_analyze_results_says_the_device_values_have_three_digits(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """Once, for the bias point and for a value read by its device name."""
        raw = rec.stage_run(build, _device_op_case(build, numdgt=True), work_dir)
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [
                    {"key": "op", "metric": "operating_point"},
                    {"key": "gm", "metric": "value", "expr": "m1.gm"},
                ],
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None
        assert "failures" not in data
        (gm,) = data["results"]["gm"]["values"]
        assert gm["value"]["value"] == pytest.approx(5.86e-4)
        (observation,) = [
            o for o in data["observations"] if o["code"] == "device_op_log_precision"
        ]
        assert observation["evidence"]["significant_digits"] == 3
        assert observation["evidence"]["runs"] == ["dut"]


def _raw_variables(build: str, case_id: str) -> list[str]:
    (plot,) = preflight_raw(rec.recorded(build, f"{case_id}.raw"), limits=rec.RAW_LIMITS).plots
    return [variable.name for variable in plot.variables]


#: The devices inside the subcircuits of ``*/subckt_names*``: Mdrv and Rd in
#: each stage, Mtail and Rin in the inner cell each stage holds.
_NESTED_MOSFETS = ["xa.mdrv", "xa.xin.mtail", "xb.mdrv", "xb.xin.mtail"]


#: The recorded decks that .save a current and a node inside subcircuits, by
#: whether they spell each instance with its X.
_SAVE_SPELLINGS = {True: "raw/save_subckt_names", False: "raw/save_subckt_names_no_x"}


@pytest.mark.parametrize("build", rec.BUILDS)
class TestSaveInsideSubcircuits:
    """Each build's ``.save`` takes a name inside a subcircuit only in the
    spelling its raw names it: LTspice 26 with each instance's X, XVII
    without. The other spelling stores nothing on LTspice 26 and makes XVII
    save everything but what was asked."""

    def _stored(self, build: str, with_x: bool) -> list[str]:
        """The traces the run stored beside its time axis."""
        return [name for name in declared_names(build, _SAVE_SPELLINGS[with_x]) if name != "time"]

    def test_each_build_stores_what_its_own_spelling_names(self, build: str):
        xvii = rec.generation(build) == "xvii"
        own = self._stored(build, with_x=not xvii)
        expected = (
            ["V(a:in:mid)", "I(a:in:Rin)", "I(a:Rd)"]
            if xvii
            else ["V(xa:xin:mid)", "I(xa:Rd)", "I(xa:xin:Rin)"]
        )
        assert sorted(own) == sorted(expected)
        other = self._stored(build, with_x=xvii)
        if xvii:
            log = read_spice_text(rec.recorded(build, f"{_SAVE_SPELLINGS[True]}.log"))
            assert "Invalid .save command.  Just saving everything..." in log
            assert not set(other) & set(expected)
        else:
            assert other == []

    def test_the_hierarchy_saves_in_the_builds_own_spelling(self, build: str):
        """inspect(kind="hierarchy") names each current and node as the build
        that will run it stores it."""
        xvii = rec.generation(build) == "xvii"
        deck = INPUTS / f"{_SAVE_SPELLINGS[True]}.cir"
        program = f"C:/install/{rec.manifest(build)['executable']['name']}"
        profile = SemanticProfile.of(Producer("ltspice", None, program), None)
        hierarchy = load_hierarchy(str(deck), None, profile)
        rows = {"/".join(row.instance).casefold(): row for row in hierarchy.instances}
        stored = {name.casefold() for name in self._stored(build, with_x=not xvii)}
        for path in ("xa/xin/rin", "xa/rd"):
            save = rows[path].save
            assert save is not None and save.startswith(".save ")
            assert save.removeprefix(".save ").casefold() in stored, save
        (mid,) = {
            node.voltage_trace
            for row in hierarchy.instances
            for node in row.nodes
            if node.voltage_trace is not None and node.voltage_trace.casefold().endswith(":mid)")
        }
        assert mid.casefold() in stored


@pytest.mark.parametrize("build", rec.BUILDS)
class TestSubcircuitDeviceNames:
    """A device inside a subcircuit has one name in the device table and
    another in the raw, and each build spells both its own way."""

    def _table_case(self, build: str, *, saved: bool = False) -> str:
        # XVII refuses .options logopinfo and prints the table without it.
        off = "_off" if rec.generation(build) == "xvii" else ""
        return f"log/subckt_names{off}" + ("_saved" if saved else "")

    def test_the_table_names_each_device_by_its_path(self, build: str):
        """LTspice 26 writes the instance path and the device's own name;
        XVII the device's letter, each instance's name without its X, and the
        device's name without its letter."""
        points = read_device_op_points(rec.recorded(build, f"{self._table_case(build)}.log"))
        names = sorted({parsed[0] for key in points if (parsed := parse_device_param(key))})
        if rec.generation(build) == "xvii":
            assert names == ["m:a:drv", "m:a:in:tail", "m:b:drv", "m:b:in:tail"]
        else:
            assert names == ["xa:mdrv", "xa:xin:mtail", "xb:mdrv", "xb:xin:mtail"]
        xvii = rec.generation(build) == "xvii"
        paths = sorted(path_text(table_device_path(n, xvii=xvii)) for n in names)
        assert paths == _NESTED_MOSFETS

    def test_the_api_keys_each_device_by_its_path_on_either_build(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The two builds' tables name the same devices differently; the API's
        keys are their paths, which agree."""
        log = work_dir / "subckt_names.log"
        log.write_bytes(rec.recorded(build, f"{self._table_case(build)}.log").read_bytes())

        points = SyncApi(state_no_sim).device_op_points(log)

        assert sorted(points) == _NESTED_MOSFETS
        assert all("gm" in params for params in points.values())

    def test_the_raw_holds_a_subcircuits_insides_only_when_the_setting_asks(self, build: str):
        """By default both builds store a subcircuit instance's port currents
        and nothing from inside it, stepped or not. With the settings that save
        subcircuit node voltages and device currents, the raw names each
        device by its path: LTspice 26 with each instance's X, XVII without."""
        for case_id in ("raw/subckt_names_tran", "raw/subckt_names_step"):
            inside = [n for n in _raw_variables(build, case_id) if ":" in n]
            assert inside and all(n.startswith("Ix(") for n in inside), case_id
        assert _raw_variables(build, "raw/subckt_names_step") == _raw_variables(
            build, "raw/subckt_names_tran"
        )
        saved = _raw_variables(build, "raw/subckt_names_tran_saved")
        if rec.generation(build) == "xvii":
            assert {"Id(a:in:Mtail)", "I(a:Rd)", "V(a:in:mid)", "Ix(a:in:P)"} <= set(saved)
        else:
            assert {"Id(xa:xin:Mtail)", "I(xa:Rd)", "V(xa:xin:mid)", "Ix(xa:xin:p)"} <= set(saved)
        xvii = rec.generation(build) == "xvii"
        devices = {
            path_text(path)
            for name in saved
            if name.startswith("Id(") and (path := owner_path(name, xvii=xvii, schematic=False))
        }
        assert sorted(devices) == _NESTED_MOSFETS
        # The only MOSFETs are inside the subcircuits, and they are found there.
        assert metrics.has_active_device({name: 0.0 for name in saved if name.startswith("I")})
        ports = {
            path_text(path)
            for name in saved
            if name.startswith("Ix(") and (path := owner_path(name, xvii=xvii, schematic=False))
        }
        assert ports == {"xa", "xb", "xa.xin", "xb.xin"}

    async def test_a_trace_inside_a_subcircuit_is_read_by_its_path_on_either_build(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """One request reads a node, a device current and a port current inside
        the subcircuits by their paths, though XVII writes each without the
        instances' X (V(a:in:mid)) where LTspice 26 writes V(xa:xin:mid)."""
        raw = rec.stage_run(build, "raw/subckt_names_tran_saved", work_dir)
        names = {"node": "V(xa.xin.mid)", "drain": "Id(xa.xin.mtail)", "port": "Ix(xb.top)"}
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [
                    {"key": key, "metric": "value", "expr": expr, "at": "1u"}
                    for key, expr in names.items()
                ],
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None
        assert "failures" not in data
        read = {key: data["results"][key]["values"][0]["value"] for key in names}
        if rec.generation(build) == "xvii":
            assert [v["signal"] for v in read.values()] == [
                "V(a:in:mid)",
                "Id(a:in:Mtail)",
                "Ix(b:TOP)",
            ]
        else:
            assert [v["signal"] for v in read.values()] == [
                "V(xa:xin:mid)",
                "Id(xa:xin:Mtail)",
                "Ix(xb:top)",
            ]
        # The drain current of the inner MOSFET, as the device table prints it.
        assert read["drain"]["value"] == pytest.approx(8.21e-6, rel=5e-3)

    async def test_a_bias_point_value_inside_a_subcircuit_is_read_by_its_path(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The value recipe reads an operating point's node by its path through
        the same lookup as any trace."""
        raw = rec.stage_run(build, self._table_case(build, saved=True), work_dir)
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [{"key": "mid", "metric": "value", "expr": "V(xa.xin.mid)"}],
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None
        assert "failures" not in data
        (value,) = data["results"]["mid"]["values"]
        expected = "V(a:in:mid)" if rec.generation(build) == "xvii" else "V(xa:xin:mid)"
        assert value["value"]["signal"] == expected

    async def test_the_bias_point_maps_each_devices_names_and_reads_it_by_path(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        raw = rec.stage_run(build, self._table_case(build, saved=True), work_dir)
        request = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [
                    {"key": "all", "metric": "operating_point"},
                    {"key": "tail", "metric": "operating_point", "device": "xa.xin.mtail"},
                    {"key": "gm", "metric": "value", "expr": "xa.xin.mtail.gm"},
                ],
            }
        )
        data = (await handle_analyze_results(request, state_no_sim)).structured_content
        assert data is not None
        assert "failures" not in data
        (bias,) = data["results"]["all"]["values"]
        names = bias["value"]["device_names"]
        # The resistors beside them have currents in the raw and no table entry.
        resistors = ["xa.rd", "xa.xin.rin", "xb.rd", "xb.xin.rin"]
        assert sorted(names) == sorted([*_NESTED_MOSFETS, *resistors])
        assert all(names[r]["op_table"] is None and names[r]["raw"] for r in resistors)
        if rec.generation(build) == "xvii":
            assert names["xa.xin.mtail"] == {"op_table": "m:a:in:tail", "raw": "a:in:Mtail"}
        else:
            assert names["xa.xin.mtail"] == {"op_table": "xa:xin:mtail", "raw": "xa:xin:Mtail"}
        (tail,) = data["results"]["tail"]["values"]
        value = tail["value"]
        table = names["xa.xin.mtail"]["op_table"]
        assert value["device_op_points"][f"@{table}[gm]"] == pytest.approx(9.06e-5)
        (current,) = [v for k, v in value["currents"].items() if k.startswith("Id(")]
        assert current == pytest.approx(8.21e-6, rel=5e-3)
        assert value["device_names"] == {"xa.xin.mtail": names["xa.xin.mtail"]}
        # The value recipe reads the same parameter by the device's path.
        (gm,) = data["results"]["gm"]["values"]
        assert gm["value"]["value"] == pytest.approx(9.06e-5)
        assert gm["value"]["signal"] == f"@{table}[gm]"


def _device_op_case(build: str, *, numdgt: bool = False) -> str:
    """The recording whose log holds the device table, with ``.options
    numdgt=7`` or without: XVII prints it without ``.options logopinfo`` and
    refuses the option."""
    variant = "_numdgt" if numdgt else ""
    return f"log/device_op{variant}" + ("_off" if rec.generation(build) == "xvii" else "")


@pytest.mark.parametrize("build", rec.BUILDS)
class TestOperatingPointSolves:
    def test_one_solve_is_counted_per_operating_point(self, build: str):
        """XVII says "Direct Newton iteration for .op point succeeded.", 26
        "Direct Newton iteration succeeded in finding operating point." A
        stepped operating point prints it once a step on 26 and once in all
        on XVII."""
        assert count_op_iterations(rec.recorded(build, "raw/op.log")) == 1
        stepped = 1 if rec.generation(build) == "xvii" else 3
        assert count_op_iterations(rec.recorded(build, "raw/step_op.log")) == stepped

    def test_a_point_found_by_stepping_is_not_an_error(self, build: str):
        log = rec.recorded(build, "log/op_stepping.log")
        text = read_spice_text(log)
        assert "Gmin stepping succeeded in finding the operating point." in text
        assert rec.entry(build, "log/op_stepping")["exit_code"] == 0
        errors = extract_log_diagnostics(log)["errors"]
        assert not [line for line in errors if "stepping" in line.lower()]

    def test_a_time_step_that_collapses_is_a_convergence_failure(self, build: str):
        errors = extract_log_diagnostics(rec.recorded(build, "log/err_timestep.log"))["errors"]
        assert classify_failure_code(errors)[0] == "convergence_failed"
        assert any(
            "time step too small" in line.lower() or "iteration limit" in line.lower()
            for line in errors
        )


#: What each failed deck is classified as, and the name the failure is about.
FAILURES = {
    "log/err_missing_include": ("missing_include", {"missing_includes": ["nosuchfile.lib"]}),
    "log/err_missing_lib": ("missing_include", {"missing_includes": ["nosuchfile.lib"]}),
    "log/err_unknown_model": ("missing_model", {"missing_refs": ["nosuchmodel"]}),
    "log/err_unknown_subckt": ("missing_model", {"missing_refs": ["nosuchsub"]}),
    "log/err_source_loop": ("singular_matrix", None),
    "log/err_inductor_loop": ("singular_matrix", None),
    "log/err_timestep": ("convergence_failed", None),
}


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(list(FAILURES))))
def test_a_failed_run_is_classified_by_its_cause(build: str, case_id: str):
    """The two builds word every one of these differently."""
    assert rec.entry(build, case_id)["exit_code"] == 1
    errors = extract_log_diagnostics(rec.recorded(build, f"{case_id}.log"))["errors"]
    assert errors
    assert classify_failure_code(errors) == FAILURES[case_id]


#: Runs both builds refused before they began: the log has no "Circuit:"
#: line, and gives the reason as a parse or fatal error.
REFUSED_BEFORE_THE_RUN = ["log/err_missing_include", "log/err_missing_lib", "deck/lib_section"]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(REFUSED_BEFORE_THE_RUN)))
def test_a_run_refused_before_it_began_reports_why_not_a_parse_failure(
    build: str, case_id: str, tmp_path: Path
):
    """Such a log holds no measurement or Fourier block, so both are absent
    and the diagnostics carry the reason. spicelib's complaint that the log
    lacks its header is not an answer to give the caller."""
    assert "Circuit:" not in read_spice_text(rec.recorded(build, f"{case_id}.log"))
    logs = rec.decode_log(build, case_id, tmp_path)
    for name in ("measurements", "fourier"):
        assert logs.section(name)["status"] == "absent", name
    assert logs.value("diagnostics")["errors"]


#: Decks LTspice refuses whose log gives the reason on a line of its own, with
#: no "Error" in front on LTspice 26 and "Fatal Error:" in front on XVII.
REASON_ON_A_BARE_LINE = {
    "log/err_no_analysis": "No analysis specified.",
    "deck/ac_and_tran": "More than one analysis specified.",
    "log/err_zero_resistance": "R1: Resistance must not be zero.",
}


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(list(REASON_ON_A_BARE_LINE))))
def test_a_refusal_ltspice_26_states_on_a_bare_line(build: str, case_id: str):
    """Each build's line is extracted as the run's error, so the caller gets
    the reason rather than only the log excerpt that holds it."""
    errors = extract_log_diagnostics(rec.recorded(build, f"{case_id}.log"))["errors"]
    (error,) = errors
    if rec.generation(build) == "xvii":
        assert error.startswith("Fatal Error:")
    else:
        assert error == REASON_ON_A_BARE_LINE[case_id]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_analyses_ltspice_does_not_have_are_refused(build: str):
    """``.sens``, ``.pz`` and ``.disto`` exist in ngspice, whose printed tables
    the server reads. LTspice runs none of them."""
    for case_id in ("log/sens", "log/pz", "log/disto"):
        assert rec.entry(build, case_id)["exit_code"] == 1
        assert extract_log_diagnostics(rec.recorded(build, f"{case_id}.log"))["errors"], case_id


# --------------------------------------------------------------------------
# Frequency response analysis
# --------------------------------------------------------------------------

#: The result LTspice 26 prints at the end of a frequency response analysis's log.
_FRA_RESULT = re.compile(r"F\(0dB\) = ([0-9.]+) kHz, Phase Margin = ([0-9.]+) degrees")


def _fra_results(work_dir: Path, state: SessionState, run: str = "fra") -> services.AnalysisSource:
    raw = work_dir / f"{run}.fra_1.raw"
    raw.write_bytes(rec.recorded("ltspice26", f"raw/{run}.fra_1.raw").read_bytes())
    return services.source_for_raw_path(raw, state)


async def test_an_fra_results_file_reads_as_complex_values_over_frequency(
    state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26 writes a frequency response analysis's results beside the
    transient raw, in the AC layout; the server refused to read it."""
    source = _fra_results(work_dir, state_no_sim)
    raw = await services.load_raw(source, state_no_sim)
    assert raw.descriptor.analysis == "fra"
    assert raw.descriptor.axis is not None and raw.descriptor.axis.quantity == "frequency"
    assert raw.get_trace_names() == ["frequency", "gain_1", "V(stimulus_1)"]
    assert np.iscomplexobj(raw.get_wave("gain_1"))
    # The four frequencies the deck asks for, an octave apart, ascending.
    assert list(np.real(raw.get_axis())) == [4e3, 8e3, 16e3, 32e3]


async def test_the_stability_recipe_on_the_negated_fra_gain_gives_ltspices_margin(
    state_no_sim: SessionState, work_dir: Path
):
    """LTspice prints the crossover and phase margin it reads off ``gain_1``.
    ``gain_1`` is the negative of the loop gain as the stability recipe takes it
    (its phase at crossover is LTspice's phase margin), so the recipe on
    ``-gain_1`` says what LTspice said."""
    said = _FRA_RESULT.search(read_spice_text(rec.recorded("ltspice26", "raw/fra.log")))
    assert said is not None
    crossover_khz, margin_deg = (float(value) for value in said.groups())
    source = _fra_results(work_dir, state_no_sim)
    result = await metrics.stability(
        source, StabilityRecipe(key="loop", metric="stability", signal="-gain_1"), 0, state_no_sim
    )
    (margin,) = result["phase_margins"]
    assert margin["frequency_hz"] == pytest.approx(crossover_khz * 1e3, rel=0.01)
    assert margin["margin_deg"] == pytest.approx(margin_deg, abs=0.5)


async def test_swapping_the_fra_analyzers_nodes_turns_its_gain_into_the_reciprocal(
    state_no_sim: SessionState, work_dir: Path
):
    """raw/fra_reversed is raw/fra with the analyzer's two nodes swapped
    (``@1 b a``). LTspice 26 records its ``gain_1`` as the reciprocal of
    raw/fra's at every frequency: ``gain_N`` is the voltage at the analyzer's
    first node over the one at its second."""
    forward = await services.load_raw(_fra_results(work_dir, state_no_sim), state_no_sim)
    reversed_ = await services.load_raw(
        _fra_results(work_dir, state_no_sim, "fra_reversed"), state_no_sim
    )
    assert list(np.real(reversed_.get_axis())) == list(np.real(forward.get_axis()))
    product = forward.get_wave("gain_1") * reversed_.get_wave("gain_1")
    assert np.allclose(product, 1.0, rtol=1e-3)


async def test_the_stability_recipe_on_a_reversed_fra_analyzer_reads_the_negative_reciprocal(
    state_no_sim: SessionState, work_dir: Path
):
    """Facing the other way, ``-1/gain_1`` is the loop gain: the recipe on it
    gives the crossover and phase margin LTspice printed for raw/fra. LTspice's
    own log for the reversed analyzer prints both as inf."""
    said = _FRA_RESULT.search(read_spice_text(rec.recorded("ltspice26", "raw/fra.log")))
    assert said is not None
    crossover_khz, margin_deg = (float(value) for value in said.groups())
    reversed_log = read_spice_text(rec.recorded("ltspice26", "raw/fra_reversed.log"))
    assert "F(0dB) = inf Megahertz, Phase Margin = inf degrees" in reversed_log
    source = _fra_results(work_dir, state_no_sim, "fra_reversed")
    result = await metrics.stability(
        source,
        StabilityRecipe(key="loop", metric="stability", signal="-1/gain_1"),
        0,
        state_no_sim,
    )
    (margin,) = result["phase_margins"]
    assert margin["frequency_hz"] == pytest.approx(crossover_khz * 1e3, rel=0.01)
    assert margin["margin_deg"] == pytest.approx(margin_deg, abs=0.5)


def _fra_job(state: SessionState, work_dir: Path, *, other_raws: list[str]):
    """A job whose one case ran the recorded frequency response analysis."""
    for name in ("fra.raw", "fra.log", "fra.fra_1.raw"):
        (work_dir / name).write_bytes(rec.recorded("ltspice26", f"raw/{name}").read_bytes())
    job = make_experiment_job(state, job_id="exp_fra", raw=work_dir / "fra.raw")
    job.cases[0].other_raws = list(other_raws)
    return job


async def _analyze_fra(state: SessionState, job_id: str) -> dict[str, Any]:
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [{"job_id": job_id, "other_raw": "fra_1", "label": "fra"}],
                "recipes": [{"key": "loop", "metric": "stability", "signal": "-gain_1"}],
            }
        ),
        state,
    )
    assert result.structured_content is not None
    return result.structured_content


async def test_a_jobs_fra_results_are_read_by_job_and_case(
    state_no_sim: SessionState, work_dir: Path
):
    """A frequency response analysis writes its results beside the run's raw,
    and the run row lists them; a job source reads them with other_raw instead
    of the transient, as a raw_path source of the file would."""
    said = _FRA_RESULT.search(read_spice_text(rec.recorded("ltspice26", "raw/fra.log")))
    assert said is not None
    crossover_khz, margin_deg = (float(value) for value in said.groups())
    job = _fra_job(state_no_sim, work_dir, other_raws=["fra_1"])

    data = await _analyze_fra(state_no_sim, job.job_id)

    assert data["coverage"]["runs_analyzed"] == 1
    [row] = data["results"]["loop"]["values"]
    assert row["case_id"] == job.cases[0].case_id
    assert row["value"]["unity_gain_hz"] == pytest.approx(crossover_khz * 1e3, rel=0.01)
    assert row["value"]["phase_margin_worst_deg"] == pytest.approx(margin_deg, abs=0.5)


async def test_a_case_that_wrote_no_such_raw_is_missing_not_misread(
    state_no_sim: SessionState, work_dir: Path
):
    job = _fra_job(state_no_sim, work_dir, other_raws=[])

    data = await _analyze_fra(state_no_sim, job.job_id)

    assert data["coverage"]["runs_analyzed"] == 0
    [missing] = data["coverage"]["missing_cases"]["items"]
    assert missing["code"] == "other_raw_not_written"
    assert missing["case_id"] == job.cases[0].case_id


_INSPECT_FRA = {"kind": "results", "view": "signals", "other_raw": "fra_1"}


async def test_plot_and_inspect_read_a_jobs_fra_results_by_job_and_case(
    state_no_sim: SessionState, work_dir: Path
):
    """plot_waveform and inspect's results read a case's other raw by job and
    case, as analyze_results does."""
    job = _fra_job(state_no_sim, work_dir, other_raws=["fra_1"])

    plot = await analysis.handle_plot_waveform(
        analysis.PlotWaveformInput(
            job_id=job.job_id, other_raw="fra_1", signals=["gain_1"], open=False
        ),
        state_no_sim,
    )
    listed = await inspect_one(state_no_sim, {**_INSPECT_FRA, "job_id": job.job_id})

    assert plot.structured_content is not None
    assert plot.structured_content["analysis_type"] == "fra"
    assert plot.structured_content["signals"] == ["gain_1"]
    assert [row["name"] for row in listed["signals"]] == ["frequency", "gain_1", "V(stimulus_1)"]


async def test_plot_and_inspect_refuse_an_other_raw_the_run_did_not_write(
    state_no_sim: SessionState, work_dir: Path
):
    job = _fra_job(state_no_sim, work_dir, other_raws=["op"])

    with pytest.raises(OtherRawNotWritten, match=r"wrote no fra_1 raw; .* lists \['op'\]"):
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(job_id=job.job_id, other_raw="fra_1", open=False),
            state_no_sim,
        )
    reply = await inspect_tools.handle_inspect(
        inspect_tools.InspectInput.model_validate(
            {"queries": [{**_INSPECT_FRA, "job_id": job.job_id}]}
        ),
        state_no_sim,
    )

    assert reply.structured_content is not None
    [listed] = reply.structured_content["results"]
    assert not listed["ok"]
    assert listed["error"]["code"] == "other_raw_not_written"
    assert "wrote no fra_1 raw" in listed["error"]["message"]


async def test_an_attached_analysis_reads_a_jobs_fra_results(
    state_no_sim: SessionState, work_dir: Path
):
    """run_experiments' attached analyze block takes other_raw too, so a job
    measures its FRA results as its cases finish."""
    said = _FRA_RESULT.search(read_spice_text(rec.recorded("ltspice26", "raw/fra.log")))
    assert said is not None
    crossover_khz = float(said.group(1))
    job = _fra_job(state_no_sim, work_dir, other_raws=["fra_1"])
    job.analysis.request = AttachedAnalysis.model_validate(
        {
            "other_raw": "fra_1",
            "recipes": [{"key": "loop", "metric": "stability", "signal": "-gain_1"}],
        }
    ).model_dump(mode="json", exclude_none=True)

    stored = await attached_analysis_callback(state_no_sim)(job)

    [row] = render_attached_analysis(stored)["results"]["loop"]["values"]
    assert row["value"]["unity_gain_hz"] == pytest.approx(crossover_khz * 1e3, rel=0.01)


def test_the_api_reads_a_jobs_fra_results_by_job_and_case(
    state_no_sim: SessionState, work_dir: Path
):
    job = _fra_job(state_no_sim, work_dir, other_raws=["fra_1"])
    api = SyncApi(state_no_sim)

    raw = api.load_raw(job_id=job.job_id, other_raw="fra_1")

    assert raw.analysis_type == "fra"
    assert raw.source == work_dir / "fra.fra_1.raw"
    assert list(np.real(raw.axis())) == [4e3, 8e3, 16e3, 32e3]
    with pytest.raises(ApiCallError) as refused:
        api.load_raw(job_id=job.job_id, other_raw="op")
    assert refused.value.code == "other_raw_not_written"
    assert isinstance(refused.value.__cause__, OtherRawNotWritten)


async def test_other_raw_reads_only_a_job(state_no_sim: SessionState, work_dir: Path):
    """An other raw is a case's: a path names its file instead."""
    raw = work_dir / "fra.fra_1.raw"
    with pytest.raises(ApiValidationError, match="other_raw chooses within a job"):
        SyncApi(state_no_sim).load_raw(raw, other_raw="fra_1")
    with pytest.raises(ResultError, match="other_raw chooses within a job"):
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), other_raw="fra_1", open=False),
            state_no_sim,
        )
    with pytest.raises(ValidationError, match="other_raw chooses within a job"):
        inspect_tools.ResultsQuery.model_validate(
            {"kind": "results", "path": str(raw), "other_raw": "fra_1"}
        )
    with pytest.raises(ValidationError, match="log views do not select"):
        inspect_tools.ResultsQuery.model_validate(
            {"kind": "results", "view": "measurements", "job_id": "exp_fra", "other_raw": "op"}
        )


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_every_reader_of_a_path_refuses_a_run_index_beside_it(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """A path names one results file, and ``run_index`` chooses a run of a
    job. ``plot_waveform`` plotted the file and said nothing of a
    ``run_index: 3`` sent beside it, where ``inspect`` and the Python API's
    ``load_raw`` refused it. All three now refuse it, in the same words."""
    raw = rec.stage_run(build, "raw/tran", work_dir)
    refusals: dict[str, str] = {}

    with pytest.raises(ApiValidationError) as api_error:
        SyncApi(state_no_sim).load_raw(raw, run_index=3)
    refusals["load_raw"] = str(api_error.value)

    with pytest.raises(ResultError) as plot_error:
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), run_index=3, open=False), state_no_sim
        )
    refusals["plot_waveform"] = str(plot_error.value)

    reply = await inspect_tools.handle_inspect(
        inspect_tools.InspectInput.model_validate(
            {"queries": [{"kind": "results", "path": str(raw), "run_index": 3}]}
        ),
        state_no_sim,
    )
    assert reply.structured_content is not None
    [item] = reply.structured_content["results"]
    assert not item["ok"], item
    refusals["inspect"] = item["error"]["message"]

    said = refusals["load_raw"]
    assert "run_index" in said and "job_id" in said, said
    assert refusals["plot_waveform"] == said
    assert said in refusals["inspect"], refusals
    # The file is still plotted by its path alone.
    alone = await analysis.handle_plot_waveform(
        analysis.PlotWaveformInput(path=str(raw), open=False), state_no_sim
    )
    assert not alone.is_error


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_every_reader_of_a_path_refuses_other_raw_beside_it(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``other_raw`` chooses another raw of a job's case, so beside a path it
    is refused in the same words by every reader that takes one, including
    ``analyze_results``, whose refusal named no fix; and ``plot_waveform``'s
    refusal carries no hint to check the run's state, which does not apply."""
    raw = rec.stage_run(build, "raw/tran", work_dir)
    said = services.run_selectors_beside_path(other_raw="op")
    assert said is not None

    with pytest.raises(ApiValidationError) as api_error:
        SyncApi(state_no_sim).load_raw(raw, other_raw="op")
    assert str(api_error.value) == said

    with pytest.raises(ResultError) as plot_error:
        await analysis.handle_plot_waveform(
            analysis.PlotWaveformInput(path=str(raw), other_raw="op", open=False), state_no_sim
        )
    assert str(plot_error.value) == said
    assert recovery_hint(plot_error.value, state_no_sim.sandbox_guidance) is None

    reply = await inspect_tools.handle_inspect(
        inspect_tools.InspectInput.model_validate(
            {"queries": [{"kind": "results", "path": str(raw), "other_raw": "op"}]}
        ),
        state_no_sim,
    )
    assert reply.structured_content is not None
    [item] = reply.structured_content["results"]
    assert said in item["error"]["message"], item

    with pytest.raises(ValidationError) as analyze_error:
        AnalyzeSourceInput.model_validate({"path": str(raw), "other_raw": "op"})
    assert said in str(analyze_error.value)


@pytest.mark.parametrize("case_id", ["raw/fra", "raw/fra_reversed"])
def test_ltspice_xvii_refuses_a_frequency_response_analysis(case_id: str):
    """The analysis came with LTspice 17.1: XVII 17.0 names the analyzer as a
    device it does not know, whichever way it faces, writes no results, and
    the server reads that as the run's error."""
    assert rec.entry("ltspice17", case_id)["exit_code"] == 1
    log = rec.recorded("ltspice17", f"{case_id}.log")
    errors = extract_log_diagnostics(log)["errors"]
    assert any('Unknown SPICE device type "@"' in error for error in errors)
    assert not rec.recorded("ltspice17", f"{case_id}.fra_1.raw").exists()


class TestCompareRuns:
    """``RawResult.compare``: how far one run's traces are from another's,
    signal by signal, the tolerance left to the caller."""

    def _load(self, state: SessionState, build: str, case_id: str, directory: Path):
        return SyncApi(state).load_raw(path=rec.stage_run(build, case_id, directory / build))

    @pytest.mark.parametrize("build", rec.BUILDS)
    def test_a_compressed_run_is_read_along_its_lines(
        self, build: str, state_no_sim: SessionState, work_dir: Path
    ):
        """XVII keeps 13 points of the 1 mV charge, LTspice 26 every one.
        Compared at the uncompressed run's points, the compressed run is read
        along the lines between its own, which cut the curve by 1.5% of its
        peak on XVII; LTspice 26's two runs are the same."""
        full = self._load(state_no_sim, build, "raw/compress_1mv_off", work_dir)
        compressed = self._load(state_no_sim, build, "raw/compress_1mv", work_dir)

        found = full.compare(compressed, signals=["v(OUT)"])

        assert list(found["signals"]) == ["V(out)"]
        assert found["span"] == [0.0, pytest.approx(5e-3)]
        assert found["points"] == full.axis().size
        row = found["signals"]["V(out)"]
        if rec.generation(build) == "xvii":
            assert row["max_rel"] == pytest.approx(0.015, abs=0.002)
            assert 0 < row["at"] < 1e-3
            assert row["value"] - row["other"] == pytest.approx(row["max_abs"])
        else:
            assert row["max_abs"] == 0.0

    @pytest.mark.parametrize("case_id", ["raw/op", "raw/ac", "raw/tran"])
    def test_the_two_builds_runs_of_one_deck_compare_signal_by_signal(
        self, case_id: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The two builds name every signal alike here, and agree to the last
        bit on the operating point, to rounding on the complex AC response,
        and on the transient where XVII's compressed run stored its points."""
        current, xvii = (
            self._load(state_no_sim, build, case_id, work_dir)
            for build in ("ltspice26", "ltspice17")
        )

        found = current.compare(xvii)

        assert (found["only_here"], found["only_there"]) == ([], [])
        assert {"V(in)", "V(out)", "I(R1)", "I(V1)"} <= set(found["signals"])
        assert {"time", "frequency"}.isdisjoint(found["signals"])
        rows = found["signals"].values()
        if case_id == "raw/op":
            assert found["span"] is None and found["points"] == 1
            assert all(row["max_abs"] == 0.0 and row["at"] is None for row in rows)
        elif case_id == "raw/ac":
            assert isinstance(found["signals"]["V(out)"]["value"], complex)
            assert all(row["max_rel"] < 1e-12 for row in rows if row["max_rel"] is not None)
        else:
            assert found["signals"]["V(out)"]["max_rel"] > 1e-3

    def test_signals_inside_subcircuits_pair_across_the_builds(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """LTspice 26 writes V(xa:xin:mid) where XVII writes V(a:in:mid): the
        same node, compared as one. A signal asked for by its path is found in
        each as trace() finds it. Currents only one build stored are listed as
        such."""
        current, xvii = (
            self._load(state_no_sim, build, "raw/subckt_names_tran_saved", work_dir)
            for build in ("ltspice26", "ltspice17")
        )

        found = current.compare(xvii)
        asked = current.compare(xvii, signals=["V(xa.xin.mid)", "Ix(xb.top)"])

        for name in ("V(xa:xin:mid)", "Id(xa:xin:Mtail)", "I(xb:xin:Rin)", "Ix(xa:top)"):
            assert found["signals"][name]["max_rel"] < 1e-3, name
        assert "Is(xa:xin:Mtail)" in found["only_here"]
        assert found["only_there"] == []
        assert list(asked["signals"]) == ["V(xa:xin:mid)", "Ix(xb:top)"]

    def test_a_stepped_run_is_compared_step_for_step(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Steps pair by their parameters; one that names none is refused
        until the step to compare with is given."""
        build = rec.BUILDS[0]
        stepped = self._load(state_no_sim, build, "raw/step_tran", work_dir)
        plain = self._load(state_no_sim, build, "raw/tran", work_dir)
        last = stepped.step_count - 1

        same = stepped.compare(stepped, step=last)
        across = stepped.compare(stepped, step=last, other_step=0)

        assert all(row["max_abs"] == 0.0 for row in same["signals"].values())
        assert across["signals"]["V(out)"]["max_abs"] > 0
        with pytest.raises(ApiCallError, match="pass other_step") as refused:
            plain.compare(stepped)
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)
        assert plain.compare(stepped, other_step=0)["signals"]
        with pytest.raises(
            ApiCallError, match="Not a signal of both results: V\\(nowhere\\)"
        ) as refused:
            plain.compare(stepped, other_step=0, signals=["V(nowhere)"])
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)


# --------------------------------------------------------------------------
# Questions the code answered without a recording
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", ["log/meas_deriv_when", "log/meas_deriv_when_step"])
def test_a_deriv_when_prints_the_derivative_and_its_point(build: str, case_id: str):
    """RC is 100 us charging to 1 V, so where V(out) crosses 0.5 its slope is
    5000 V/s, at 69 us. LTspice 26 labels the line ``V(out)=``, XVII
    ``D(v(out))=``. Both print the derivative after ``=`` and the point after
    a lowercase ``at``, as they print a DERIV ... AT, alone and in a stepped
    table's ``at`` column: the derivative is the result, with the deck known
    or not."""
    data = cast(dict[str, Any], parse_measurements(rec.recorded(build, f"{case_id}.log")))
    entries = data["measurements"]
    when, at = entries["d_when"], entries["d_at"]
    stepped = case_id.endswith("_step")
    assert when["printed_form"] == at["printed_form"] == ("table_at" if stepped else "line_at")
    assert when["values"][0] == pytest.approx(5000, rel=0.06)
    point = when["at"][0] if stepped else when["at"]
    assert point == pytest.approx(100e-6 * math.log(2), rel=0.01)
    producer = Producer("ltspice", rec.manifest(build)["reported_build"], None)
    reads: list[dict[str, Any]] = [
        answered(build, data, INPUTS / f"{case_id}.cir")["measurements"],
        cast(Any, answered_measurements(cast(Any, data), producer))["measurements"],
        cast(Any, answered_measurements(cast(Any, data), Producer(None, None, None)))[
            "measurements"
        ],
    ]
    for read in reads:
        assert read["d_at"]["answer"] == "value"
        assert read["d_when"]["answer"] == "value"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_stepped_when_table_never_prints_a_level_beside_a_point(build: str):
    """RISE, FALL, CROSS=LAST, TD and a WHEN of an expression each print the
    crossing alone under a heading of ``expr=level``; a FIND ... WHEN prints
    its value beside an ``at`` column. No table has a level column beside an
    ``at`` column."""
    data = cast(
        dict[str, Any], parse_measurements(rec.recorded(build, "log/meas_when_step_forms.log"))
    )
    forms = {name: entry["printed_form"] for name, entry in data["measurements"].items()}
    assert forms == {
        "w_rise": "table_level",
        "w_fall": "table_level",
        "w_last": "table_level",
        "w_td": "table_level",
        "w_expr": "table_level",
        "w_find": "table_at",
    }
    text = read_log_text(rec.recorded(build, "log/meas_when_step_forms.log"))
    headings = re.findall(r"^  step\t(.*)$", text, re.M)
    assert all(not (h.count("\t") and "=" in h.split("\t")[0]) for h in headings), headings


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_step_where_a_when_finds_no_crossing(build: str):
    """LTspice 26 prints ``failed`` in the row of a step where a stepped WHEN
    finds no crossing. XVII prints ``0``, as it would print a crossing at
    0 s, so the log does not tell the two apart: the step's result is not
    established, and no reader gives 0 as the answer. It is not listed as
    failed, which means LTspice printed ``failed``."""
    data = cast(
        dict[str, Any], parse_measurements(rec.recorded(build, "log/meas_when_step_fails.log"))
    )
    first, second = data["measurements"]["w_one"]["values"]
    assert first == pytest.approx(100e-6 * math.log(2), rel=0.01)
    deck = INPUTS / "log/meas_when_step_fails.cir"
    read = answered(build, data, deck)
    entry = read["measurements"]["w_one"]
    assert entry["answer"] == "value"
    if rec.generation(build) == "xvii":
        assert second == 0.0  # what XVII printed
        assert entry["values"] == [first, None]
        assert entry["not_established"]["steps"] == [1]
        assert "XVII" in entry["not_established"]["reason"]
        assert read["failed_measurements"] == []
    else:
        assert second is None
        assert entry["values"] == [first, None]
        assert "not_established" not in entry
        assert read["failed_measurements"] == ["w_one"]
    # A log read with no producer known may be XVII's: its 0 is not taken.
    unknown = cast(Any, answered_measurements(cast(Any, data), Producer(None, None, None)))[
        "measurements"
    ]["w_one"]
    assert unknown["values"] == [first, None]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_measurement_named_with_punctuation(build: str):
    """A measurement named with a dot (both builds) or a dash (XVII; LTspice
    26 refuses the deck with "syntax error"): the log prints the name as
    written and the crossing after AT, and the measurement reads under that
    name, its crossing the result."""
    taken = ["log/meas_name_dot"]
    if rec.generation(build) == "xvii":
        taken.append("log/meas_name_dash")
    else:
        assert rec.entry(build, "log/meas_name_dash")["exit_code"] == 1
        assert "syntax error" in read_log_text(rec.recorded(build, "log/meas_name_dash.log"))
    for case_id in taken:
        text = read_log_text(rec.recorded(build, f"{case_id}.log"))
        (name,) = re.findall(r"^(t[.-]\w+): v\(out\)=0\.5 AT ", text, re.M | re.I)
        data = cast(dict[str, Any], parse_measurements(rec.recorded(build, f"{case_id}.log")))
        entry = data["measurements"][name]
        assert entry["values"] == [0.5]
        assert entry["at"] == pytest.approx(100e-6 * math.log(2), rel=0.01)
        read = answered(build, data, INPUTS / f"{case_id}.cir")
        assert read["measurements"][name]["answer"] == "at"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_temperature_stepped_in_upper_case_reads_as_temp(build: str, tmp_path: Path):
    """``.step TEMP list`` logs ``.step temp=...`` as ``.step temp list``
    does, so the run reads the same steps."""
    upper = rec.decode(build, "raw/step_temp_upper", tmp_path / "upper").raw.descriptor.steps
    lower = rec.decode(build, "raw/step_temp", tmp_path / "lower").raw.descriptor.steps
    assert [dict(s.parameters) for s in upper] == [dict(s.parameters) for s in lower]
    assert [dict(s.parameters) for s in upper] == [{"temp": t} for t in (-40.0, 27.0, 125.0)]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_bsim3_device_table_gives_charge_derivatives_not_capacitances(
    build: str, tmp_path: Path
):
    """LTspice 26 prints the device table of an ``.op`` only under
    ``.options logopinfo``; XVII prints it without and refuses the option.
    For a BSIM3 device both print the overlap capacitances and the charge
    derivatives dQ/dV, and no Cgs, Cgd or Cgb. The derivatives with respect
    to the gate are the capacitances an AC run measures at the terminals:
    ``dQgdVgb`` the gate's to everything, ``-dQddVgb`` the drain's and
    ``-dQbdVgb`` the bulk's, at 1 MHz from the 0 V sources' currents."""
    case_id = (
        "log/mos_charges_op"
        if rec.generation(build) == "current"
        else ("log/mos_charges_op_plain")
    )
    other = "log/mos_charges_op_plain" if case_id == "log/mos_charges_op" else "log/mos_charges_op"
    assert read_device_op_points(rec.recorded(build, f"{other}.log")) == {}
    table = read_device_op_points(rec.recorded(build, f"{case_id}.log"))
    assert not {"@m1[cgs]", "@m1[cgd]", "@m1[cgb]"} & set(table)
    raw = rec.decode(build, "log/mos_charges_ac", tmp_path).raw
    currents = {name.lower(): complex(raw.get_wave(name, 0)[0]) for name in raw.get_trace_names()}
    omega = 2 * math.pi * 1e6
    measured = {
        "@m1[dqgdvgb]": -currents["i(vg)"].imag / omega,
        "@m1[dqddvgb]": -currents["i(vd)"].imag / omega,
        "@m1[dqbdvgb]": -currents["i(vb)"].imag / omega,
    }
    for name, capacitance in measured.items():
        assert table[name] == pytest.approx(capacitance, rel=0.01), name


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_time_step_that_collapses_part_way(build: str):
    """LTspice 26 warns that it relaxed its tolerance from 5 us, then fails with
    "Convergence Failure: Time step too small; time = 5e-06" and "Simulation
    Failed: Iteration limit reached". XVII writes its fatal error on the line of
    its "Heightened Def Con" progress, with no line break between them, and the
    error is read as on a line of its own. Both are a convergence failure, and
    both keep the raw up to 5 us."""
    case_id = "log/timestep_collapse_mid"
    assert rec.entry(build, case_id)["exit_code"] == 1
    text = read_log_text(rec.recorded(build, f"{case_id}.log"))
    diagnostics = extract_log_diagnostics(rec.recorded(build, f"{case_id}.log"))
    assert classify_failure_code(diagnostics["errors"])[0] == "convergence_failed"
    if rec.generation(build) == "xvii":
        (line,) = [line for line in text.splitlines() if "Def Con" in line]
        assert re.fullmatch(
            r"Heightened Def Con from 5e-006 \++Fatal Error: Analysis:  Time step too small; "
            r'time = 5e-006, timestep = 1\.25e-019: trouble with node "a"',
            line,
        ), line
        assert diagnostics["errors"] == [line[line.index("Fatal Error:") :]]
    else:
        assert "Def Con" not in text
        assert "Simulation tolerance relaxed to achieve convergence from" in text
        assert "Convergence Failure:  Time step too small; time = 5e-06" in text


#: The device table's name for D1 inside the block placed as U1, by build:
#: LTspice 26 writes the path (U1 without the X the export gives it), XVII the
#: element letter, the instance and the device's name without its letter.
BLOCK_DEVICE_IN_THE_TABLE = {"current": "@u1:d1[id]", "xvii": "@d:u1:1[id]"}


#: What ``api.device_op_points`` calls that device on both builds: the
#: instance as the export names it without the ``§`` (``XU1``), then D1.
BLOCK_DEVICE_NAMED_BY_THE_API = "xu1.d1"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_device_inside_a_block_not_named_with_x(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26 prints the table only under ``.options logopinfo``, which
    XVII refuses ("unrecognized option") and prints the table without. Both
    exports name the block X§U1 (26) or XU1 (XVII). The API reads the device
    by one name on both builds, the path with the X the export gives U1, and
    keeps the table's own name beside it."""
    generation = rec.generation(build)
    shown = (
        "export/hier_device_logopinfo" if generation == "current" else "export/hier_device_plain"
    )
    other = (
        "export/hier_device_plain"
        if shown == "export/hier_device_logopinfo"
        else ("export/hier_device_logopinfo")
    )
    if generation == "xvii":
        assert rec.entry(build, other)["exit_code"] == 1
    else:
        assert read_device_op_points(rec.recorded(build, f"{other}.log")) == {}
    points = read_device_op_points(rec.recorded(build, f"{shown}.log"))
    assert points == {
        BLOCK_DEVICE_IN_THE_TABLE[generation].replace("[id]", f"[{p}]"): v
        for p, v in (("id", 2.26e-3), ("vd", 0.676), ("req", 11.5), ("cap", 0.0))
    }
    log = work_dir / "hier_device.log"
    log.write_bytes(rec.recorded(build, f"{shown}.log").read_bytes())
    by_device = SyncApi(state_no_sim).device_op_points(log)
    name = BLOCK_DEVICE_NAMED_BY_THE_API
    assert by_device == {name: {"id": 2.26e-3, "vd": 0.676, "req": 11.5, "cap": 0.0}}
    assert by_device.table_names == {name: BLOCK_DEVICE_IN_THE_TABLE[generation][1:-4]}
