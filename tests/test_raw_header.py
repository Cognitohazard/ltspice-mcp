"""Complete RAW layout checks; builders are synthetic, recordings are labelled."""

from __future__ import annotations

import os
import struct
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import pytest

from ltspice_mcp.lib.raw_header import (
    RawCountNotWrittenError,
    RawDialectError,
    RawHeaderError,
    RawHeaderRefused,
    RawHoldsNoPointError,
    RawLayoutError,
    RawLimitError,
    RawLimits,
    preflight_raw,
)
from ltspice_mcp.lib.raw_parser import read_partial_raw_progress
from tests import _ltspice_recorded as rec

FIXTURES = Path(__file__).parent / "fixtures"
# Test admission budgets, not measured production defaults.
LIMITS = RawLimits(
    input_bytes=2_000_000,
    header_bytes=64_000,
    line_bytes=16_000,
    plots=16,
    variables=128,
    points=10_000,
    numeric_bytes=2_000_000,
)


def synthetic_header(
    *,
    variables: tuple[tuple[str, str], ...] = (("time", "time"), ("V(out)", "voltage")),
    points: int = 2,
    flags: str = "real",
    command: str | None = "ngspice-42",
    plot: str = "Transient Analysis",
    kind: str = "Binary",
    extra: str = "",
) -> str:
    return (
        "Title: synthetic\nDate: synthetic\n"
        f"Plotname: {plot}\nFlags: {flags}\n"
        f"No. Variables: {len(variables)}\nNo. Points: {points}\n"
        + (f"Command: {command}\n" if command is not None else "")
        + extra
        + "Variables:\n"
        + "".join(f"\t{i}\t{name}\t{declared}\n" for i, (name, declared) in enumerate(variables))
        + f"{kind}:\n"
    )


def write_raw(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "synthetic.raw"
    path.write_bytes(data)
    return path


def synthetic_binary(**kwargs) -> bytes:
    return synthetic_header(**kwargs).encode("ascii") + struct.pack("<4d", 0, 1, 1, 2)


@pytest.mark.parametrize(
    ("name", "points", "widths"),
    [
        ("ltspice_tran_rc.raw", 221, (8, 4, 4, 4, 4, 4)),
        ("ltspice_ac_rc.raw", 81, (16,) * 6),
        ("ltspice_dc_div.raw", 11, (8, 4, 4, 4, 4, 4)),
        ("ltspice_noise_rc.raw", 121, (8, 4, 4, 4, 4)),
        ("op_extreme_node.raw", 1, (8, 4, 4)),
        ("ltspice_step_tran.raw", 3154, (8,) + (4,) * 8),
        ("ltspice_step_ac.raw", 243, (16,) * 6),
    ],
)
def test_recorded_ltspice_binary(name: str, points: int, widths: tuple[int, ...]):
    path = FIXTURES / name
    result = preflight_raw(path, limits=LIMITS)
    (plot,) = result.plots
    assert result.size_bytes == path.stat().st_size
    assert (plot.dialect, plot.dialect_evidence) == ("ltspice", ("header:Command",))
    assert plot.encoding == "utf-16-le"
    assert plot.point_count == points
    assert plot.variable_count == len(widths)
    assert plot.value_bytes == widths
    assert plot.payload_end == result.size_bytes
    assert plot.payload_bytes == plot.numeric_bytes == points * sum(widths)
    assert plot.payload_end - plot.payload_offset == plot.payload_bytes
    assert [v.index for v in plot.variables] == list(range(len(widths)))
    if "step" in name:
        assert "stepped" in plot.flags
    if "noise" in name:
        assert plot.plot_name == "Noise Spectral Density - (V/Hz½ or A/Hz½)"
    if "tran_rc" in name:
        assert (plot.variables[2].name, plot.variables[2].declared_type) == ("V(out)", "voltage")
        assert dict(plot.fields)["Offset"] == "0.0000000000000000e+00"


def test_recorded_ngspice_ascii_two_plots():
    result = preflight_raw(FIXTURES / "ngspice_noise_2plot.raw", limits=LIMITS)
    first, second = result.plots
    assert [p.plot_name for p in result.plots] == [
        "Noise Spectral Density Curves",
        "Integrated Noise",
    ]
    assert (first.point_count, second.point_count) == (301, 1)
    assert first.variables[0].attributes == ("grid=3",)
    assert first.variables[1].declared_type == "voltage-density"
    assert second.variables[0].name == "v(onoise_total)"
    assert first.payload_end == second.header_offset
    assert second.payload_end == result.size_bytes
    assert result.numeric_bytes == 301 * 3 * 8 + 2 * 8


@pytest.mark.parametrize("kind", ["ascii", "binary"])
@pytest.mark.parametrize("case", ["multi", "disto_op", "disto_two"])
def test_preserved_ngspice_multi_outputs(case: str, kind: str):
    """Optional genuine ngspice-42 recordings, supplied outside version control."""
    directory = os.environ.get("LTSPICE_MCP_TEST_ANALYSIS_RAW_DIR")
    if directory is None:
        pytest.skip("preserved ngspice analysis recordings were not supplied")
    path = Path(directory) / case / kind / "result.raw"
    result = preflight_raw(path, limits=LIMITS, producing_dialect="ngspice")
    expected = {
        "multi": [
            "AC Analysis",
            "Operating Point",
            "Pole-Zero Analysis",
            "Transfer Function",
            "Sensitivity Analysis",
        ],
        "disto_op": [
            "Operating Point",
            "DISTORTION - IM: f1+f2",
            "DISTORTION - IM: f1-f2",
            "DISTORTION - IM: 2f1-f2",
        ],
        "disto_two": [
            "DISTORTION - IM: f1+f2",
            "DISTORTION - IM: f1-f2",
            "DISTORTION - IM: 2f1-f2",
        ],
    }
    assert [p.plot_name for p in result.plots] == expected[case]
    assert all(p.dialect_evidence == ("producing_dialect",) for p in result.plots)
    assert all(
        a.payload_end == b.header_offset
        for a, b in zip(result.plots, result.plots[1:], strict=False)
    )
    assert result.plots[-1].payload_end == result.size_bytes
    if case == "multi":
        assert [p.variable_count for p in result.plots] == [4, 3, 1, 3, 25]
        assert result.plots[2].variables[0].name == "v(pole(1))"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("bom", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_encoding_and_byte_offsets(tmp_path: Path, encoding: str, bom: bool, newline: str):
    prefix = (
        {"utf-8": b"\xef\xbb\xbf", "utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}[encoding]
        if bom
        else b""
    )
    header = synthetic_header().replace("\n", newline)
    data = prefix + header.encode(encoding) + struct.pack("<4d", 0, 1, 1, 2)
    result = preflight_raw(write_raw(tmp_path, data), limits=LIMITS)
    (plot,) = result.plots
    assert plot.encoding == encoding
    assert plot.header_offset == 0
    assert plot.payload_offset == len(prefix) + len(header.encode(encoding))
    assert plot.payload_end == len(data)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be"])
def test_text_values_encoding_and_rows(tmp_path: Path, encoding: str):
    header = synthetic_header(kind="Values")
    body = "0\t\t0.0\r\n\tNaN\r\n\r\n1\t\t1e-3\r\n\t-INF\r\n"
    data = (header + body).encode(encoding)
    (plot,) = preflight_raw(write_raw(tmp_path, data), limits=LIMITS).plots
    assert plot.payload_offset == len(header.encode(encoding))
    assert plot.payload_end == len(data)
    assert plot.storage == "values"
    assert plot.numeric_bytes == 32


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("No. Variables", "No. Points")
        for value in ("-1", "1.5", "+2", "NaN", "1_000", "\uff19", "9" * 5000)
    ]
    + [("No. Variables", "0")],
)
def test_bad_counts(tmp_path: Path, field: str, value: str):
    # A point count of 0 is no bad count: the tests below say what it reads.
    data = synthetic_binary().replace(f"{field}: 2".encode(), f"{field}: {value}".encode())
    with pytest.raises(RawHeaderError, match=field.replace(".", r"\.")):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


@pytest.mark.parametrize(
    "field", ["No. Variables", "No. Points", "Flags", "Plotname", "Variables"]
)
def test_missing_and_duplicate_fields(tmp_path: Path, field: str):
    data = synthetic_binary()
    line = next(
        line for line in data.splitlines(keepends=True) if line.startswith((field + ":").encode())
    )
    for changed in (data.replace(line, b""), data.replace(line, line * 2)):
        with pytest.raises(RawHeaderError):
            preflight_raw(write_raw(tmp_path, changed), limits=LIMITS)


@pytest.mark.parametrize(
    "row",
    [
        b"\t0\tV(out)\tvoltage",
        b"\t2\tV(out)\tvoltage",
        b"\t-1\tV(out)\tvoltage",
        b"\t1\tV(out)",
        b"\t1\t\tvoltage",
        b"\t1\ttime\tvoltage",
    ],
)
def test_invalid_variable_rows(tmp_path: Path, row: bytes):
    data = synthetic_binary().replace(b"\t1\tV(out)\tvoltage", row)
    with pytest.raises(RawHeaderError, match="variable"):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


@pytest.mark.parametrize(
    "later",
    [
        b"Title: torn",
        synthetic_binary(points=999),
        synthetic_binary().replace(b"No. Points: 2", b"No. Points: -1"),
        synthetic_binary()[:-1],
    ],
)
def test_malformed_later_plot_refuses_entire_input(tmp_path: Path, later: bytes):
    with pytest.raises(RawHeaderError, match="plot 1"):
        preflight_raw(write_raw(tmp_path, synthetic_binary() + later), limits=LIMITS)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_long_lines_are_bounded_and_long_permitted_header_works(tmp_path: Path, encoding: str):
    header = synthetic_header(extra="Note: " + "x" * 2000 + "\n")
    data = header.encode(encoding) + bytes(32)
    path = write_raw(tmp_path, data)
    with pytest.raises(RawLimitError, match="line_bytes"):
        preflight_raw(path, limits=replace(LIMITS, line_bytes=256))
    (plot,) = preflight_raw(path, limits=LIMITS).plots
    assert dict(plot.fields)["Note"] == "x" * 2000


def test_header_limit_is_cumulative_across_plots(tmp_path: Path):
    header_size = len(synthetic_header().encode())
    path = write_raw(tmp_path, synthetic_binary() * 2)
    with pytest.raises(RawLimitError, match="header_bytes"):
        preflight_raw(path, limits=replace(LIMITS, header_bytes=header_size * 2 - 1))
    assert (
        len(preflight_raw(path, limits=replace(LIMITS, header_bytes=header_size * 2)).plots) == 2
    )


@pytest.mark.parametrize("name", [field.name for field in fields(RawLimits)])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("inf"), None])
def test_limits_require_finite_positive_integers(name: str, value):
    with pytest.raises(ValueError, match=name):
        replace(LIMITS, **{name: value})


@pytest.mark.parametrize(
    ("field", "limit"),
    [("input_bytes", 1), ("plots", 1), ("variables", 1), ("points", 1), ("numeric_bytes", 63)],
)
def test_each_admission_limit(tmp_path: Path, field: str, limit: int):
    path = write_raw(tmp_path, synthetic_binary() * 2)
    with pytest.raises(RawLimitError, match=field):
        preflight_raw(path, limits=replace(LIMITS, **{field: limit}))


def test_payload_cannot_supply_dialect(tmp_path: Path):
    # Synthetic binary bytes that look like header lines are not header evidence.
    spoof = b"Command: LTspice\nTitle: ngspice\n"
    header = synthetic_header(points=4)
    body = spoof.ljust(64, b"\0")
    result = preflight_raw(write_raw(tmp_path, header.encode() + body), limits=LIMITS)
    assert result.plots[0].dialect == "ngspice"
    assert result.plots[0].dialect_evidence == ("header:Command",)
    no_writer = header.replace("Command: ngspice-42\n", "").encode() + body
    with pytest.raises(RawDialectError, match="ambiguous"):
        preflight_raw(write_raw(tmp_path, no_writer), limits=LIMITS)
    assert (
        preflight_raw(write_raw(tmp_path, no_writer), limits=LIMITS, dialect="ngspice")
        .plots[0]
        .dialect
        == "ngspice"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dialect": "ltspice"},
        {"producing_dialect": "ltspice"},
        {"dialect": "ngspice", "producing_dialect": "ltspice"},
    ],
)
def test_contradictory_dialect(tmp_path: Path, kwargs):
    with pytest.raises(RawDialectError, match="conflict"):
        preflight_raw(write_raw(tmp_path, synthetic_binary()), limits=LIMITS, **kwargs)


def test_later_writer_cannot_conflict(tmp_path: Path):
    later = synthetic_binary(command="LTspice", flags="real double")
    with pytest.raises(RawDialectError, match=r"plot 1.*conflict"):
        preflight_raw(write_raw(tmp_path, synthetic_binary() + later), limits=LIMITS)


@pytest.mark.parametrize("command", ["ngspice with LTspice", "notngspice", "unknown writer"])
def test_ambiguous_command(tmp_path: Path, command: str):
    with pytest.raises(RawDialectError, match="ambiguous"):
        preflight_raw(write_raw(tmp_path, synthetic_binary(command=command)), limits=LIMITS)


def test_explicit_and_producing_evidence(tmp_path: Path):
    result = preflight_raw(
        write_raw(tmp_path, synthetic_binary()),
        limits=LIMITS,
        dialect="NGSPICE",
        producing_dialect="ngspice",
    )
    assert result.plots[0].dialect_evidence == (
        "explicit_dialect",
        "producing_dialect",
        "header:Command",
    )


def test_legacy_inference_has_specific_evidence(tmp_path: Path):
    lt = (FIXTURES / "ltspice_tran_rc.raw").read_bytes()
    lt = lt.replace("Command: Linear Technology Corporation LTspice\n".encode("utf-16-le"), b"")
    (plot,) = preflight_raw(write_raw(tmp_path, lt), limits=LIMITS).plots
    assert (plot.dialect, plot.dialect_evidence) == ("ltspice", ("legacy:utf16-offset-forward",))
    ng = (FIXTURES / "ngspice_noise_2plot.raw").read_bytes()
    ng = b"".join(
        line for line in ng.splitlines(keepends=True) if not line.startswith(b"Command:")
    )
    plots = preflight_raw(write_raw(tmp_path, ng), limits=LIMITS).plots
    assert plots[0].dialect_evidence == ("legacy:ngspice-noise-grid",)
    assert plots[1].dialect_evidence == ("previous_plot",)


@pytest.mark.parametrize(
    ("command", "flags", "widths"),
    [
        ("LTspice", "real", (8, 4)),
        ("LTspice", "real double", (8, 8)),
        ("LTspice", "complex double", (16, 16)),
        ("LTspice", "real fastaccess", (8, 4)),
        ("LTspice", "complex fastaccess", (16, 16)),
        ("ngspice", "complex", (16, 16)),
        ("QSPICE", "complex", (8, 16)),
        ("QSPICE", "real", (8, 8)),
        ("Xyce", "real", (8, 8)),
        ("Xyce", "complex", (16, 16)),
    ],
)
def test_source_defined_allowlisted_layouts(
    tmp_path: Path, command: str, flags: str, widths: tuple[int, ...]
):
    header = synthetic_header(
        command=command,
        flags=flags,
        plot="AC Analysis" if "complex" in flags else "Transient Analysis",
    )
    body = bytes(2 * sum(widths))
    (plot,) = preflight_raw(write_raw(tmp_path, header.encode() + body), limits=LIMITS).plots
    assert plot.value_bytes == widths
    assert plot.storage_order == ("trace" if "fastaccess" in flags else "point")
    assert plot.numeric_bytes == len(body)


@pytest.mark.parametrize(
    ("command", "flags", "plot"),
    [
        ("LTspice", "real compressed", "Transient Analysis"),
        ("ngspice", "real unpadded", "Transient Analysis"),
        ("ngspice", "real fastaccess", "Transient Analysis"),
        ("LTspice", "complex double", "Frequency Response Analysis"),
        ("LTspice", "complex double fastaccess", "AC Analysis"),
        ("LTspice", "real", "AC Analysis"),
        ("LTspice", "real", "Unknown analysis"),
    ],
)
def test_unsupported_layouts_have_precise_refusals(
    tmp_path: Path, command: str, flags: str, plot: str
):
    with pytest.raises(RawLayoutError, match=r"layout|flag|AC Analysis"):
        preflight_raw(
            write_raw(tmp_path, synthetic_binary(command=command, flags=flags, plot=plot)),
            limits=LIMITS,
        )


@pytest.mark.parametrize("flags", ["", "real complex", "real real", "forward"])
def test_invalid_flags(tmp_path: Path, flags: str):
    with pytest.raises(RawHeaderError, match=r"[Ff]lags"):
        preflight_raw(write_raw(tmp_path, synthetic_binary(flags=flags)), limits=LIMITS)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"Title:",
        b"Title: invalid\xff\n",
        b"\xff\xfeT\0i",
        synthetic_binary()[:-1],
        synthetic_header().replace("Binary:\n", "Binary:").encode(),
    ],
)
def test_encoding_and_truncation(tmp_path: Path, data: bytes):
    with pytest.raises(RawHeaderError):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


@pytest.mark.parametrize("tail", [b"garbage", b"\n"])
def test_bytes_after_the_last_plot_are_left_unread_and_counted(tmp_path: Path, tail: bytes):
    """Bytes after the declared points of the plot a file ends in, that open
    no plot, are not read; the declared points are, and the bytes are
    counted."""
    whole = synthetic_binary()
    (plot,) = preflight_raw(write_raw(tmp_path, whole + tail), limits=LIMITS).plots
    assert (plot.point_count, plot.declared_points, plot.bytes_not_read) == (2, 2, len(tail))
    assert plot.payload_end == len(whole)


@pytest.mark.parametrize(
    ("command", "flags", "record"),
    [("QSPICE", "real", 16), ("Xyce", "real", 16), ("LTspice", "real fastaccess", 12)],
)
def test_bytes_after_the_last_plot_of_another_writer_or_order_are_refused(
    tmp_path: Path, command: str, flags: str, record: int
):
    """Only LTspice and ngspice binary plots stored a point at a time are read
    with bytes after them: no other writer or order is recorded doing so."""
    header = synthetic_header(command=command, flags=flags)
    body = bytes(2 * record)
    whole = write_raw(tmp_path, header.encode() + body)
    assert preflight_raw(whole, limits=LIMITS).plots[0].bytes_not_read == 0
    with pytest.raises(RawHeaderRefused, match="missing Title: at plot boundary"):
        preflight_raw(write_raw(tmp_path, header.encode() + body + b"garbage"), limits=LIMITS)


def test_an_ngspice_count_of_0_reads_every_whole_record(tmp_path: Path):
    """ngspice writes a plot's count when the plot ends, so a count of 0
    with records after the header holds every whole record; the bytes of a
    record it had begun are left unread."""
    data = synthetic_binary().replace(b"No. Points: 2", b"No. Points: 0") + b"\0" * 5
    (plot,) = preflight_raw(write_raw(tmp_path, data), limits=LIMITS).plots
    assert (plot.point_count, plot.declared_points, plot.bytes_not_read) == (2, 0, 5)


def test_an_ltspice_count_of_0_with_records_is_refused_with_the_bytes_it_holds(tmp_path: Path):
    data = synthetic_binary(command="Linear Technology Corporation LTspice").replace(
        b"No. Points: 2", b"No. Points: 0"
    )
    with pytest.raises(RawCountNotWrittenError, match="holds 32 bytes after its header"):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


def test_a_count_of_0_followed_by_another_plot_holds_no_point(tmp_path: Path):
    """A count of 0 followed by another plot's header ended: the bytes after
    it are that plot, not records of this one."""
    data = synthetic_header(points=0).encode("ascii") + synthetic_binary()
    with pytest.raises(RawHoldsNoPointError, match=r"No\. Points: 0"):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


def test_a_count_of_0_with_nothing_after_the_header_holds_no_point(tmp_path: Path):
    data = synthetic_header(points=0).encode("ascii")
    with pytest.raises(RawHoldsNoPointError, match=r"No\. Points: 0"):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


@pytest.mark.parametrize(
    "body",
    [
        "0\t\t0\n\t1\n1\t\t1\n",
        "0\t\t0\n\t1\n2\t\t1\n\t2\n",
        "0\t\t0\n\tCommand: LTspice\n1\t\t1\n\t2\n",
        "0\t\t0\n\t1\n1\t\t1\n\t2\n\t3\n",
        "0\t\t0\n\t1\n1\t\t1\n\t2",
        "0\t\t0\n\t1\n1\t\t1\n\t2,3\n",
    ],
)
def test_malformed_text_payload(tmp_path: Path, body: str):
    path = write_raw(tmp_path, (synthetic_header(kind="Values") + body).encode())
    with pytest.raises(RawHeaderError):
        preflight_raw(path, limits=LIMITS)


def test_text_complex_and_line_limit(tmp_path: Path):
    header = synthetic_header(kind="Values", flags="complex")
    body = "0\t\t1,-2\n\t3e-4,5e-6\n1\t\t2,0\n\tNaN,inf\n"
    (plot,) = preflight_raw(write_raw(tmp_path, (header + body).encode()), limits=LIMITS).plots
    assert plot.value_bytes == (16, 16)
    assert plot.numeric_bytes == 64
    long_body = body.replace("3e-4", "3" * 300)
    with pytest.raises(RawLimitError, match="line_bytes"):
        preflight_raw(
            write_raw(tmp_path, (header + long_body).encode()),
            limits=replace(LIMITS, line_bytes=256),
        )


def test_metadata_is_frozen(tmp_path: Path):
    result = preflight_raw(write_raw(tmp_path, synthetic_binary()), limits=LIMITS)
    with pytest.raises(FrozenInstanceError):
        result.plots[0].point_count = 3  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be"])
def test_later_text_plot_is_fully_checked(tmp_path: Path, encoding: str):
    header = synthetic_header(kind="Values")
    good = header + "0\t\t0\n\t1\n1\t\t1\n\t2\n"
    bad = header + "0\t\t0\n\t1\n1\t\t1\n\tCommand: LTspice\n"
    # The refusal quotes the text it could not read.
    with pytest.raises(RawHeaderError, match=r"plot 1.*numeric text payload.*'Command: LTspice'"):
        preflight_raw(write_raw(tmp_path, (good + bad).encode(encoding)), limits=LIMITS)


def test_numeric_budget_refuses_before_payload_walk(tmp_path: Path):
    # Deliberately missing data: the declared allocation must be refused first.
    header = synthetic_header(kind="Values", points=5000)
    with pytest.raises(RawLimitError, match="numeric_bytes"):
        preflight_raw(
            write_raw(tmp_path, header.encode()),
            limits=replace(LIMITS, numeric_bytes=100),
        )


@pytest.mark.parametrize("location", ["Title: synthetic", "Note: neutral"])
def test_only_command_field_supplies_writer_evidence(tmp_path: Path, location: str):
    header = synthetic_header(extra="Note: neutral\n")
    data = header.replace(location, location + " LTspice QSPICE Xyce").encode() + bytes(32)
    (plot,) = preflight_raw(write_raw(tmp_path, data), limits=LIMITS).plots
    assert (plot.dialect, plot.dialect_evidence) == ("ngspice", ("header:Command",))


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_utf16_surrogates_are_decoded_strictly(tmp_path: Path, encoding: str):
    header = synthetic_header().encode(encoding)
    invalid = header.replace(
        "synthetic".encode(encoding), "\ud800".encode(encoding, errors="surrogatepass"), 1
    )
    with pytest.raises(RawHeaderError, match="encoding"):
        preflight_raw(write_raw(tmp_path, invalid + bytes(32)), limits=LIMITS)


@pytest.mark.parametrize("value", ["", "unknown", "ngspice ", 42])
@pytest.mark.parametrize("name", ["dialect", "producing_dialect"])
def test_invalid_dialect_argument(tmp_path: Path, name: str, value):
    with pytest.raises(RawDialectError, match=name):
        preflight_raw(write_raw(tmp_path, synthetic_binary()), limits=LIMITS, **{name: value})


def test_missing_and_nonregular_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        preflight_raw(tmp_path / "absent.raw", limits=LIMITS)
    with pytest.raises(RawHeaderError, match="regular file"):
        preflight_raw(tmp_path, limits=LIMITS)


def test_unterminated_long_header_reports_line_limit(tmp_path: Path):
    data = b"Title: " + b"x" * 100_000
    with pytest.raises(RawLimitError, match="line_bytes"):
        preflight_raw(write_raw(tmp_path, data), limits=replace(LIMITS, line_bytes=256))


def test_text_separators_are_excluded_from_payload_offsets(tmp_path: Path):
    first = synthetic_header(kind="Values") + "0\t\t0\n\t1\n1\t\t1\n\t2\n"
    separator = "\n\t\n"
    data = (first + separator).encode() + synthetic_binary()
    result = preflight_raw(write_raw(tmp_path, data), limits=LIMITS)
    assert result.plots[0].payload_end == len(first.encode())
    assert result.plots[1].header_offset == len((first + separator).encode())


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_utf16_line_reader_handles_lf_byte_in_other_code_unit(tmp_path: Path, encoding: str):
    # Neither character is a newline; each embeds an LF byte in one byte order.
    header = synthetic_header(extra="Note: \u0a41\u410a\n")
    (plot,) = preflight_raw(
        write_raw(tmp_path, header.encode(encoding) + bytes(32)), limits=LIMITS
    ).plots
    assert dict(plot.fields)["Note"] == "\u0a41\u410a"


_AC_VARIABLES = (("frequency", "frequency"), ("i(vd)", "current"), ("v(@m1[vth])", "voltage"))


def test_a_real_variable_of_an_ngspice_complex_text_plot_takes_eight_bytes(tmp_path: Path):
    # The shape ngspice writes for `.save @m1[vth]` in an AC run with an ASCII
    # raw file (test_ngspice_e2e runs it live): one number a point.
    header = synthetic_header(
        kind="Values", flags="complex", plot="AC Analysis", variables=_AC_VARIABLES
    )
    body = "0\t\t1e3,0\n\t-6.8e-15,1.7e-11\n\t1.8\n1\t\t1e4,0\n\t-5.3e-15,1.7e-10\n\t1.8\n"
    path = write_raw(tmp_path, (header + body).encode())
    result = preflight_raw(path, limits=LIMITS)
    (plot,) = result.plots
    assert plot.value_bytes == (16, 16, 8)
    assert plot.numeric_bytes == result.numeric_bytes == 2 * 40


def test_a_variable_real_at_one_point_and_complex_at_another_is_refused(tmp_path: Path):
    header = synthetic_header(
        kind="Values", flags="complex", plot="AC Analysis", variables=_AC_VARIABLES
    )
    body = "0\t\t1e3,0\n\t1,2\n\t1.8\n1\t\t1e4,0\n\t1,2\n\t1.8,0\n"
    path = write_raw(tmp_path, (header + body).encode())
    with pytest.raises(
        RawHeaderError, match=r"v\(@m1\[vth\]\).*real at point 0 and complex at point 1"
    ):
        preflight_raw(path, limits=LIMITS)


@pytest.mark.parametrize(
    ("command", "flags"), [("LTspice", "complex forward log"), ("Xyce", "complex")]
)
def test_a_real_variable_of_another_writers_complex_text_plot_is_not_established(
    tmp_path: Path, command: str, flags: str
):
    # No recording shows LTspice (or Xyce) writing one number for a variable of
    # a complex text plot, so the file is refused rather than read on the
    # assumption that it means what ngspice's does.
    header = synthetic_header(
        kind="Values", flags=flags, plot="AC Analysis", variables=_AC_VARIABLES, command=command
    )
    body = "0\t\t1e3,0\n\t1,2\n\t1.8\n1\t\t1e4,0\n\t1,2\n\t1.8\n"
    path = write_raw(tmp_path, (header + body).encode())
    with pytest.raises(RawLayoutError, match="established only for ngspice"):
        preflight_raw(path, limits=LIMITS)


# --------------------------------------------------------------------------
# Bytes after a plot that is not the file's last
# --------------------------------------------------------------------------


def test_a_plot_followed_by_bytes_and_then_another_plot_is_refused(tmp_path: Path):
    """A later plot is never left out with only a byte count: bytes after a
    plot's declared points that hold another plot's header are refused, as a
    file whose bytes do not match its count is."""
    data = synthetic_binary() + b"garbage" + synthetic_binary()
    with pytest.raises(RawHeaderRefused, match="missing Title: at plot boundary"):
        preflight_raw(write_raw(tmp_path, data), limits=LIMITS)


def test_a_recorded_ltspice_raw_twice_with_bytes_between_is_refused(tmp_path: Path):
    """The same, of LTspice 26's whole ``raw/tran`` written twice with two
    bytes between: its first plot is not read as one plot with the second
    one's bytes "not read"."""
    whole = rec.recorded("ltspice26", "raw/tran.raw").read_bytes()
    with pytest.raises(RawHeaderRefused, match="missing Title: at plot boundary"):
        preflight_raw(write_raw(tmp_path, whole + b"\0\0" + whole), limits=LIMITS)


@pytest.mark.parametrize(
    ("opening", "second"),
    [
        ("a UTF-8 byte-order mark", b"\xef\xbb\xbf" + synthetic_binary()),
        (
            "UTF-16 big-endian",
            synthetic_header().encode("utf-16-be") + struct.pack("<4d", 0, 1, 1, 2),
        ),
    ],
)
def test_the_preflight_and_the_progress_find_the_same_next_plot(
    tmp_path: Path, opening: str, second: bytes
):
    """Where a plot starts is one answer (``raw_header.plot_opening_at``):
    the preflight reads a second plot that opens with a byte-order mark or in
    UTF-16 big-endian, and the job's progress never counts its bytes as
    records of the first plot. It reads the plot behind a UTF-8 mark and,
    not reading UTF-16 big-endian, says nothing of a file that holds one."""
    path = write_raw(tmp_path, synthetic_binary() + second)
    header = preflight_raw(path, limits=LIMITS)
    assert [plot.point_count for plot in header.plots] == [2, 2], opening
    progress = read_partial_raw_progress(path, "ngspice")
    if opening == "UTF-16 big-endian":
        assert progress is None
    else:
        assert progress is not None
        assert (progress.points, progress.last_axis_value) == (2, 1.0)


# --------------------------------------------------------------------------
# The job's cut where no recording shows the shape
# --------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["QSPICE", "Xyce"])
def test_the_cut_of_a_file_of_another_writer_no_recording_shows_is_not_made(
    tmp_path: Path, command: str
):
    """No recording shows a stopped QSPICE or Xyce run: its file is not cut,
    even when its bytes match its count."""
    path = write_raw(tmp_path, synthetic_binary(command=command))
    progress = read_partial_raw_progress(path)
    assert progress is not None
    assert progress.points == 2
    assert progress.cut is None


def test_the_cut_of_an_ngspice_count_above_0_no_recording_shows_keeps_every_whole_record(
    tmp_path: Path,
):
    """No recording shows an ngspice plot whose count is above 0 with whole
    records after it: the cut keeps every whole record, as it did."""
    data = synthetic_binary().replace(b"No. Points: 2", b"No. Points: 1") + b"\0" * 5
    progress = read_partial_raw_progress(write_raw(tmp_path, data))
    assert progress is not None
    assert progress.cut is not None
    assert progress.cut.points == 2


@pytest.mark.parametrize(
    "name", ["dc_current_only.raw", "op_device_params.raw", "tran_killed.raw"]
)
def test_an_ngspice_raw_read_as_ltspice_is_refused_and_no_point_is_read_past_its_count(
    name: str,
):
    """ngspice's header names no writer. Read with ``dialect="ltspice"``, its
    records are read with LTspice's widths, which end before the file does;
    no recording shows an LTspice file whose header does not name LTspice
    with bytes after its count, so the file is refused, not read to the
    count with the rest said as bytes not read."""
    raw = Path(__file__).parent / "fixtures" / "ngspice_runs" / name
    with pytest.raises(RawHeaderError):
        preflight_raw(raw, limits=LIMITS, dialect="ltspice")
    assert preflight_raw(raw, limits=LIMITS, dialect="ngspice").plots[0].point_count > 0
