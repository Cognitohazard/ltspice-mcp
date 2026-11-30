"""The result digest reads a raw within limits the read itself enforces.

``raw_parser.result_digest`` runs in the server process, from the runner after
a sample run. Unlike every other read of a ``.raw`` it does not go through the
parser process, so its own reads must bound its memory, its total bytes and its
time.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ltspice_mcp.lib.parser_service import raw_limits
from ltspice_mcp.lib.raw_parser import result_digest
from tests.conftest import FIXTURES_DIR

SNAPSHOT = FIXTURES_DIR / "result_digest" / "master_digests.json"
LIMITS = raw_limits(4096)


def _far() -> float:
    return time.monotonic() + 3600.0


def _ascii_raw(data: bytes) -> bytes:
    return (
        b"Title: * test\nDate: x\nPlotname: Transient Analysis\nFlags: real\n"
        b"No. Variables: 2\nNo. Points: 1\nVariables:\n\t0\ttime\ttime\n"
        b"\t1\tv(out)\tvoltage\nValues:\n" + data
    )


def _dialect(relative: str) -> str:
    return "ngspice" if "ngspice" in relative else "ltspice"


def test_the_digest_of_every_recorded_raw_is_the_one_it_had_before_the_limits():
    """A snapshot taken before the reads were bounded: bounding them changes
    no digest of a file the limits admit. A raw recorded after the snapshot
    had no digest before the limits to compare with, so the snapshot's own
    files are the ones read, and each of them is still in the tree."""
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    actual = {
        relative: result_digest(
            FIXTURES_DIR / relative, _dialect(relative), limits=LIMITS, deadline=_far()
        )
        for relative in sorted(expected)
        if (FIXTURES_DIR / relative).is_file()
    }
    assert actual == expected


def test_an_ascii_line_longer_than_the_line_limit_has_no_digest(tmp_path: Path):
    path = tmp_path / "long.raw"
    path.write_bytes(_ascii_raw(b"0\t1.0" + b" " * (100 * 1024) + b"\n\t2.0\n"))
    assert LIMITS.line_bytes < 100 * 1024
    assert result_digest(path, "ngspice", limits=LIMITS, deadline=_far()) is None
    within = tmp_path / "short.raw"
    within.write_bytes(_ascii_raw(b"0\t1.0\n\t2.0\n"))
    assert result_digest(within, "ngspice", limits=LIMITS, deadline=_far()) is not None


def _fast_access_raw(path: Path, points: int) -> str:
    """A Fast Access LTspice raw of ``points`` doubles of time and one voltage;
    the digest its header and data make."""
    header = (
        "Title: * test\nDate: x\nPlotname: Transient Analysis\n"
        "Flags: real forward double fastaccess\nNo. Variables: 2\n"
        f"No. Points: {points}\nOffset: 0\nCommand: Analog Devices Inc. LTspice\n"
        "Variables:\n\t0\ttime\ttime\n\t1\tV(out)\tvoltage\nBinary:\n"
    ).encode("utf-16-le")
    axis = np.arange(points, dtype="<f8").tobytes()
    values = np.linspace(0.0, 1.0, points, dtype="<f8").tobytes()
    with path.open("wb") as handle:
        handle.write(b"\xff\xfe" + header)
        handle.write(axis)
        handle.write(values)
    digest = hashlib.sha256(b"Transient Analysis\0time\0V(out)\0")
    digest.update(axis)
    digest.update(values)
    return digest.hexdigest()


@pytest.mark.parametrize("layout", ["ascii-no-newline", "fast-access"])
def test_the_digest_holds_one_read_at_a_time_so_it_may_run_in_the_server_process(
    tmp_path: Path, layout: str
):
    """The digest is the one reader of a raw's data that runs outside the
    parser process, which it may do because its memory is that of one bounded
    read whatever the size of the file."""
    path = tmp_path / "big.raw"
    if layout == "ascii-no-newline":
        path.write_bytes(_ascii_raw(b"0\t" + b"1" * (32 * 1024 * 1024)))
        expected = None
    else:
        expected = _fast_access_raw(path, 4 * 1024 * 1024)
    tracemalloc.start()
    try:
        digest = result_digest(path, "ltspice", limits=LIMITS, deadline=_far())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert digest == expected
    assert peak < 8 * 1024 * 1024


def test_a_raw_larger_than_the_byte_limit_has_no_digest():
    path = FIXTURES_DIR / "ltspice_tran_rc.raw"
    size = path.stat().st_size
    admitted = result_digest(
        path, "ltspice", limits=replace(LIMITS, input_bytes=size), deadline=_far()
    )
    assert admitted is not None
    assert admitted == json.loads(SNAPSHOT.read_text(encoding="utf-8"))["ltspice_tran_rc.raw"]
    refused = result_digest(
        path, "ltspice", limits=replace(LIMITS, input_bytes=size - 1), deadline=_far()
    )
    assert refused is None


def test_a_deadline_that_has_passed_stops_the_digest():
    path = FIXTURES_DIR / "ltspice_tran_rc.raw"
    assert result_digest(path, "ltspice", limits=LIMITS, deadline=time.monotonic()) is None


def test_padding_between_plots_digests_as_one_blank_line_whatever_its_length(
    tmp_path: Path,
):
    data = (FIXTURES_DIR / "ngspice_noise_2plot.raw").read_bytes()
    second = data.index(b"\nTitle:", 1) + 1
    one, many = tmp_path / "one.raw", tmp_path / "many.raw"
    one.write_bytes(data[:second] + b"\n" + data[second:])
    many.write_bytes(data[:second] + b"\n" * (8 * 1024 * 1024) + data[second:])
    digest = result_digest(one, "ngspice", limits=LIMITS, deadline=_far())
    assert digest is not None
    assert result_digest(many, "ngspice", limits=LIMITS, deadline=_far()) == digest
