"""Where the device table of an LTspice log ends.

LTspice XVII prints the ``.op`` device table in groups of at most five
devices, a ``Name:`` row opening each group and one empty line between two
groups or two sections (``deck/mos_delvto_bsim3``: five MOSFETs, then two).
The table ends at the first line after an empty line that opens neither a
section nor a group: XVII's footer ``Date: ...`` after three empty lines,
LTspice 26's ``Total elapsed time: ...`` after two (every recorded log that
holds a table).

The footer's ``Date: Thu Jan 15 00:00:00 2026`` has five words after its key,
so a reader that runs on past the table takes it as a row of a last group of
five devices. No recording ends on a group of five, so the logs here are made
from ``deck/mos_delvto_bsim3`` by keeping some of its devices: every value
expected is the value the recording printed for that device.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_decode import LogLimits, decode_logs
from ltspice_mcp.lib.log_parser import read_device_op_points
from ltspice_mcp.lib.parser_capture import SourceFiles, capture_inputs
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched

BUILD = "ltspice17"
CASE = "deck/mos_delvto_bsim3"
LIMITS = LogLimits(2_000_000, 16_000, 20_000, 50_000, 2_000_000)

Group = list[list[str]]


def _recording() -> tuple[list[str], str, list[Group], list[str]]:
    """The recorded log cut into the lines before its table (through the
    section title), its two groups of devices as rows of words, and the lines
    from the empty lines after the table to the end."""
    lines = read_spice_text(rec.recorded(BUILD, f"{CASE}.log")).splitlines()
    head = lines.index("Semiconductor Device Operating Points:")
    blanks = [i for i in range(head, len(lines)) if not lines[i].strip()]
    first, second = blanks[0], blanks[1]
    groups = [
        [line.split() for line in lines[head + 2 : first]],
        [line.split() for line in lines[first + 1 : second]],
    ]
    return lines[: head + 2], lines[head + 1], groups, lines[second:]


def _kept(group: Group, columns: Sequence[int]) -> list[str]:
    return [f"{row[0]:<10}" + "".join(f"{row[1 + c]:>12}" for c in columns) for row in group]


def _expected(*kept: tuple[Group, Sequence[int]]) -> dict[str, float]:
    """The values the recording printed for the devices kept, keyed as the
    reader files them (``@mp3[gm]``)."""
    out: dict[str, float] = {}
    for group, columns in kept:
        names = group[0][1:]
        for row in group[2:]:  # past the Name: and Model: rows
            for c in columns:
                out[f"@{names[c].lower()}[{row[0].rstrip(':').lower()}]"] = float(row[1 + c])
    return out


def _made(groups: Sequence[tuple[Group, Sequence[int]]], *, tail: str = "footer") -> str:
    """The recorded log with only the devices ``groups`` keeps. ``tail`` is
    ``footer`` (the recording's own end), ``eof`` (the table is the last thing
    in the file) or ``one_blank`` (one empty line, then the footer's lines)."""
    head, _, _, footer = _recording()
    lines = list(head)
    for i, (group, columns) in enumerate(groups):
        if i:
            lines.append("")
        lines.extend(_kept(group, columns))
    if tail == "footer":
        lines.extend(footer)
    elif tail == "one_blank":
        lines.extend(["", *[line for line in footer if line.strip()]])
    return "\n".join(lines) + "\n"


def _five() -> tuple[str, dict[str, float]]:
    """The first group of the recording, five MOSFETs, as the last group."""
    group = _recording()[2][0]
    return _made([(group, range(5))]), _expected((group, range(5)))


def _write(path: Path, text: str, *, newline: str = "\n", encoding: str = "cp1252") -> Path:
    path.write_bytes(text.replace("\n", newline).encode(encoding))
    return path


def _decoded_section(tmp_path: Path, log: Path) -> dict:
    directory = tmp_path / "worker"
    directory.mkdir()
    captured = capture_inputs(
        SourceFiles(log=log, console=None),
        directory,
        input_bytes=LIMITS.log_bytes,
        log_bytes=LIMITS.log_bytes,
    )
    return decode_logs(captured, directory, limits=LIMITS)["device_op"]


def _by_device(flat: dict[str, float]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key, value in flat.items():
        device, _, param = key[1:-1].partition("[")
        out.setdefault(device, {})[param] = value
    return out


def test_the_footer_after_a_last_group_of_five_is_not_read_strictly_or_leniently(
    tmp_path: Path,
):
    text, expected = _five()
    log = _write(tmp_path / "five.log", text)
    assert len(expected) == 5 * 23
    assert expected["@mp3[gm]"] == 4.06e-7
    assert expected["@mn2[dqbdvsb]"] == -3.90e-16
    assert read_device_op_points(log, strict=True) == expected
    assert read_device_op_points(log) == expected


def test_the_decoded_log_reads_a_last_group_of_five(tmp_path: Path):
    text, expected = _five()
    section = _decoded_section(tmp_path, _write(tmp_path / "five.log", text))
    assert section["status"] == "parsed"
    assert section["value"] == expected


def test_each_door_reads_a_last_group_of_five_as_the_recording_printed_it(
    state_no_sim: SessionState, work_dir: Path
):
    """``api.device_op_points``, and the ``operating_point`` recipe through
    ``analyze_results`` called on the server and through the Python API."""
    text, expected = _five()
    raw = rec.stage_run(BUILD, CASE, work_dir)
    _write(raw.with_suffix(".log"), text)
    api = SyncApi(state_no_sim)

    points = api.device_op_points(raw.with_suffix(".log"))
    assert {device: dict(params) for device, params in points.items()} == _by_device(expected)

    arguments: dict[str, Any] = {
        "sources": [{"path": str(raw), "label": "dut"}],
        "recipes": [{"key": "op", "metric": "operating_point"}],
    }
    served = asyncio.run(dispatched(state_no_sim, "analyze_results", **arguments))
    in_process = api.analyze_results(**arguments)
    for data in (served, in_process):
        assert "failures" not in data, data.get("failures")
        (bias,) = data["results"]["op"]["values"]
        assert bias["value"]["device_op_points"] == expected
    assert served["results"] == in_process["results"]


@pytest.mark.parametrize(
    ("tail", "newline", "encoding"),
    [
        ("eof", "\n", "cp1252"),
        ("one_blank", "\n", "cp1252"),
        ("one_blank", "\r\n", "cp1252"),
        ("one_blank", "\r\n", "utf-16"),
    ],
    ids=["eof", "one_blank", "one_blank-crlf", "one_blank-utf16-crlf"],
)
def test_the_table_ends_whatever_follows_it_and_however_the_log_is_written(
    tmp_path: Path, tail: str, newline: str, encoding: str
):
    """``eof`` guards an end rule that needs a line after the table;
    ``one_blank`` a rule that needs more than one empty line before the
    footer. The newline and encoding guard a bound applied before the log is
    decoded."""
    group = _recording()[2][0]
    text = _made([(group, range(5))], tail=tail)
    log = _write(tmp_path / "made.log", text, newline=newline, encoding=encoding)
    expected = _expected((group, range(5)))
    assert read_device_op_points(log, strict=True) == expected
    assert _decoded_section(tmp_path, log)["value"] == expected


def _six() -> tuple[str, dict[str, float]]:
    """Five MOSFETs, then a group of one: a rule that ends the table at its
    first empty line loses the sixth."""
    first, second = _recording()[2]
    return _made([(first, range(5)), (second, [0])]), _expected((first, range(5)), (second, [0]))


def _two_sections() -> tuple[str, dict[str, float]]:
    """The recorded diodes section of ``log/device_op_off``, then the five
    MOSFETs: a rule that ends the table at its first empty line loses the
    MOSFETs."""
    lines = read_spice_text(rec.recorded(BUILD, "log/device_op_off.log")).splitlines()
    start = lines.index("Semiconductor Device Operating Points:") + 2
    diodes = [line.split() for line in lines[start : lines.index("", start)]]
    head, title, (first, _), footer = _recording()
    text = "\n".join(
        [
            *head[:-1],
            "                        --- Diodes ---",
            *_kept(diodes, [0]),
            "",
            title,
            *_kept(first, range(5)),
            *footer,
        ]
    )
    return text + "\n", _expected((diodes, [0]), (first, range(5)))


@pytest.mark.parametrize("made", [_six, _two_sections], ids=["six", "two_sections"])
def test_a_table_past_its_first_empty_line_is_read_whole(tmp_path: Path, made: Callable):
    text, expected = made()
    log = _write(tmp_path / "made.log", text)
    assert read_device_op_points(log, strict=True) == expected
    assert _decoded_section(tmp_path, log)["value"] == expected


def test_a_later_line_shaped_as_a_row_of_the_last_group_is_not_read(tmp_path: Path):
    """Four devices and a made line after the footer with four numbers after
    its key: past the table, it is not a row whatever the count."""
    group = _recording()[2][0]
    text = _made([(group, range(4))]) + "Vnoise: 1.0 2.0 3.0 4.0\n"
    log = _write(tmp_path / "four.log", text)
    expected = _expected((group, range(4)))
    assert read_device_op_points(log, strict=True) == expected
    assert read_device_op_points(log) == expected


def test_a_word_in_place_of_a_number_inside_the_table_still_fails_strictly(tmp_path: Path):
    """Guards the strict check: bounding the table must not drop it."""
    text = _made([(_recording()[2][0], range(4))])
    row = next(line for line in text.splitlines() if line.startswith("Gm:"))
    words = row.split()
    bad = f"{words[0]:<10}" + "".join(f"{w:>12}" for w in [*words[1:4], "n/a"])
    log = _write(tmp_path / "bad.log", text.replace(row, bad))
    with pytest.raises(ResultError, match=r"^Device operating-point field 'Gm' is not numeric$"):
        read_device_op_points(log, strict=True)
    section = _decoded_section(tmp_path, log)
    assert section["status"] == "error"
    assert "Device operating-point field 'Gm' is not numeric" in section["error"]["message"]


def test_a_log_with_no_table_reads_empty(tmp_path: Path):
    """Guards the bound on a log with no header: nothing is read, and the
    decoded section is absent rather than failed."""
    text = read_spice_text(rec.recorded(BUILD, "log/mos_charges_ac.log"))
    log = _write(tmp_path / "none.log", text)
    assert read_device_op_points(log, strict=True) == {}
    assert _decoded_section(tmp_path, log)["status"] == "absent"
