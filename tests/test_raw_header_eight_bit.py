"""A results file's header holding a byte that is not UTF-8 is read as a deck of
the same bytes is.

ngspice copies a deck's first line into the raw after ``Title:`` and into its
log after ``Circuit:``, byte for byte, so a deck saved in an 8-bit code page
(``* Schaltung für Test`` in Windows-1252) leaves a raw whose header is not
UTF-8. LTspice XVII writes 0xBD in the ``Plotname`` of a stepped noise
analysis (recorded: ``raw/layout_grid_text_noise_*``). Every reader of a
header's text reads it with the rule ``encoding.decode_spice_bytes_strictly``
applies to a deck: UTF-8 where the whole header is, else every byte as
Windows-1252 reads it (``encoding.eight_bit_codec``).

The fixtures are ngspice's own raws from ``tests/fixtures/ngspice_runs/`` with
the title line (and, where a test says so, a variable name) rewritten to the
8-bit bytes such a deck leaves.
"""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.encoding import (
    WHOLE_BYTE_CP1252,
    decode_spice_bytes_strictly,
    eight_bit_reading_note,
)
from ltspice_mcp.lib.raw_header import (
    RawHeaderError,
    RawLimitError,
    RawLimits,
    first_plot_names,
    preflight_raw,
)
from ltspice_mcp.lib.raw_parser import (
    _first_header_fields,
    _read_plot_header,
    first_plot_shape,
    raw_writer_command,
)
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched, terminal_experiment

_RUNS = Path(__file__).parent / "fixtures" / "ngspice_runs"

#: The first line of a deck saved in Windows-1252, as ngspice copies it
#: (lower case) into the raw and the log.
_TITLE = b"* schaltung f\xfcr test"
_TITLE_TEXT = "* schaltung für test"

#: A variable name holding a byte above 0x7F, as a node name from such a deck.
_NAME = b"i(v\xe41)"
_NAME_TEXT = "i(vä1)"

_LIMITS = RawLimits(2_000_000, 64_000, 16_000, 16, 128, 10_000, 2_000_000)


def _with_title(source: bytes, title: bytes = _TITLE) -> bytes:
    _, rest = source.split(b"\n", 1)
    return b"Title: " + title + b"\n" + rest


def _stage_op(work_dir: Path, *, log_from: str = "op_device_params") -> Path:
    """ngspice's operating-point raw with the 8-bit title, beside its log with
    the same title after ``Circuit:`` (or, with ``log_from``, another run's log
    unchanged)."""
    raw = work_dir / "u.raw"
    raw.write_bytes(_with_title((_RUNS / "op_device_params.raw").read_bytes()))
    log = (_RUNS / f"{log_from}.log").read_bytes()
    if log_from == "op_device_params":
        log = re.sub(rb"(?m)^Circuit:.*$", b"Circuit: " + _TITLE, log)
    raw.with_suffix(".log").write_bytes(log)
    return raw


def _stage_dc(work_dir: Path, *, name: bytes | None = None) -> Path:
    """ngspice's DC sweep raw with the 8-bit title, and with ``name`` in place
    of its ``i(v1)`` variable when given."""
    data = _with_title((_RUNS / "dc_current_only.raw").read_bytes())
    if name is not None:
        data = data.replace(b"\ti(v1)\t", b"\t" + name + b"\t", 1)
    raw = work_dir / "dc.raw"
    raw.write_bytes(data)
    return raw


def _codes(reply: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {o["code"]: o for o in reply.get("observations", [])}


def _source(raw: Path) -> list[dict[str, Any]]:
    return [{"path": str(raw), "label": "run", "dialect": "ngspice"}]


# --------------------------------------------------------------------------
# Every route reads the results
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_route_reads_a_raw_whose_title_is_8_bit(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage_op(work_dir)
    plain = work_dir / "plain" / "u.raw"  # the recording as ngspice wrote it
    plain.parent.mkdir()
    shutil.copyfile(_RUNS / "op_device_params.raw", plain)
    value = {"key": "v", "metric": "value", "expr": "v(@m1[vth])"}
    summary = {"key": "s", "metric": "summary"}

    expected = await dispatched(
        state_no_sim, "analyze_results", sources=_source(plain), recipes=[value]
    )
    read = await dispatched(
        state_no_sim, "analyze_results", sources=_source(raw), recipes=[value, summary]
    )
    assert "error" not in read["results"]["v"], read
    assert read["results"]["v"]["values"] == expected["results"]["v"]["values"]
    assert read["results"]["s"].get("values"), read
    assert "eight_bit_names" not in _codes(read)

    signals = await dispatched(
        state_no_sim,
        "inspect",
        queries=[{"kind": "results", "view": "signals", "path": str(raw), "dialect": "ngspice"}],
    )
    [answer] = signals["results"]
    names = {s["name"] for s in answer["data"]["signals"]}
    assert {"v(@m1[vth])", "@m1[gm]", "i(@m1[id])"} <= names, signals

    api = SyncApi(state_no_sim)
    by_api = await asyncio.to_thread(api.analyze_results, sources=_source(raw), recipes=[value])
    assert by_api["results"]["v"]["values"] == expected["results"]["v"]["values"]
    loaded = await asyncio.to_thread(api.load_raw, raw, dialect="ngspice")
    assert loaded.trace("v(@m1[vth])").tolist() == (
        await asyncio.to_thread(api.load_raw, plain, dialect="ngspice")
    ).trace("v(@m1[vth])").tolist()
    assert not loaded.observations

    swept = _stage_dc(work_dir)
    plot = await dispatched(
        state_no_sim, "plot_waveform", path=str(swept), dialect="ngspice", signals=["i(v1)"]
    )
    assert "error" not in plot, plot
    assert not plot.get("observations"), plot


def test_the_raw_with_its_own_log_agrees_and_another_runs_log_is_withheld(tmp_path: Path):
    own_dir = tmp_path / "own"
    own_dir.mkdir()
    own = _stage_op(own_dir)
    decoded = rec.decode_file(own, own_dir, producing="ngspice", log=own.with_suffix(".log"))
    assert decoded.logs.pairing.status == "agrees"

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = _stage_op(other_dir, log_from="op_source_stepping")
    decoded = rec.decode_file(other, other_dir, producing="ngspice", log=other.with_suffix(".log"))
    assert decoded.logs.pairing.status == "other_run"


@pytest.mark.asyncio
async def test_a_route_withholds_another_runs_log_beside_a_raw_whose_title_is_8_bit(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage_op(work_dir, log_from="op_source_stepping")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=_source(raw),
        recipes=[{"key": "s", "metric": "summary"}],
    )
    assert "log_of_another_run" in _codes(reply), reply


# --------------------------------------------------------------------------
# The readers agree, with the deck rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize("title", [_TITLE, "* schaltung für test".encode(), b"* plain ascii"])
def test_every_header_reader_gives_the_text_a_deck_of_the_same_bytes_gives(
    title: bytes, tmp_path: Path
):
    raw = tmp_path / "x.raw"
    data = _with_title((_RUNS / "dc_current_only.raw").read_bytes(), title)
    data = data.replace(b"\ti(v1)\t", b"\t" + _NAME + b"\t", 1)
    raw.write_bytes(data)
    header = data[: data.index(b"Binary:")]
    deck_text, _ = decode_spice_bytes_strictly(header)
    deck_title = deck_text.splitlines()[0].removeprefix("Title: ")
    deck_names = [line.split("\t")[2] for line in deck_text.splitlines() if line.startswith("\t")]

    [plot] = preflight_raw(raw, limits=_LIMITS, dialect="ngspice").plots
    assert dict(plot.fields)["Title"] == deck_title
    assert [v.name for v in plot.variables] == deck_names
    assert first_plot_names(raw, limits=_LIMITS, dialect="ngspice")[0] == deck_title
    assert (_first_header_fields(raw) or {})["title"] == deck_title
    shape = first_plot_shape(raw)
    assert shape is not None and list(shape.variables) == deck_names
    with raw.open("rb") as handle:
        assert list(_read_plot_header(handle, 0, 1).variables) == deck_names
    assert raw_writer_command(raw) is None  # ngspice 43 names no Command


_RECORDED = Path(__file__).parent / "fixtures" / "ltspice_recorded"


def test_a_recorded_plot_name_written_in_windows_1252_reads_as_written():
    """LTspice XVII writes the noise plot's name with a Windows-1252 byte
    (``Hz\\xbd``); it reads as the supported plot that name spells."""
    raw = _RECORDED / "ltspice17" / "raw" / "layout_grid_text_noise_no.raw"
    [plot] = preflight_raw(raw, limits=_LIMITS, dialect="ltspice").plots
    assert plot.plot_name == "Noise Spectral Density - (V/Hz½ or A/Hz½)"
    assert first_plot_names(raw, limits=_LIMITS, dialect="ltspice")[0] == "* rc noise"


# --------------------------------------------------------------------------
# What a reply says of the 8-bit reading
# --------------------------------------------------------------------------

_NOTE = eight_bit_reading_note(_NAME, WHOLE_BYTE_CP1252, of="results file's header")


@pytest.mark.asyncio
async def test_a_trace_name_read_as_8_bit_text_is_said_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage_dc(work_dir, name=_NAME)
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=_source(raw),
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observed = _codes(reply)["eight_bit_names"]
    assert observed["detail"] == _NOTE
    assert observed["evidence"]["names"] == [_NAME_TEXT]

    plot = await dispatched(
        state_no_sim, "plot_waveform", path=str(raw), dialect="ngspice", signals=[_NAME_TEXT]
    )
    assert "error" not in plot, plot
    assert _codes(plot)["eight_bit_names"]["detail"] == _NOTE

    signals = await dispatched(
        state_no_sim,
        "inspect",
        queries=[{"kind": "results", "view": "signals", "path": str(raw), "dialect": "ngspice"}],
    )
    [answer] = signals["results"]
    assert _NAME_TEXT in {s["name"] for s in answer["data"]["signals"]}
    assert _codes(answer["data"])["eight_bit_names"]["detail"] == _NOTE

    api = SyncApi(state_no_sim)
    loaded = await asyncio.to_thread(api.load_raw, raw, dialect="ngspice")
    assert loaded.trace(_NAME_TEXT).tolist()
    assert [o["code"] for o in loaded.observations] == ["eight_bit_names"]


@pytest.mark.asyncio
async def test_a_title_read_as_8_bit_text_is_not_said_as_a_decks_is_not(
    state_no_sim: SessionState, work_dir: Path
):
    """A deck read as 8-bit text gives no note, and neither does a raw whose
    only 8-bit text is the title it copied from that deck."""
    raw = _stage_dc(work_dir)
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=_source(raw),
        recipes=[{"key": "s", "metric": "summary"}],
    )
    assert "error" not in reply["results"]["s"], reply
    assert reply["results"]["s"].get("values"), reply
    assert "eight_bit_names" not in _codes(reply), reply


@pytest.mark.asyncio
async def test_runs_whose_names_were_read_as_8_bit_text_are_said_once(
    state_no_sim: SessionState, work_dir: Path
):
    sources = []
    for index in range(3):
        folder = work_dir / f"r{index}"
        folder.mkdir()
        sources.append(
            {"path": str(_stage_dc(folder, name=_NAME)), "label": f"r{index}", "dialect": "ngspice"}
        )
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=sources,
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observed = [o for o in reply.get("observations", []) if o["code"] == "eight_bit_names"]
    assert len(observed) == 1, reply
    assert observed[0]["evidence"]["runs"] == ["r0", "r1", "r2"]
    assert observed[0]["evidence"]["run_count"] == 3


# --------------------------------------------------------------------------
# What is still refused
# --------------------------------------------------------------------------


def _refusal(tmp_path: Path, data: bytes, limits: RawLimits = _LIMITS) -> RawHeaderError:
    raw = tmp_path / "bad.raw"
    raw.write_bytes(data)
    with pytest.raises(RawHeaderError) as caught:
        preflight_raw(raw, limits=limits, dialect="ngspice")
    return caught.value


def test_a_header_holding_nul_is_still_refused(tmp_path: Path):
    _refusal(tmp_path, _with_title((_RUNS / "dc_current_only.raw").read_bytes(), b"* a\x00b"))


def test_a_header_line_longer_than_the_line_budget_is_still_refused(tmp_path: Path):
    data = _with_title((_RUNS / "dc_current_only.raw").read_bytes(), b"* " + b"\xfc" * 300)
    limits = RawLimits(2_000_000, 64_000, 256, 16, 128, 10_000, 2_000_000)
    assert isinstance(_refusal(tmp_path, data, limits), RawLimitError)


def test_a_header_longer_than_the_header_budget_is_still_refused(tmp_path: Path):
    data = _with_title((_RUNS / "dc_current_only.raw").read_bytes(), b"* " + b"\xfc" * 200)
    limits = RawLimits(2_000_000, 160, 16_000, 16, 128, 10_000, 2_000_000)
    assert isinstance(_refusal(tmp_path, data, limits), RawLimitError)


def test_a_header_behind_a_utf8_mark_that_is_not_utf8_names_the_fix(tmp_path: Path):
    data = b"\xef\xbb\xbf" + _with_title((_RUNS / "dc_current_only.raw").read_bytes())
    message = str(_refusal(tmp_path, data))
    assert "not UTF-8" in message
    assert "run the simulation again" in message


# --------------------------------------------------------------------------
# ngspice, live
# --------------------------------------------------------------------------

_DECK = b"* Schaltung f\xfcr Test\nV1 a 0 2\nR1 a b 1k\nR2 b 0 1k\n.op\n.end\n"


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not on PATH")
async def test_an_ngspice_deck_saved_in_windows_1252_runs_and_reads(work_dir: Path):
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    available = detect_simulators(config)
    assert "ngspice" in available, "ngspice is on PATH but detect_simulators did not report it usable"
    state = SessionState.create(config, available)
    (work_dir / "deck.cir").write_bytes(_DECK)
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "cp1252",
            "circuits": [{"path": "deck.cir", "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    assert receipt["status"] == "completed", receipt
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": receipt["job_id"], "label": "run"}],
        recipes=[
            {"key": "a", "metric": "value", "expr": "v(a)"},
            {"key": "b", "metric": "value", "expr": "v(b)"},
        ],
    )
    assert [v["value"]["value"] for v in reply["results"]["a"]["values"]] == [pytest.approx(2.0)], reply
    assert [v["value"]["value"] for v in reply["results"]["b"]["values"]] == [pytest.approx(1.0)], reply
