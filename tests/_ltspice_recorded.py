"""Reading the committed LTspice recordings the way the server reads live output.

Shared by the tests that hold the server's model against
``tests/fixtures/ltspice_recorded``. Everything here goes through the code a
real run goes through: the contained raw/log decoder (run in process), the
schematic editor, the netlist lexer. Nothing is substituted for them.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ltspice_mcp.lib.decoded_log import DecodedLog
from ltspice_mcp.lib.decoded_raw import DecodedRaw
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_types import LogLimits
from ltspice_mcp.lib.netlist_graph import canon_ref
from ltspice_mcp.lib.parsed_artifacts import ParsedArtifacts
from ltspice_mcp.lib.parser_protocol import read_parsed_artifacts
from ltspice_mcp.lib.parser_worker import parse_request
from ltspice_mcp.lib.raw_header import RawLimits
from ltspice_mcp.lib.simulator_build import Producer, reported_build
from ltspice_mcp.lib.spice_lex import SpiceCard, cards_from_path
from ltspice_mcp.lib.spice_lex_views import InstanceLine, read_instance
from tests._recorded_grids import grids
from tests._stand_in_pe import stand_in_windows_program
from tests.ltspice_recorder import (
    FIXTURES,
    INPUTS,
    Build,
    discover_builds,
    load_cases,
    load_manifest,
    raw_header_text,
    recorded_builds,
    unavailable_reason,
)

BUILDS = recorded_builds()
CASES = load_cases()

RAW_LIMITS = RawLimits(4_000_000, 128_000, 32_000, 16, 512, 100_000, 4_000_000)
LOG_LIMITS = LogLimits(1024**2, 65536, 20000, 50000, 2 * 1024**2)


@functools.cache
def manifest(build: str) -> dict[str, Any]:
    return load_manifest(FIXTURES / build)


def generation(build: str) -> str:
    """``current`` or ``xvii``: the server's own split of LTspice builds."""
    return manifest(build)["generation"]


@functools.cache
def launcher(build: str) -> type:
    """spicelib's LTspice class, launching a stand-in for the executable
    ``build`` was recorded with: its file name, and the file version the
    recording read from its version resource.

    Before a run on it has reported its build, the server tells LTspice builds
    apart by that resource (``simulator_build.which_ltspice``), so the
    stand-in carries it and nothing is run. A test that uses this does the
    same on every machine; one that uses spicelib's class as imported gets
    whichever LTspice spicelib found installed. The stand-in lives in a
    folder of this process's own, so parallel workers never write one file.
    """
    from spicelib.simulators.ltspice_simulator import LTspice

    executable = manifest(build)["executable"]
    folder = Path(tempfile.gettempdir()) / "ltspice-mcp-launchers" / str(os.getpid()) / build
    program = stand_in_windows_program(folder / executable["name"], executable["file_version"])
    return type(LTspice.__name__, (LTspice,), {"spice_exe": [str(program)]})


def recorded(build: str, name: str) -> Path:
    """One recorded file: ``recorded("ltspice26", "raw/tran.log")``."""
    return FIXTURES / build / name


def drawing(build: str, case_id: str) -> dict[str, Any]:
    """What a draw case's sheet draws, as ``ltspice_recorder.read_emf`` read it."""
    return json.loads(recorded(build, f"{case_id}.drawn").read_text(encoding="ascii"))


def header_fields(build: str, case_id: str) -> dict[str, list[str]]:
    """A recorded raw's header as the build wrote it: field name to every value it has."""
    fields: dict[str, list[str]] = {}
    for line in raw_header_text(recorded(build, f"{case_id}.raw").read_bytes()).splitlines():
        name, separator, value = line.partition(":")
        if separator and not line.startswith("\t"):
            fields.setdefault(name, []).append(value.strip())
    return fields


def declared_points(build: str, case_id: str) -> int:
    """How many points a recorded raw's header says it holds."""
    return int(header_fields(build, case_id)["No. Points"][0])


def has(build: str, name: str) -> bool:
    return name in {
        output for entry in manifest(build)["cases"].values() for output in entry["outputs"]
    }


@functools.cache
def refused_raws(build: str) -> frozenset[str]:
    """The raws, without ``.raw``, of the grid cells ``build`` refused: a file
    such a build left is not evidence of how it writes the item, so a test
    over every recorded raw leaves them out (``raw/layout_grid_dc_one_param``
    on XVII, whose header the build overwrote)."""
    return frozenset(
        cell.stem
        for table in grids().values()
        for cell in table.cells
        if build in cell.refused and (cell.item == "raw" or cell.item.endswith(".raw"))
    )


#: Stepped XVII text raws of a noise analysis whose plot name holds the byte
#: 0xBD, which the raw header check refuses as an invalid encoding. A test
#: over every stepped raw expects each to be refused, so a fix fails it until
#: the raw leaves this set.
HEADER_REFUSES_CODE_PAGE_PLOT_NAME = frozenset(
    ("ltspice17", f"raw/layout_grid_text_noise_{axis}")
    for axis in ("model", "param", "source", "temp")
)

#: A stepped XVII noise raw that declares 2 points and holds 3 records, which
#: the raw header check refuses at the plot boundary.
HEADER_REFUSES_MORE_RECORDS_THAN_POINTS = frozenset(
    {("ltspice17", "raw/layout_grid_noise_one_model")}
)

#: Every recorded raw the header check refuses, which a test over every
#: stepped raw expects refused.
HEADER_REFUSED = HEADER_REFUSES_CODE_PAGE_PLOT_NAME | HEADER_REFUSES_MORE_RECORDS_THAN_POINTS


def entry(build: str, case_id: str) -> dict[str, Any]:
    return manifest(build)["cases"][case_id]


def installed_counterpart(label: str) -> Build | str:
    """The installed build to hold against the recording ``label``, or why there is none.

    The same major version when it is installed. Otherwise a newer build of
    the same generation stands in for the newest recording of that generation,
    which is how a new release gets compared with the last one recorded.
    """
    if os.environ.get("LTSPICE_MCP_RUN_LTSPICE_INTEGRATION") != "1":
        return "LTspice integration tests are opt-in; set LTSPICE_MCP_RUN_LTSPICE_INTEGRATION=1"
    installed = discover_builds()
    for build in installed:
        if build.label == label:
            return unavailable_reason(build) or build
    newest = max(
        (other for other in BUILDS if generation(other) == generation(label)),
        key=lambda other: int(other.removeprefix("ltspice")),
    )
    if label == newest:
        for build in installed:
            newer = int(build.label.removeprefix("ltspice")) > int(label.removeprefix("ltspice"))
            if build.generation == generation(label) and newer:
                return unavailable_reason(build) or build
    return f"no LTspice build to compare with the {label} recording is installed here"


def cases_of(behaviour: str, *, kind: str | None = None) -> list[str]:
    return [case.case_id for case in CASES.of(behaviour) if kind is None or case.kind == kind]


def per_build(case_ids: list[str]) -> Iterator[tuple[str, str]]:
    """Every (build, case) pair, for ``pytest.mark.parametrize``."""
    for build in BUILDS:
        for case_id in case_ids:
            if case_id in manifest(build)["cases"]:
                yield build, case_id


# --------------------------------------------------------------------------
# Results: the production decode, in process
# --------------------------------------------------------------------------


def parser_request(
    raw: Path | None, log: Path | None, *, producing: str = "ltspice"
) -> dict[str, Any]:
    """The request the server sends its parser process for these sources, as
    the server sends it for a run of the simulator ``producing`` names."""
    return {
        "version": 1,
        "op": "load_raw" if raw is not None else "load_logs",
        "sources": {
            "raw": str(raw.resolve()) if raw is not None else None,
            "log": str(log.resolve()) if log is not None else None,
            "console": None,
        },
        "dialect": None,
        "producing_dialect": producing,
        "limits": {
            "raw": asdict(RAW_LIMITS),
            "log": asdict(LOG_LIMITS),
            "step_rows": 1000,
            "metadata_bytes": 2 * 1024**2,
        },
        "chosen": None,
        "existing_cache_keys": [],
        "check_log_pairing": True,
    }


@dataclass(frozen=True)
class DecodedRun:
    """A recorded run as the server holds one: its raw and what its log says."""

    raw: DecodedRaw
    logs: DecodedLog


def _decode(build: str, case_id: str, scratch: Path, *, raw: bool) -> ParsedArtifacts:
    raw_path = recorded(build, f"{case_id}.raw") if raw else None
    # Another raw a run wrote beside its own (``raw/fra.fra_1``) is read with
    # the run's log, as the server reads a case's other raw. A case whose own
    # name holds a dot (``beside/two.dots``) has its log under that whole name.
    log_path = recorded(build, f"{case_id}.log")
    if not log_path.is_file():
        log_path = recorded(build, f"{case_id.partition('.')[0]}.log")
    return _decode_paths(
        raw_path,
        log_path if log_path.is_file() else None,
        scratch / f"decode-{build}-{case_id.replace('/', '-')}",
    )


def _decode_paths(
    raw_path: Path | None, log_path: Path | None, directory: Path, *, producing: str = "ltspice"
) -> ParsedArtifacts:
    request = parser_request(raw_path, log_path, producing=producing)
    directory.mkdir(parents=True)
    parse_request(request, directory)
    metadata = json.loads((directory / "result.json").read_bytes())
    return read_parsed_artifacts(
        metadata, directory, limits=RAW_LIMITS, require_raw=raw_path is not None, request=request
    )


def decode(build: str, case_id: str, scratch: Path) -> DecodedRun:
    """Decode a recorded run with the decoder the server runs, raising what it raises."""
    parsed = _decode(build, case_id, scratch, raw=True)
    assert parsed.raw is not None
    return DecodedRun(raw=parsed.raw, logs=parsed.logs)


def decode_file(
    raw_path: Path, scratch: Path, *, producing: str = "ltspice", log: Path | None = None
) -> DecodedRun:
    """Decode a results file a test made, with the decoder the server runs, as
    written by the simulator ``producing`` names: with ``log`` as its log, or
    with none."""
    parsed = _decode_paths(raw_path, log, scratch / f"decode-{raw_path.stem}", producing=producing)
    assert parsed.raw is not None
    return DecodedRun(raw=parsed.raw, logs=parsed.logs)


def decode_log(build: str, case_id: str, scratch: Path) -> DecodedLog:
    """Decode the log of a recorded run that left no raw worth reading."""
    return _decode(build, case_id, scratch, raw=False).logs


def operating_point(build: str, case_id: str, scratch: Path) -> dict[str, float]:
    """Every trace of a recorded ``.op`` run, by lower-cased name."""
    raw = decode(build, case_id, scratch).raw
    return {name.lower(): float(raw.get_wave(name, 0)[0]) for name in raw.get_trace_names()}


# --------------------------------------------------------------------------
# Decks and exports: the foundation lexer
# --------------------------------------------------------------------------


def deck_cards(name: str) -> list[SpiceCard]:
    """The cards of an input deck."""
    return cards_from_path(INPUTS / name).cards


def export_text(build: str, case_id: str) -> str:
    return read_spice_text(recorded(build, f"{case_id}.net"))


def export_cards(build: str, case_id: str) -> list[SpiceCard]:
    return cards_from_path(recorded(build, f"{case_id}.net")).cards


def export_instances(build: str, case_id: str) -> dict[str, InstanceLine]:
    """Every component card of a recorded export, by canonical reference."""
    found: dict[str, InstanceLine] = {}
    for card in export_cards(build, case_id):
        if card.kind == "instance" and card.name:
            line = read_instance(card)
            assert line is not None, card.body
            found[canon_ref(card.name)] = line
    return found


# --------------------------------------------------------------------------
# Sheets: the schematic editor, with the symbols LTspice used
# --------------------------------------------------------------------------


def _stock_symbol(name: str, facts: dict[str, Any]) -> str:
    """A symbol file carrying the pins the build's own library gives ``name``."""
    lines = ["Version 4", "SymbolType CELL", f"SYMATTR Prefix {facts['prefix']}"]
    for pin in facts["pins"]:
        lines += [
            f"PIN {pin['x']} {pin['y']} NONE 0",
            f"PINATTR PinName {pin['name']}",
            f"PINATTR SpiceOrder {pin['order']}",
        ]
    return "\n".join(lines) + "\n"


def stage_run(build: str, case_id: str, directory: Path) -> Path:
    """Copy a recorded run's raw, and its log where it has one, into
    ``directory``, and return the raw."""
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / f"{Path(case_id).name}.raw"
    for suffix in (".raw", ".log"):
        if has(build, f"{case_id}{suffix}"):
            shutil.copyfile(recorded(build, f"{case_id}{suffix}"), raw.with_suffix(suffix))
    return raw


def stage_sheet(build: str, case_id: str, directory: Path) -> Path:
    """Copy a recorded sheet into ``directory`` with the symbols LTspice resolved.

    A symbol the recorder placed beside the sheet is copied beside it here. A
    symbol that came from the build's library is written from the pins the
    manifest recorded for it, so the server places the sheet's pins from the
    same symbol LTspice did.
    """
    case = CASES.case(case_id)
    directory.mkdir(parents=True, exist_ok=True)
    sheet = directory / Path(case.source).name
    shutil.copyfile(INPUTS / case.source, sheet)
    for extra in case.extra:
        beside = directory / case.copies[extra]
        beside.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(INPUTS / extra, beside)
    stock = manifest(build)["library"]["symbols"]
    for name, facts in stock.items():
        target = directory / f"{name}.asy"
        if not target.exists():
            target.write_text(_stock_symbol(name, facts), encoding="utf-8", newline="\n")
    return sheet


def producer(build: str) -> Producer:
    """Who ran the recorded ``build``, as its own output names it: the banner
    on LTspice 26's log, the writer in XVII's raw header."""
    case = "raw/save_subckt_names"
    reported = reported_build(recorded(build, f"{case}.log"), recorded(build, f"{case}.raw"))
    assert reported is not None
    return Producer("ltspice", reported, None)
