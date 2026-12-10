"""How the server reads a deck, held against what LTspice did with the same deck.

Every expectation here comes from ``tests/fixtures/ltspice_recorded``: decks
LTspice 26 and LTspice XVII each ran. Most are operating points of a 1 A
current source into one resistor, so the node voltage in the recorded raw is
the resistance LTspice read off the card. The server's value parser, lexer,
lint and arity rules read the same card and have to reach the same answer.
"""

from __future__ import annotations

import asyncio
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib import deck_prep, montecarlo
from ltspice_mcp.lib.component_value import apply_value_to_instance
from ltspice_mcp.lib.connectivity import fold_case
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    LibraryReader,
    relative_data_path_established,
    scan_data_references,
    stage_deck,
)
from ltspice_mcp.lib.encoding import (
    decode_spice_bytes_with_encoding,
    read_spice_text,
    read_spice_text_with_encoding,
    rewrite_codec,
)
from ltspice_mcp.lib.experiment_runner import ExperimentRunner, _saves_observation
from ltspice_mcp.lib.format import parse_spice_value
from ltspice_mcp.lib.hierarchy import SemanticProfile
from ltspice_mcp.lib.hierarchy_expr import evaluate
from ltspice_mcp.lib.instance_targeting import InstanceEdit, apply_edit
from ltspice_mcp.lib.lint_rules import lint_deck
from ltspice_mcp.lib.log_parser import (
    classify_failure_code,
    extract_log_diagnostics,
    parse_measurements,
)
from ltspice_mcp.lib.log_types import MeasurementsOutput
from ltspice_mcp.lib.netlist_diff import read_deck, structural_delta
from ltspice_mcp.lib.netlist_graph import (
    compare_graphs,
    flatten_graph,
    parse_netlist_graph,
    values_equal,
)
from ltspice_mcp.lib.raw_parser import first_plot_traces
from ltspice_mcp.lib.result_observations import parse_requested_outputs, parse_source_amplitudes
from ltspice_mcp.lib.runner_base import deck_requirements
from ltspice_mcp.lib.schematic_ops import netlist_card_value
from ltspice_mcp.lib.services import extract_netlist_info
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.lib.simulator_build import (
    Producer,
    executable_path,
    is_cp1252_ltspice_build,
    which_ltspice,
)
from ltspice_mcp.lib.spice_lex import (
    LTSPICE_26_REFUSAL,
    SpiceCard,
    directive_head,
    emit,
    lex,
    lex_deck,
    lex_for_edit,
)
from ltspice_mcp.lib.spice_lex_ops import value_suffix_sites
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    ModelCard,
    SourceText,
    read_instance,
    read_source_text,
)
from ltspice_mcp.lib.spice_validator import (
    _instance_terminals,
    validate_directive,
    validate_netlist_arity,
    validate_netlist_bias_topology,
    validate_netlist_dangling_nodes,
)
from ltspice_mcp.lib.trace_names import find_trace
from ltspice_mcp.lib.variations import (
    AssignVariation,
    CircuitDeck,
    RandomVariation,
    VariationError,
    expand_variations,
    materialize_variants,
)
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit
from tests import _ltspice_recorded as rec
from tests.conftest import LTSPICE_READER, FakeSim, inspect_whole
from tests.ltspice_recorder import INPUTS
from tests.test_inspect_tools import _run

#: LTspice's reading of a deck's ``.lib`` cards (``deck_staging.library_read``).
LTSPICE_LIBRARIES = LibraryReader("ltspice")

MICRO = "µ"


def deck_text(case_id: str) -> str:
    return read_spice_text(INPUTS / rec.CASES.case(case_id).source)


def lint_input(case_id: str, **options) -> list[dict]:
    """The linter's findings on a recorded input, read in the codec staging
    would write it in, as ``run_experiments`` lints it."""
    path = INPUTS / rec.CASES.case(case_id).source
    text, encoding = read_spice_text_with_encoding(path)
    return lint_deck(text, path, "ltspice", "LTspice", codec=rewrite_codec(encoding), **options)


def resistances(case_id: str) -> dict[str, str]:
    """Each probe node of a suffix deck and the value written on its resistor."""
    values: dict[str, str] = {}
    for card in lex_deck(deck_text(case_id)).cards:
        line = read_instance(card) if card.kind == "instance" else None
        if line is not None and line.ref[:1].upper() == "R":
            values[line.nodes[0].lower()] = line.value or ""
    return values


def ran(build: str, case_id: str) -> bool:
    return rec.entry(build, case_id)["exit_code"] == 0


# --------------------------------------------------------------------------
# Value suffixes
# --------------------------------------------------------------------------

SUFFIX_DECKS = [
    "deck/suffixes",
    "deck/suffix_unknown",
    "deck/suffix_shorthand",
    "deck/suffix_prefix_match",
]

#: Spellings the server's parser refused until it read values as LTspice
#: does: a letter that is no scale suffix, which LTspice skips with what
#: follows it, and the "3k4" shorthand that puts the suffix where the decimal
#: point goes. What LTspice made of each is the recording's to say.
ONCE_REFUSED = frozenset(
    {"2Hz", "3V", "2ohm", "2A", "7x", "5s", "2Ohms", "4H", "6W", "9V1"}
    | {"1k5", "4R7", "2M2", "3u3", "1Meg5"}
)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SUFFIX_DECKS)))
def test_a_value_the_server_parses_is_the_value_ltspice_read(
    build: str, case_id: str, tmp_path: Path
):
    """Scale suffixes in either case, ``M`` against ``Meg``, ``mil``, unit
    tails, the ``1k5`` shorthand, and words that merely begin with a suffix
    (``1MHz`` is a millihertz to LTspice, ``1milli`` a mil)."""
    voltages = rec.operating_point(build, case_id, tmp_path)
    written = resistances(case_id)
    assert len(written) >= 5
    for node, spelling in written.items():
        # A raw stores a node voltage in four bytes.
        assert parse_spice_value(spelling) == pytest.approx(voltages[f"v({node})"], rel=1e-6), (
            spelling
        )


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SUFFIX_DECKS)))
def test_every_reader_of_a_value_that_runs_reads_the_value_ltspice_read(
    build: str, case_id: str, tmp_path: Path
):
    """The equivalence comparison and the Monte Carlo nominal read a value as
    LTspice runs it, so ``4R7`` equals 4.7 and a random rule on it draws
    around 4.7."""
    voltages = rec.operating_point(build, case_id, tmp_path)
    for node, spelling in resistances(case_id).items():
        ran_as = voltages[f"v({node})"]
        assert montecarlo.parse_value(spelling) == pytest.approx(ran_as, rel=1e-6), spelling
        assert values_equal(spelling, repr(ran_as), rtol=1e-6), spelling


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SUFFIX_DECKS)))
def test_a_deck_is_the_same_circuit_with_its_values_written_as_ltspice_ran_them(
    build: str, case_id: str, tmp_path: Path
):
    voltages = rec.operating_point(build, case_id, tmp_path)
    cards = lex(deck_text(case_id)).cards
    for line in map(read_instance, cards):
        if line is not None and line.ref[:1] == "R":
            line.set_value(repr(voltages[f"v({line.nodes[0].lower()})"]))
    comparison = compare_graphs(deck_text(case_id), emit(cards), reader=LTSPICE_READER)
    assert comparison.equivalent, comparison.value_mismatches


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SUFFIX_DECKS)))
def test_a_random_rule_draws_around_the_value_ltspice_ran(
    build: str, case_id: str, tmp_path: Path
):
    voltages = rec.operating_point(build, case_id, tmp_path / "raw")
    path = tmp_path / "deck.cir"
    path.write_text(deck_text(case_id), encoding="utf-8")
    circuit = CircuitDeck("dut", path, deck_text(case_id))
    rule = {"rule": "component", "target": "R*", "tolerance": 1e-9, "distribution": "uniform"}
    variation = RandomVariation.model_validate(
        {"kind": "random", "runs": 1, "seed": 1, "rules": [rule]}
    )
    (case,) = materialize_variants(
        circuit, expand_variations([circuit], [variation]), tmp_path / "out"
    )
    drawn = {
        name.removeprefix("random:component:"): value
        for name, value in case.assignments.items()
        if name.startswith("random:component:")
    }
    assert drawn == {
        line.ref: pytest.approx(voltages[f"v({line.nodes[0].lower()})"], rel=1e-6)
        for line in map(read_instance, lex_deck(deck_text(case_id)).cards)
        if line is not None and line.ref[:1] == "R"
    }


def test_the_spellings_once_refused_are_all_recorded():
    """Each spelling above is in a recorded deck, so the test before this one
    holds the server to LTspice's reading of it."""
    spellings = {
        spelling
        for case_id in SUFFIX_DECKS
        for spelling in resistances(case_id).values()
        if spelling in ONCE_REFUSED
    }
    assert spellings == ONCE_REFUSED


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SUFFIX_DECKS)))
async def test_a_value_the_hierarchy_resolves_is_the_value_ltspice_read(
    build: str, case_id: str, tmp_path: Path, state_no_sim, work_dir: Path
):
    """``inspect(kind="hierarchy")`` reads a resistor's value through the
    expression evaluator, which once took ``4R7`` for 4 followed by a stray 7
    and answered 4.07."""
    voltages = rec.operating_point(build, case_id, tmp_path)
    rows = await hierarchy_rows(state_no_sim, work_dir, case_id)
    resistors = {path: row for path, row in rows.items() if path[0][:1].upper() == "R"}
    assert len(resistors) == len(resistances(case_id))
    for (reference,), row in resistors.items():
        node = row["nodes"][0]["name"].lower()
        assert row["value"]["value"] == pytest.approx(voltages[f"v({node})"], rel=1e-6), (
            reference,
            row["value"]["expression"],
        )


def test_a_digit_after_the_letters_is_declined_inside_an_expression():
    """In braces LTspice's reading of ``1k5`` is not recorded, so the evaluator
    claims no value for it rather than read ``1k`` and a stray 5. The digits of
    an exponent are not after the letters."""

    def ltspice(text: str, **options) -> float:
        return evaluate(text, lambda name: 0.0, simulator="ltspice", ngbehavior=None, **options)

    with pytest.raises(ValueError, match="1k5"):
        ltspice("{1k5}")
    assert ltspice("{2*1k}") == pytest.approx(2000.0)
    assert ltspice("{1e5}") == pytest.approx(1e5)
    assert ltspice("{2.5E3k*2}") == pytest.approx(5e6)
    # A bare element value is held to the same bounds as an expression.
    with pytest.raises(ValueError, match="finite"):
        ltspice("1e999", element_value=True)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_percent_sign_is_an_error_to_26_and_a_hundredth_to_xvii(build: str, tmp_path: Path):
    with pytest.raises(ValueError, match="Cannot parse"):
        parse_spice_value("8%")
    if rec.generation(build) == "xvii":
        assert rec.operating_point(build, "deck/suffix_percent", tmp_path)["v(n01)"] == (
            pytest.approx(0.08)
        )
    else:
        assert rec.entry(build, "deck/suffix_percent")["exit_code"] == 1


def flagged_as_milli(case_id: str) -> set[str]:
    return {
        token
        for finding in lint_input(case_id)
        if finding["rule_id"] == "suffix-mega-milli"
        for token in finding["evidence"]["tokens"]
    }


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_mega_or_milli_lint_flags_each_capital_m_ltspice_read_as_milli(
    build: str, tmp_path: Path
):
    """``1M`` is a milliohm, and so are ``1MHz`` and ``2M2``: the letters after
    the M do not turn it into mega. ``1MEG`` and ``1MIL`` are not milli and are
    left alone."""
    flagged: set[str] = set()
    read_as_milli: set[str] = set()
    for case_id in SUFFIX_DECKS:
        flagged |= flagged_as_milli(case_id)
        voltages = rec.operating_point(build, case_id, tmp_path / case_id.replace("/", "-"))
        for node, spelling in resistances(case_id).items():
            mantissa = spelling.partition("M")[0]
            if "M" in spelling and mantissa.replace(".", "").isdigit():
                milli = voltages[f"v({node})"] == pytest.approx(float(mantissa) * 1e-3, rel=1e-6)
                if milli or spelling == "2M2":  # 2M2 is 2.2 milli
                    read_as_milli.add(spelling)
    assert read_as_milli == {"1M", "1MHz", "2M2"}
    assert flagged == read_as_milli


# --------------------------------------------------------------------------
# Deck encoding
# --------------------------------------------------------------------------

#: Each micro-sign deck: the codec it is stored in, and whether a build that
#: decodes a deck as cp1252 still sees a micro sign in it.
MICRO_DECKS = {
    "deck/micro_cp1252": ("cp1252", True),
    "deck/micro_utf8": ("utf-8", False),
    "deck/micro_utf8_bom": ("utf-8-sig", False),
    "deck/micro_utf16le_bom": ("utf-16-le", True),
    "deck/micro_utf16le": ("utf-16-le", True),
    "deck/greek_mu_utf8": ("utf-8", False),
}


@pytest.mark.parametrize(("case_id", "codec"), [(k, v[0]) for k, v in MICRO_DECKS.items()])
def test_each_micro_sign_deck_is_detected_in_the_codec_it_is_stored_in(case_id: str, codec: str):
    data = (INPUTS / rec.CASES.case(case_id).source).read_bytes()
    text, detected = decode_spice_bytes_with_encoding(data)
    assert detected == codec
    (site,) = value_suffix_sites(lex(text).cards)
    assert site.micro
    assert site.token in (f"1{MICRO}", "1μ")


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(list(MICRO_DECKS))))
def test_a_cp1252_reader_loses_a_utf8_micro_sign_and_nothing_else(
    build: str, case_id: str, tmp_path: Path
):
    """LTspice XVII reads ``1µ`` stored as UTF-8 as 1: a million times too
    large, with no diagnostic. It reads cp1252 and UTF-16 correctly, and
    LTspice 26 reads every encoding correctly. The server folds the sign to
    ``u`` for exactly the builds it calls cp1252 readers."""
    manifest = rec.manifest(build)
    cp1252_reader = is_cp1252_ltspice_build(manifest["reported_build"])
    # The executable, before any run on it, gives the same answer as its runs.
    found = which_ltspice(executable_path(rec.launcher(build)), None)
    assert found is not None and found.before_24 == cp1252_reader
    assert cp1252_reader == (rec.generation(build) == "xvii")
    survives_cp1252 = MICRO_DECKS[case_id][1]
    expected = 1e-6 if survives_cp1252 or not cp1252_reader else 1.0
    assert rec.operating_point(build, case_id, tmp_path)["v(a)"] == pytest.approx(expected)
    # Not a line of the log says the suffix was dropped.
    log = rec.recorded(build, f"{case_id}.log").read_bytes().lower()
    assert b"error" not in log
    assert b"warning" not in log


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_ascii_u_the_server_folds_to_is_micro_to_every_build(build: str, tmp_path: Path):
    voltages = rec.operating_point(build, "deck/suffixes", tmp_path)
    written = {spelling: node for node, spelling in resistances("deck/suffixes").items()}
    assert voltages[f"v({written['1u']})"] == pytest.approx(1e-6)
    assert voltages[f"v({written['1U']})"] == pytest.approx(1e-6)


@pytest.mark.parametrize(
    ("build", "case_id"),
    list(rec.per_build(["deck/section_sign_utf8", "deck/section_sign_cp1252"])),
)
def test_a_section_sign_marks_where_an_instance_name_starts(
    build: str, case_id: str, tmp_path: Path
):
    """``R§Load`` is the resistor ``Load``: LTspice names its current
    ``I(Load)``, dropping the element letter and the marker, in either
    encoding of the deck."""
    traces = rec.operating_point(build, case_id, tmp_path)
    assert traces["v(a)"] == pytest.approx(1000.0)
    assert set(traces) == {"v(a)", "i(i1)", "i(load)"}


SECTION_SIGN_DECKS = ["deck/section_sign_utf8", "deck/section_sign_cp1252"]


def variant_values(text: str, path: Path, target: str, scratch: Path) -> dict[str, str]:
    """Each instance's value in the case deck one assignment of ``target`` writes."""
    circuit = CircuitDeck("dut", path, text)
    variation = AssignVariation(kind="assign", assign={target: ["2k"]})
    (case,) = materialize_variants(circuit, expand_variations([circuit], [variation]), scratch)
    return {
        line.ref: line.value or "" for line in map(read_instance, lex(case.text).cards) if line
    }


def drawn_for(text: str, path: Path, target: str, scratch: Path) -> list[str]:
    """The references a random component rule on ``target`` draws for."""
    circuit = CircuitDeck("dut", path, text)
    rule = {"rule": "component", "target": target, "tolerance": 0.1}
    variation = RandomVariation.model_validate(
        {"kind": "random", "runs": 1, "seed": 1, "rules": [rule]}
    )
    (case,) = materialize_variants(circuit, expand_variations([circuit], [variation]), scratch)
    prefix = "random:component:"
    return sorted(
        name.removeprefix(prefix) for name in case.assignments if name.startswith(prefix)
    )


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SECTION_SIGN_DECKS)))
@pytest.mark.parametrize("for_ngspice", [False, True], ids=["ltspice", "ngspice"])
def test_a_part_exported_with_a_section_sign_is_a_target_by_its_names(
    build: str, case_id: str, for_ngspice: bool, tmp_path: Path
):
    """A variation names ``R§Load`` as the sheet does (``Load``), as LTspice's
    results do (``I(Load)``, recorded), as the export does (``R§Load``) or as
    ``verify_circuit`` reports it (``RLoad``), on either simulator's copy of
    the deck: ngspice's has the marker taken out and records the name it
    took it out of (``spice_lex_ops.exported_names``)."""
    assert "i(load)" in rec.operating_point(build, case_id, tmp_path / "raw")
    export = tmp_path / "load.net"
    export.write_bytes((INPUTS / rec.CASES.case(case_id).source).read_bytes())
    _stem, data = deck_prep._read_export(export, for_ngspice=for_ngspice)
    text = decode_spice_bytes_with_encoding(data)[0]
    (load,) = [
        line.ref
        for line in map(read_instance, lex(text).cards)
        if line and line.nodes == ["a", "0"]
    ]
    names = ["R§Load", "RLoad", "Load", "load"]
    for index, target in enumerate(names):
        values = variant_values(text, export, target, tmp_path / str(index))
        assert values == {"I1": "1", load: "2k"}, target
        assert drawn_for(text, export, target, tmp_path / f"random{index}") == [load], target


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_sheet_run_on_ngspice_takes_a_target_by_each_name_of_its_part(
    build: str, work_dir: Path
):
    """``run_experiments`` on ngspice, over the sheet exported as ``R§Load``
    (``export/load_name_op``): each of the part's names sets the part ngspice
    runs, which then draws the current the new value gives (1 V across 1k and
    4k in parallel)."""
    from tests._fake_netlister import install_fixed_exporter
    from tests.conftest import terminal_experiment

    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    state = SessionState.create(config, detect_simulators(config))
    assert "ngspice" in state.available_simulators
    install_fixed_exporter(state, rec.export_text(build, "export/load_name_op"))
    sheet = work_dir / "load_name_op.asc"
    sheet.write_bytes((INPUTS / "export" / "load_name_op.asc").read_bytes())

    for index, target in enumerate(["R§Load", "RLoad", "Load", "load"]):
        receipt = asyncio.run(
            terminal_experiment(
                state,
                {
                    "request_id": f"names-{build}-{index}",
                    "circuits": [{"path": str(sheet), "id": "sheet"}],
                    "variations": [{"kind": "assign", "assign": {target: ["4k"]}}],
                    "execution": {"simulator": "ngspice", "wait_s": 90},
                    "analyze": {"recipes": [{"metric": "value", "key": "i", "expr": "I(V1)"}]},
                },
            )
        )
        assert receipt["status"] == "completed", (target, receipt)
        (row,) = receipt["analysis"]["result"]["results"]["i"]["values"]
        assert abs(row["value"]["value"]) == pytest.approx(1.25e-3, rel=1e-6), (target, row)


def test_a_name_holding_two_section_signs_is_one_name_without_them(tmp_path: Path):
    """Every route that names an instance without its marker drops each ``§``:
    the ngspice copy of the deck, a variation's target on LTspice's copy, and
    the netlist comparison. Where LTspice itself puts a second ``§`` is not
    recorded; these are the server's own names, which must agree."""
    text = "* two signs\nV1 a 0 1\nR§a§b a 0 1k\n.op\n.end\n"
    export = tmp_path / "two.net"
    export.write_text(text, encoding="utf-8")
    _stem, data = deck_prep._read_export(export, for_ngspice=True)
    ngspice = decode_spice_bytes_with_encoding(data)[0]
    (ngspice_name,) = [
        line.ref for line in map(read_instance, lex(ngspice).cards) if line and line.ref != "V1"
    ]
    assert ngspice_name == "Rab"
    # The name the ngspice copy gives the part is a target on LTspice's copy.
    assert variant_values(text, export, ngspice_name, tmp_path / "assign") == {
        "V1": "1",
        "R§a§b": "2k",
    }
    assert drawn_for(text, export, ngspice_name, tmp_path / "random") == ["R§a§b"]
    # And the comparison pairs the two copies' parts by that name.
    comparison = compare_graphs(text, ngspice, reader=LTSPICE_READER)
    assert comparison.equivalent, comparison
    assert not comparison.renamed, comparison


def test_a_target_two_parts_answer_to_is_refused_where_a_comparison_pairs_by_exact_name(
    tmp_path: Path,
):
    """In a deck holding ``RLoad`` and LTspice's ``R§Load``, the target
    ``RLoad`` names both parts, since the deck an ngspice run reads calls
    both ``RLoad``; a comparison of two such decks pairs ``RLoad`` with the
    part written ``RLoad`` and reports its change under that name."""
    text = deck_text("deck/section_sign_utf8").replace(".op", "RLoad a 0 3k\n.op")
    with pytest.raises(VariationError) as exc:
        variant_values(text, tmp_path / "load.cir", "RLoad", tmp_path / "out")
    assert exc.value.code == "ambiguous_target"
    changed = text.replace("RLoad a 0 3k", "RLoad a 0 4k")
    comparison = compare_graphs(text, changed, reader=LTSPICE_READER)
    assert [m.ref for m in comparison.value_mismatches] == ["RLoad"]
    assert not comparison.ambiguous


def test_a_name_two_parts_answer_to_is_refused(tmp_path: Path):
    """``RLoad`` is both a part and the other name of ``R§Load``, which an
    ngspice copy would also call ``RLoad``: no target can mean one of them."""
    text = deck_text("deck/section_sign_utf8").replace(".op", "RLoad a 0 3k\n.op")
    path = tmp_path / "load.cir"
    with pytest.raises(VariationError) as exc:
        variant_values(text, path, "RLoad", tmp_path / "out")
    assert exc.value.code == "ambiguous_target"
    with pytest.raises(VariationError) as exc:
        drawn_for(text, path, "RLoad", tmp_path / "random")
    assert exc.value.code == "ambiguous_target"
    assert variant_values(text, path, "Load", tmp_path / "load")["R§Load"] == "2k"
    assert drawn_for(text, path, "R*", tmp_path / "glob") == ["RLoad", "R§Load"]


#: The bytes cp1252 gives no character, each with the letter that follows it
#: in a node name of ``deck/bytes_in_node_names``.
UNDEFINED_IN_CP1252 = {0x81: "a", 0x8D: "b", 0x8F: "c", 0x90: "d", 0x9D: "e"}

#: Bytes cp1252 does define, which both builds read as the control character
#: of the same number all the same: an 8-bit deck is Latin-1 to LTspice. The
#: server reads the cp1252 character, so a name holding one is not the name
#: the build saved.
READ_AS_CP1252_BY_THE_SERVER_ONLY = {0x80: ("f", "€"), 0x93: ("g", "“")}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_byte_cp1252_leaves_undefined_is_read_as_each_build_reads_it(build: str, tmp_path: Path):
    """A deck that is not UTF-8 is read a byte at a time by both builds, each
    byte the character of the same number. XVII saves a node named with one;
    LTspice 26 takes no control character in a name and echoes the card it
    refuses, in UTF-8. Either way the name is on record, and for the five
    bytes cp1252 lacks the server reads the same one."""
    case_id = "deck/bytes_in_node_names"
    nodes: set[str] = set()
    for card in lex_deck(deck_text(case_id)).cards:
        line = read_instance(card) if card.kind == "instance" else None
        if line is not None:
            nodes.update(line.nodes)
    assert "�" not in "".join(nodes)
    if rec.generation(build) == "xvii":
        saved = set(rec.operating_point(build, case_id, tmp_path))

        def read_by_the_build(name: str) -> bool:
            return f"v({name})" in saved
    else:
        assert not ran(build, case_id)
        log = rec.recorded(build, f"{case_id}.log").read_bytes()
        assert b"Expected node name here." in log

        def read_by_the_build(name: str) -> bool:
            return f" {name} ".encode() in log

    for byte, letter in UNDEFINED_IN_CP1252.items():
        name = f"n{chr(byte)}{letter}"
        assert read_by_the_build(name)
        assert name in nodes
    for byte, (letter, as_cp1252) in READ_AS_CP1252_BY_THE_SERVER_ONLY.items():
        assert read_by_the_build(f"n{chr(byte)}{letter}")
        assert f"n{as_cp1252}{letter}" in nodes


def test_every_node_name_holding_a_control_byte_is_named_before_the_run():
    """Each node of ``deck/bytes_in_node_names`` holding a byte from 0x80 to
    0x9F is a lint warning, whichever of the two readings the server shows,
    and its ``saved_as`` is the name XVII saved (LTspice 26 refused them)."""
    findings = [
        finding
        for finding in lint_input("deck/bytes_in_node_names")
        if finding["rule_id"] == "node-control-byte-ltspice"
    ]
    saved = {finding["evidence"]["saved_as"] for finding in findings}
    expected = {
        *(f"n{chr(byte)}{letter}" for byte, letter in UNDEFINED_IN_CP1252.items()),
        *(
            f"n{chr(byte)}{letter}"
            for byte, (letter, _) in READ_AS_CP1252_BY_THE_SERVER_ONLY.items()
        ),
    }
    assert saved == {name.encode("unicode_escape").decode("ascii") for name in expected}
    assert {finding["severity"] for finding in findings} == {"warning"}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_byte_85_in_a_comment_ends_the_line_for_ltspice_26_alone(build: str, tmp_path: Path):
    """85 is an ellipsis in cp1252 and the next-line control in Latin-1, and
    it is half of many double-byte characters. LTspice 26 ends the comment
    there, and what follows is a card: the deck has a third resistor. XVII
    reads one comment. The server reads it as XVII does, so on LTspice 26 the
    circuit it describes is not the one that ran; the linter says so unless
    the session's LTspice is known to be XVII."""
    case_id = "deck/byte_85_in_comment"
    traces = set(rec.operating_point(build, case_id, tmp_path))
    assert ("i(r3)" in traces) == (rec.generation(build) != "xvii")
    cards = lex_deck(deck_text(case_id)).cards
    assert {card.name for card in cards if card.kind == "instance"} == {"V1", "R1", "R2"}
    xvii = rec.generation(build) == "xvii"
    findings = lint_input(
        case_id, cp1252_reader=rec.manifest(build)["reported_build"] if xvii else None
    )
    if xvii:
        assert findings == []
    else:
        (finding,) = findings
        assert finding["rule_id"] == "byte-85-ltspice"
        assert finding["at"]["line"] == 5
        assert finding["evidence"]["read_as_cards"] == ["R3 b 0 1k"]


# --------------------------------------------------------------------------
# Deck structure
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
class TestDeckStructure:
    """How a deck's lines are read. Each deck would give another voltage, or
    fail, were the line in question read the other way."""

    def voltage(self, build: str, case_id: str, scratch: Path, node: str = "a") -> float:
        return rec.operating_point(build, case_id, scratch)[f"v({node})"]

    def cards(self, case_id: str):
        return lex(deck_text(case_id)).cards

    @pytest.mark.parametrize("case_id", ["deck/comment_semicolon", "deck/comment_dollar"])
    def test_text_after_a_comment_character_is_not_the_value(
        self, build: str, case_id: str, tmp_path: Path
    ):
        assert self.voltage(build, case_id, tmp_path) == pytest.approx(1000.0)
        (resistor,) = [c for c in self.cards(case_id) if c.name == "R1"]
        line = read_instance(resistor)
        assert line is not None
        assert line.value == "1k"

    @pytest.mark.parametrize(
        "case_id", ["deck/comment_then_continuation", "deck/comment_in_model_parens"]
    )
    def test_a_comment_ends_at_the_end_of_its_line(self, build: str, case_id: str, tmp_path: Path):
        """The diode's ``n=2`` is on the ``+`` line after a ``;`` comment, which
        follows the parameters outside the card's parentheses or inside them.
        Read, it doubles the diode's drop at 1 mA from about 0.65 V to 1.31 V:
        the comment ends at the end of its line, and the card goes on."""
        assert self.voltage(build, case_id, tmp_path) == pytest.approx(1.3102, abs=1e-3)
        (model,) = [card for card in self.cards(case_id) if card.kind == "model"]
        assert ModelCard.from_card(model).params == {"is": "1e-14", "n": "2"}
        assert not [f for f in lint_input(case_id) if f["severity"] == "error"]

    @pytest.mark.parametrize(
        ("case_id", "node"),
        [("deck/dollar_inside_a_name", "N$1"), ("deck/dollar_leading_a_name", "$N_0001")],
    )
    def test_a_dollar_sign_in_a_word_is_part_of_the_word(
        self, build: str, case_id: str, node: str, tmp_path: Path
    ):
        """PSpice and OrCAD name nets ``N$1`` and ``$N_0001``. Both builds read
        each as a node: the source's ampere through 1k gives 1000 V on it. Only a
        ``$`` that stands alone begins a comment (``deck/comment_dollar``)."""
        assert self.voltage(build, case_id, tmp_path, node.lower()) == pytest.approx(1000.0)
        lines = {
            line.ref: line for line in map(read_instance, self.cards(case_id)) if line is not None
        }
        assert (lines["I1"].nodes, lines["R1"].nodes) == (["0", node], [node, "0"])
        assert (lines["I1"].value, lines["R1"].value) == ("1", "1k")
        assert not [f for f in lint_input(case_id) if f["severity"] == "error"]

    def test_the_first_line_is_a_title_even_when_it_reads_as_a_card(
        self, build: str, tmp_path: Path
    ):
        # Line 1 is "I1 0 a 5"; read as a card it would duplicate I1.
        assert self.voltage(build, "deck/title_card", tmp_path) == pytest.approx(1000.0)
        kept = lex_deck(deck_text("deck/title_card")).cards
        assert [card.body for card in kept if card.name == "I1"] == ["I1 0 a 1"]

    def test_the_first_line_is_a_title_even_when_it_reads_as_a_directive(self, build: str):
        """Line 1 is ``.param r=2k``. LTspice does not define ``r`` from it, so
        the resistor that uses ``{r}`` fails the run; the server's checks must
        not count the line as a directive either."""
        assert not ran(build, "deck/title_directive")
        kept = lex_deck(deck_text("deck/title_directive")).cards
        assert not [card for card in kept if card.kind == "param"]

    def test_cards_after_end_are_not_read(self, build: str, tmp_path: Path):
        # A second resistor after .end would halve the voltage.
        assert self.voltage(build, "deck/after_end", tmp_path) == pytest.approx(1000.0)
        (after,) = [c for c in self.cards("deck/after_end") if c.name == "R2"]
        assert after.trailing
        assert [c.name for c in lex_deck(deck_text("deck/after_end")).cards if c.name] == [
            "I1",
            "R1",
        ]

    def test_a_continuation_joins_across_a_comment_and_a_blank_line(
        self, build: str, tmp_path: Path
    ):
        assert self.voltage(build, "deck/continuation", tmp_path, "a") == pytest.approx(1000.0)
        assert self.voltage(build, "deck/continuation", tmp_path / "b", "b") == pytest.approx(
            2000.0
        )
        values = {
            line.ref: line.value
            for line in map(read_instance, self.cards("deck/continuation"))
            if line is not None
        }
        assert (values["R1"], values["I2"]) == ("1k", "1")

    @pytest.mark.parametrize("case_id", ["deck/crlf", "deck/no_end", "deck/case_insensitive"])
    def test_line_endings_a_missing_end_and_case_change_nothing(
        self, build: str, case_id: str, tmp_path: Path
    ):
        node = "node" if case_id == "deck/case_insensitive" else "a"
        assert self.voltage(build, case_id, tmp_path, node) == pytest.approx(1000.0)

    async def test_gnd_is_ground_at_the_top_level_and_inside_a_subcircuit(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """``R1 a gnd 1k`` carries the whole ampere to ground, and so does the
        same resistor inside a subcircuit: ``gnd`` is node 0 everywhere, except
        in a subcircuit that names a port ``gnd``, where it is that port."""
        voltages = rec.operating_point(build, "deck/gnd_alias", tmp_path)
        assert voltages["v(a)"] == pytest.approx(1000.0)
        assert voltages["v(b)"] == pytest.approx(1000.0)
        # Through the subcircuit's 1k to its gnd port, then 1k more to ground.
        assert voltages["v(c)"] == pytest.approx(2000.0)
        assert voltages["v(mid)"] == pytest.approx(1000.0)
        rows = await hierarchy_rows(state_no_sim, work_dir, "deck/gnd_alias")
        for instance in (("R1",), ("X1", "R1")):
            ground = rows[instance]["nodes"][1]
            # A node at the top level has no scope, which the reply leaves out.
            assert (ground.get("scope", []), ground["name"]) == ([], "0"), instance
        port = rows[("X2", "R1")]["nodes"][1]
        assert (port.get("scope", []), port["name"]) == ([], "mid")

    async def test_every_reader_of_a_deck_reads_a_port_named_gnd_as_the_port(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """Inside ``.subckt ported top gnd``, ``R1 top gnd`` goes to the port:
        the run puts v(c) at 2000, not 1000. So the comparison flattens the
        resistor onto the node the port is wired to; it matches the same deck
        with the port renamed, and not the deck with the resistor to node 0;
        and the floating- and dangling-node checks read the port as they read
        the renamed one."""
        voltages = rec.operating_point(build, "deck/gnd_alias", tmp_path)
        assert voltages["v(c)"] == pytest.approx(2000.0)
        text = deck_text("deck/gnd_alias")

        def body(header: str, card: str, deck: str = text) -> str:
            changed = deck.replace(".subckt ported top gnd\nR1 top gnd 1k", f"{header}\n{card}")
            assert changed != deck
            return changed

        renamed = body(".subckt ported top p", "R1 top p 1k")
        to_ground = body(".subckt ported top gnd", "R1 top 0 1k")

        nodes = {
            c.ref.lower(): c.nodes
            for c in flatten_graph(parse_netlist_graph(text, reader=LTSPICE_READER)).components
        }
        assert nodes["x2.r1"] == ("c", "mid")
        assert nodes["x1.r1"] == ("b", "0")
        assert nodes["r1"] == ("a", "0")
        assert compare_graphs(text, renamed, reader=LTSPICE_READER).equivalent
        assert not compare_graphs(text, to_ground, reader=LTSPICE_READER).equivalent
        path = work_dir / "gnd_alias.cir"
        path.write_text(text, encoding="utf-8")
        for reference, equivalent in ((renamed, True), (to_ground, False)):
            verified = await handle_verify_circuit(
                VerifyCircuitInput.model_validate(
                    {"path": str(path), "checks": ["compare"], "compare": {"reference": reference}}
                ),
                state_no_sim,
            )
            assert verified.structured_content is not None
            assert verified.structured_content["comparison"]["equivalent"] is equivalent

        # With its only path to ground a capacitor, the node the port is wired
        # to floats, whatever the port is called.
        floating = text.replace("R3 mid 0 1k", "C3 mid 0 1n")
        floating_renamed = body(".subckt ported top p", "R1 top p 1k", floating)
        found = validate_netlist_bias_topology(lex_deck(floating).cards, reader=LTSPICE_READER)
        assert found
        assert [i["message"] for i in found] == [
            i["message"]
            for i in validate_netlist_bias_topology(
                lex_deck(floating_renamed).cards, reader=LTSPICE_READER
            )
        ]
        # A port wired to nothing in its body is reported whatever it is called.
        unused = body(".subckt ported top gnd", "R1 top 0 1k")
        unused_renamed = body(".subckt ported top p", "R1 top 0 1k")
        dangling = [
            str(i["message"]).replace("'gnd'", "'p'")
            for i in validate_netlist_dangling_nodes(lex_deck(unused).cards, reader=LTSPICE_READER)
        ]
        assert dangling
        assert dangling == [
            i["message"]
            for i in validate_netlist_dangling_nodes(
                lex_deck(unused_renamed).cards, reader=LTSPICE_READER
            )
        ]

    async def test_every_reader_of_a_deck_reads_a_port_named_like_a_global_as_the_port(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """With ``.global vdd``, inside ``.subckt leg top vdd`` the card
        ``R1 top vdd`` goes to the port, not to the global 5 V rail: the
        milliampere crosses R1 and then R3 to ground, so v(c) is 2 and v(mid)
        1, and the rail carries none of it. ngspice 42 wires the resistor to
        the rail instead (``tests/test_deck_nodes.py``). So the comparison
        flattens the resistor onto the node the port is wired to, hierarchy
        discovery for LTspice reads it so, and the floating- and dangling-node
        checks read the port as they read the same port renamed."""
        voltages = rec.operating_point(build, "deck/global_port", tmp_path)
        assert (voltages["v(c)"], voltages["v(mid)"]) == (pytest.approx(2.0), pytest.approx(1.0))
        assert voltages["i(v1)"] == pytest.approx(0.0)
        text = deck_text("deck/global_port")

        def body(header: str, card: str, deck: str = text) -> str:
            changed = deck.replace(".subckt leg top vdd\nR1 top vdd 1k", f"{header}\n{card}")
            assert changed != deck
            return changed

        renamed = body(".subckt leg top p", "R1 top p 1k")
        to_rail = body(".subckt leg top p", "R1 top vdd 1k")

        nodes = {
            c.ref.lower(): c.nodes
            for c in flatten_graph(parse_netlist_graph(text, reader=LTSPICE_READER)).components
        }
        assert nodes["x2.r1"] == ("c", "mid")
        assert compare_graphs(text, renamed, reader=LTSPICE_READER).equivalent
        assert not compare_graphs(text, to_rail, reader=LTSPICE_READER).equivalent
        path = work_dir / "global_port.cir"
        path.write_text(text, encoding="utf-8")
        for reference, equivalent in ((renamed, True), (to_rail, False)):
            verified = await handle_verify_circuit(
                VerifyCircuitInput.model_validate(
                    {"path": str(path), "checks": ["compare"], "compare": {"reference": reference}}
                ),
                state_no_sim,
            )
            assert verified.structured_content is not None
            assert verified.structured_content["comparison"]["equivalent"] is equivalent

        rows = await hierarchy_rows(state_no_sim, work_dir, "deck/global_port")
        port = rows[("X2", "R1")]["nodes"][1]
        assert (port.get("scope", []), port["name"]) == ([], "mid")

        # With its only path to ground a capacitor, the node the port is wired
        # to floats, whatever the port is called.
        floating = text.replace("R3 mid 0 1k", "C3 mid 0 1n")
        floating_renamed = body(".subckt leg top p", "R1 top p 1k", floating)
        found = validate_netlist_bias_topology(lex_deck(floating).cards, reader=LTSPICE_READER)
        assert found
        assert [i["message"] for i in found] == [
            i["message"]
            for i in validate_netlist_bias_topology(
                lex_deck(floating_renamed).cards, reader=LTSPICE_READER
            )
        ]
        # A port wired to nothing in its body is reported whatever it is called.
        unused = body(".subckt leg top vdd", "R1 top 0 1k")
        unused_renamed = body(".subckt leg top p", "R1 top 0 1k")
        dangling = [
            str(i["message"]).replace("'vdd'", "'p'")
            for i in validate_netlist_dangling_nodes(lex_deck(unused).cards, reader=LTSPICE_READER)
        ]
        assert dangling
        assert dangling == [
            i["message"]
            for i in validate_netlist_dangling_nodes(
                lex_deck(unused_renamed).cards, reader=LTSPICE_READER
            )
        ]

    async def test_every_reader_of_a_deck_reads_gnd_bang_as_a_node_of_its_own(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """``R1 a gnd! 1k`` and ``R2 gnd! 0 1k``: the ampere crosses both, so
        v(a) is 2000 and ``gnd!`` sits at 1000, as ngspice 42 reads it too. So
        the comparison keeps ``gnd!`` apart from ground, hierarchy discovery
        names it, and with a capacitor in place of R2 the floating-node check
        reports it."""
        voltages = rec.operating_point(build, "deck/gnd_bang", tmp_path)
        assert voltages["v(a)"] == pytest.approx(2000.0)
        assert voltages["v(gnd!)"] == pytest.approx(1000.0)
        text = deck_text("deck/gnd_bang")
        nodes = {
            c.ref.lower(): c.nodes
            for c in flatten_graph(parse_netlist_graph(text, reader=LTSPICE_READER)).components
        }
        assert nodes["r1"] == ("a", "gnd!")
        to_ground = text.replace("R1 a gnd! 1k\nR2 gnd! 0 1k", "R1 a 0 1k")
        assert to_ground != text
        assert not compare_graphs(text, to_ground, reader=LTSPICE_READER).structurally_equivalent
        rows = await hierarchy_rows(state_no_sim, work_dir, "deck/gnd_bang")
        bang = rows[("R1",)]["nodes"][1]
        assert (bang.get("scope", []), bang["name"]) == ([], "gnd!")
        floating = text.replace("R2 gnd! 0 1k", "C2 gnd! 0 1n")
        assert floating != text
        assert validate_netlist_bias_topology(lex_deck(floating).cards, reader=LTSPICE_READER)

    @pytest.mark.parametrize("at", ["0", "gnd", "GND"])
    async def test_the_net_query_reads_gnd_as_node_0(
        self, build: str, at: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """The run's reading: ``R1 a gnd`` and ``R2 gnd 0`` are on ground, so a
        query for ground by any of its spellings lists them with node 0's
        cards. Only the deck's own cards are listed, not those in a subcircuit
        body, and the reply says ngspice's kiltpsa mode may read ``gnd``
        otherwise."""
        voltages = rec.operating_point(build, "deck/gnd_alias", tmp_path)
        assert voltages["v(a)"] == pytest.approx(1000.0)
        path = work_dir / "gnd_alias.cir"
        path.write_bytes((INPUTS / rec.CASES.case("deck/gnd_alias").source).read_bytes())
        (result,) = await _run(state_no_sim, [{"kind": "net", "path": str(path), "at": at}])
        assert result["ok"], result
        data = result["data"]
        assert {(m["reference"], m["terminal"]) for m in data["members"]} == {
            ("I1", 1),
            ("R1", 2),
            ("R2", 1),
            ("R2", 2),
            ("I2", 1),
            ("I3", 1),
            ("R3", 2),
        }
        assert any("kiltpsa" in warning for warning in data.get("warnings", [])), data


#: Recorded decks whose lines each build reads in a way a line-by-line reader
#: would not: a ``+`` line continuing a card past a comment and past a blank
#: line, and a lone ``$`` starting a comment after a value.
LINE_FORM_DECKS = ["deck/continuation", "deck/comment_dollar", "deck/comment_semicolon"]


def as_voltage_sources(text: str) -> str:
    """``text`` with every source and resistor written as a voltage source
    (``I1`` is ``VI1``), so the reader of a deck's voltage sources meets each
    line form the recording holds."""
    return re.sub(r"(?m)^([IR])", r"V\1", text)


@pytest.mark.parametrize("case_id", LINE_FORM_DECKS)
def test_the_source_amplitudes_are_the_values_the_lexer_reads(case_id: str):
    """The result observations' largest-source reading takes each voltage
    source's value from the card LTspice reads (``TestDeckStructure`` holds
    the lexer to the recordings)."""
    text = as_voltage_sources(deck_text(case_id))
    lines = [line for line in map(read_instance, lex_deck(text).cards) if line is not None]
    assert parse_source_amplitudes(text) == {
        line.ref: parse_spice_value(line.value or "") for line in lines
    }
    assert {line.ref for line in lines} >= {"VI1", "VR1"}


def test_the_requested_outputs_are_the_cards_the_lexer_reads():
    """A ``.four`` and a ``.meas`` continued past a comment line, as the
    recorded ``deck/continuation`` continues a card, and a ``;`` comment."""
    text = as_voltage_sources(deck_text("deck/continuation")).replace(
        ".op\n",
        ".tran 1m\n"
        ".four 1k V(a) ; the input\n"
        "* and the output\n"
        "+ V(b)\n"
        ".meas tran\n"
        "* the peak\n"
        "+ vmax MAX V(a)\n",
    )
    assert parse_requested_outputs(text) == {"meas": ["vmax"], "four": ["V(a)", "V(b)"]}


async def hierarchy_rows(state, work_dir: Path, case_id: str) -> dict[tuple[str, ...], dict]:
    """The server's resolved view of a recorded deck, by instance path."""
    path = work_dir / Path(rec.CASES.case(case_id).source).name
    path.write_bytes((INPUTS / rec.CASES.case(case_id).source).read_bytes())
    query = {"kind": "hierarchy", "path": str(path), "simulator": "ltspice"}
    result = await inspect_whole(state, query)
    assert result["ok"], result
    return {tuple(row["instance"]): row for row in result["data"]["instances"]}


# --------------------------------------------------------------------------
# Cards a deck's readers read
# --------------------------------------------------------------------------

#: Decks with a card LTspice does not read: a title that reads as a card or as
#: a directive, and a card after ``.end`` (``TestDeckStructure`` holds what
#: each build did with them).
UNREAD_CARD_DECKS = ["deck/title_card", "deck/title_directive", "deck/after_end"]


def as_ltspice_reads(text: str) -> str:
    """``text`` holding only the cards LTspice reads: a comment for its title
    line, and nothing after ``.end``."""
    lines = ["* title\n", *text.splitlines(keepends=True)[1:]]
    end = next(i for i, line in enumerate(lines) if line.strip().casefold() == ".end")
    return "".join(lines[: end + 1])


def no_structural_change(delta: dict[str, list]) -> bool:
    return not any(
        changes
        for key, changes in delta.items()
        if key not in ("components_renamed", "not_compared")
    )


@pytest.mark.parametrize("case_id", UNREAD_CARD_DECKS)
def test_an_edit_may_change_only_the_cards_the_deck_reading_reads(case_id: str):
    """``lex_for_edit`` keeps every line of the deck for ``emit``, and offers
    an edit the cards ``lex_deck`` reads, as the same objects, so a change made
    through them is written. ``test_recorded_ltspice_unread_cards.py`` holds
    each edit to it."""
    text = deck_text(case_id)
    lexed = lex_for_edit(text, deck=True)
    assert emit(lexed.cards) == text
    assert [card.body for card in lexed.read] == [card.body for card in lex_deck(text).cards]
    assert all(lexed.reads(card) for card in lexed.read)
    assert {id(card) for card in lexed.read} <= {id(card) for card in lexed.cards}


@pytest.mark.parametrize("case_id", UNREAD_CARD_DECKS)
def test_the_comparisons_read_only_the_cards_ltspice_reads(case_id: str):
    """Both compare modes call a deck the same circuit as the one LTspice
    reads from it: neither counts the title as a second ``I1`` or a
    ``.param``, nor the resistor after ``.end``."""
    text = deck_text(case_id)
    read = as_ltspice_reads(text)
    graphs = compare_graphs(text, read, reader=LTSPICE_READER)
    assert graphs.equivalent, graphs.as_dict()
    assert no_structural_change(structural_delta(read_deck(text), read_deck(read)))


@pytest.mark.parametrize("case_id", UNREAD_CARD_DECKS)
async def test_the_net_query_lists_only_cards_ltspice_reads(
    case_id: str, state_no_sim, work_dir: Path
):
    answers = []
    text = deck_text(case_id)
    for name, deck in (("deck.cir", text), ("read.cir", as_ltspice_reads(text))):
        path = work_dir / name
        path.write_text(deck, encoding="utf-8")
        (result,) = await _run(state_no_sim, [{"kind": "net", "path": str(path), "at": "a"}])
        assert result["ok"], result
        answers.append(result["data"]["members"])
    assert answers[0] == answers[1]


@pytest.mark.parametrize("case_id", UNREAD_CARD_DECKS)
async def test_the_checks_read_only_the_cards_ltspice_reads(
    case_id: str, state_no_sim, work_dir: Path
):
    """The linter, verify_circuit's syntax and quality checks and the run's
    requirements see the deck LTspice reads."""

    async def readings(name: str, text: str) -> tuple:
        path = work_dir / name
        path.write_text(text, encoding="utf-8")
        verified = await handle_verify_circuit(
            VerifyCircuitInput.model_validate({"path": str(path)}), state_no_sim
        )
        assert verified.structured_content is not None
        linted = lint_deck(text, path, "ltspice", "LTspice")
        return (
            sorted((f["rule_id"], f["at"]["line"]) for f in linted),
            sorted(
                (f["rule_id"], f["at"].get("line"))
                for f in verified.structured_content.get("findings", [])
            ),
            deck_requirements(path, reader=LTSPICE_LIBRARIES),
            parse_requested_outputs(text),
            parse_source_amplitudes(text),
        )

    text = deck_text(case_id)
    assert await readings("deck.cir", text) == await readings("read.cir", as_ltspice_reads(text))


#: The cards ``deck/after_end`` and ``deck/title_directive`` show LTspice does
#: not read, written as cards each reader would otherwise act on: a second
#: analysis and a one-node resistor after ``.end``, a ``.tran``, a refused
#: ``.meas`` and a voltage source as the title.
UNREAD_CARDS = [
    pytest.param(
        ".tran 1m\n"
        "V1 a 0 1\n"
        "R1 a 0 1k\n"
        ".meas tran top MAX V(a)\n"
        ".op\n"
        ".end\n"
        ".ac dec 10 1 1k\n"
        "R9 lonely\n"
        "V9 b 0 50\n"
        ".meas ac g FIND vdb(a) AT 1k\n"
        ".four 1k V(a)\n",
        id="analysis-title-and-cards-after-end",
    ),
    pytest.param(
        "V7 c 0 70\nV1 a 0 1\nR1 a 0 1k\n.meas tran top MAX V(a)\n.op\n.end\n",
        id="source-title",
    ),
    pytest.param(
        ".meas ac g FIND vdb(a) AT 1k\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n",
        id="refused-measurement-title",
    ),
]


@pytest.mark.parametrize("text", UNREAD_CARDS)
async def test_a_card_ltspice_does_not_read_changes_no_reading(
    text: str, state_no_sim, work_dir: Path
):
    """Each reader gives the same answer for the deck as for the deck LTspice
    reads from it, and so refuses nothing on a card it does not read."""
    path = work_dir / "deck.cir"
    path.write_text(text, encoding="utf-8")
    read = work_dir / "read.cir"
    read.write_text(as_ltspice_reads(text), encoding="utf-8")
    assert lint_deck(text, path, "ltspice", "LTspice") == []
    verified = await handle_verify_circuit(
        VerifyCircuitInput.model_validate({"path": str(path)}), state_no_sim
    )
    assert verified.structured_content is not None
    assert [
        f for f in verified.structured_content.get("findings", []) if f["severity"] == "error"
    ] == []
    assert deck_requirements(path, reader=LTSPICE_LIBRARIES) == deck_requirements(
        read, reader=LTSPICE_LIBRARIES
    )
    assert parse_requested_outputs(text) == parse_requested_outputs(as_ltspice_reads(text))
    assert parse_source_amplitudes(text) == parse_source_amplitudes(as_ltspice_reads(text))


# --------------------------------------------------------------------------
# Card forms
# --------------------------------------------------------------------------

#: The lint and arity findings that refuse a deck, per recorded deck. A deck
#: not listed must come through both without one.
REFUSED = {
    # Both builds refuse the run.
    "deck/keyed_c": {"value-keyword-ltspice"},
    "deck/keyed_l": {"value-keyword-ltspice"},
    "deck/default_models": {"model-missing"},
    # LTspice runs it and the measurement fails for want of the unsaved node.
    "deck/save_omits_meas": {"save-meas-coverage"},
    # "More than one analysis specified."
    "deck/ac_and_tran": {"analysis-count-ltspice"},
    # Functions only LTspice's waveform viewer has.
    "deck/meas_function_vdb": {"meas-function-ltspice"},
    "deck/meas_function_phase": {"meas-function-ltspice"},
    "deck/meas_function_group_delay": {"meas-function-ltspice"},
}

FORMS = sorted(rec.cases_of("deck-forms"))


def refusals(case_id: str) -> set[str]:
    text = deck_text(case_id)
    lint = {f["rule_id"] for f in lint_input(case_id) if f["severity"] == "error"}
    arity = {
        str(issue["check"])
        for issue in validate_netlist_arity(lex_deck(text).cards, simulator="LTspice")
        if issue["severity"] == "error"
    }
    return lint | arity


@pytest.mark.parametrize("case_id", FORMS)
def test_the_checks_refuse_exactly_the_forms_listed(case_id: str):
    assert refusals(case_id) == REFUSED.get(case_id, set())


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(FORMS)))
def test_a_form_the_checks_accept_ran_on_ltspice(build: str, case_id: str):
    """B-source ``R=`` and ``P=``, a spaced B expression, comma-separated
    ``IC=`` values, ``Q=`` and ``Flux=``, a value keyed ``R=``, ``params:`` on a
    subcircuit, trailing area factors, the ``.tran`` shorthands, ``.op`` beside
    ``.tran``."""
    if case_id in REFUSED:
        pytest.skip("not a form the checks accept")
    assert ran(build, case_id)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_two_analyses_in_one_deck_are_refused_by_ltspice(build: str):
    assert not ran(build, "deck/ac_and_tran")
    assert ran(build, "deck/op_and_tran")


@pytest.mark.parametrize("build", rec.BUILDS)
class TestRecordedValuesOfTheForms:
    """The forms do what the card says, not merely run."""

    def test_a_behavioural_resistor_and_power_sink(self, build: str, tmp_path: Path):
        assert rec.operating_point(build, "deck/bsource_r", tmp_path / "r")["v(a)"] == (
            pytest.approx(1000.0)
        )
        sink = rec.operating_point(build, "deck/bsource_p", tmp_path / "p")
        # One watt drawn from the node: V(b) times the current into B1.
        assert sink["v(b)"] * sink["i(b1)"] == pytest.approx(1.0, rel=1e-5)

    def test_a_spaced_expression_is_read_whole(self, build: str, tmp_path: Path):
        # "V = V(b) + 1" with V(b) = 2.
        assert rec.operating_point(build, "deck/bsource_spaced", tmp_path)["v(a)"] == (
            pytest.approx(3.0)
        )

    def test_a_value_keyed_as_r_is_the_resistance(self, build: str, tmp_path: Path):
        assert rec.operating_point(build, "deck/keyed_r", tmp_path)["v(a)"] == pytest.approx(
            1000.0
        )

    def test_params_on_a_subcircuit_call_overrides_with_or_without_the_keyword(
        self, build: str, tmp_path: Path
    ):
        voltages = rec.operating_point(build, "deck/params_keyword", tmp_path)
        # 3 V across r over 1k: r=2k gives 1 V, the 1k default 1.5 V.
        assert voltages["v(mid)"] == pytest.approx(1.0)
        assert voltages["v(mid2)"] == pytest.approx(1.0)
        assert voltages["v(mid3)"] == pytest.approx(1.5)

    def test_the_comparison_reads_an_instance_as_it_runs(self, build: str, tmp_path: Path):
        """X1 gives r with the keyword and X2 without, and run alike; X3 runs
        the 1k default. So the comparison holds X1's card and one without the
        keyword as one, X3 and a call that gives r=1k as one, and X3 and one
        that gives r=2k apart."""
        voltages = rec.operating_point(build, "deck/params_keyword", tmp_path)
        assert voltages["v(mid)"] == pytest.approx(voltages["v(mid2)"])
        deck = (rec.INPUTS / "deck/params_keyword.cir").read_text(encoding="utf-8")
        same = deck.replace("X1 in mid div params: r=2k", "X1 in mid div r=2k").replace(
            "X3 in mid3 div\n", "X3 in mid3 div r=1k\n"
        )
        assert compare_graphs(deck, same, reader=LTSPICE_READER).equivalent
        other = compare_graphs(
            deck, deck.replace("X3 in mid3 div\n", "X3 in mid3 div r=2k\n"), reader=LTSPICE_READER
        )
        rows = [
            (d.ref, d.key, d.reference_value, d.candidate_value) for d in other.param_mismatches
        ]
        assert rows == [("X3", "r", "1k", "2k")]


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_charge_or_flux_defined_part_has_two_terminals(
    build: str, tmp_path: Path, state_no_sim, work_dir: Path
):
    """``C1 b 0 Q=100n*x`` and ``L1 c 0 Flux=1m*x``, each behind 1k from a
    1 V step: current flows through each to ground, so the node it sits on
    stays below the step where both builds measured it. Every reader of the
    card's terminals gives both: the graph, the inspect net query and the
    validator."""
    logs = rec.decode_log(build, "deck/keyword_values", tmp_path)
    measured = logs.value("measurements")["measurements"]
    # With no path to ground each node would sit at the step's 1 V.
    assert 0.9 < measured["vb"]["values"][0] < 0.999
    assert 0.6 < measured["vc"]["values"][0] < 0.7

    text = deck_text("deck/keyword_values")
    expected = {"C1": ["b", "0"], "L1": ["c", "0"]}
    graph = {
        c.ref: list(c.nodes) for c in parse_netlist_graph(text, reader=LTSPICE_READER).components
    }
    assert {ref: graph[ref] for ref in expected} == expected
    lines = {line.ref: line for line in map(read_instance, lex_deck(text).cards) if line}
    assert {ref: _instance_terminals(lines[ref])[0] for ref in expected} == expected
    assert {ref: lines[ref].nodes for ref in expected} == expected
    path = work_dir / "keyword_values.cir"
    path.write_text(text, encoding="utf-8")
    (result,) = await _run(state_no_sim, [{"kind": "net", "path": str(path), "at": "0"}])
    assert result["ok"], result
    on_ground = {(m["reference"], m["terminal"]) for m in result["data"]["members"]}
    assert {("C1", 2), ("L1", 2)} <= on_ground


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("function", ["vdb", "phase", "group_delay"])
def test_a_function_the_directive_check_refuses_fails_in_ltspice(build: str, function: str):
    """``vdb()``, ``phase()`` and ``group_delay()`` are not functions a
    ``.meas`` can call. LTspice 26 stops at the directive and takes none of
    the deck's measurements; XVII fails that one and takes the others."""
    case_id = f"deck/meas_function_{function}"
    directive = next(line for line in deck_text(case_id).splitlines() if " asked " in line)
    error = validate_directive(directive, "LTspice")
    assert error is not None
    assert error.rule_name == f"{function}_in_meas"
    log = read_spice_text(rec.recorded(build, f"{case_id}.log"))
    if rec.generation(build) == "xvii":
        assert 'Measurement "asked" FAIL\'ed' in log
        assert "before:" in log
        assert "after:" in log
    else:
        assert "No such function defined." in log
        assert "before:" not in log
        assert "after:" not in log


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_functions_the_directive_check_allows_all_measure(build: str):
    text = deck_text("deck/meas_functions")
    for line in text.splitlines():
        if line.startswith(".meas"):
            assert validate_directive(line, "LTspice") is None, line
    log = read_spice_text(rec.recorded(build, "deck/meas_functions.log"))
    for name in ("g_mag", "g_ph", "g_re", "g_im", "g_db"):
        assert f"{name}:" in log
    assert "FAIL" not in log


# --------------------------------------------------------------------------
# A .meas of a node pair, against what .save names
# --------------------------------------------------------------------------

#: V(in,mid) at 0.9 ms: C1 charges through 2k (tau 200 us), and R1 drops half.
PAIR_VOLTS = math.exp(-4.5) / 2


def pair_run(build: str, case_id: str, tmp_path: Path) -> tuple[list[str], MeasurementsOutput]:
    """The traces a recorded pair run's raw holds, and its log's measurements."""
    traces = rec.decode(build, case_id, tmp_path).raw.get_trace_names()
    return traces, parse_measurements(rec.recorded(build, f"{case_id}.log"))


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_pair_measured_from_its_two_saved_nodes_passes_the_lint(build: str, tmp_path: Path):
    """``.save V(in) V(mid)`` with ``FIND V(in,mid)``: both builds take the
    measurement from the two nodes, the only voltages the raw holds, and
    ``save-meas-coverage`` accepts the deck, reading the pair as its nodes."""
    traces, data = pair_run(build, "deck/save_pair_both_nodes", tmp_path)
    assert traces == ["time", "V(in)", "V(mid)"]
    assert data["measurements"]["vpair"]["values"][0] == pytest.approx(PAIR_VOLTS, abs=5e-4)
    assert refusals("deck/save_pair_both_nodes") == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_saving_a_pair_saves_its_two_nodes(build: str, tmp_path: Path):
    """``.save V(in,mid)`` is accepted: the raw holds V(in) and V(mid), not the
    pair, the pair is measured from them as when both are saved, and the
    checks accept the deck."""
    traces, data = pair_run(build, "deck/save_pair_as_pair", tmp_path)
    assert traces == ["time", "V(in)", "V(mid)"]
    _, both = pair_run(build, "deck/save_pair_both_nodes", tmp_path)
    assert data["measurements"]["vpair"]["values"] == both["measurements"]["vpair"]["values"]
    assert refusals("deck/save_pair_as_pair") == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_node_against_ground_is_not_measured_with_only_the_node_saved(
    build: str, tmp_path: Path
):
    """``.save V(mid)`` with ``FIND V(mid,0)``: neither build takes the
    measurement. LTspice 26 stops it with "Voltage not found." and XVII prints
    it FAIL'ed. The raw holds V(mid) alone, and ``save-meas-coverage`` refuses
    the deck."""
    traces, data = pair_run(build, "deck/save_pair_to_ground", tmp_path)
    assert traces == ["time", "V(mid)"]
    if rec.generation(build) == "xvii":
        assert data["failed_measurements"] == ["vground"]
    else:
        assert "vground" not in data["measurements"]
        log = read_spice_text(rec.recorded(build, "deck/save_pair_to_ground.log"))
        assert "Voltage not found." in log
    assert refusals("deck/save_pair_to_ground") == {"save-meas-coverage"}


#: What each pattern case is expected to save, and the measurements it then takes:
#: the reading the lint would make once the recording confirms it.
_PATTERN_CASES = {
    "deck/save_pattern_v": (["time", "V(in)", "V(mid)", "V(out)"], {"vout"}),
    "deck/save_pattern_i": (["time", "I(C1)", "I(R1)", "I(R2)", "I(V1)"], {"ir1"}),
    "deck/save_pattern_prefix": (["time", "V(out)"], {"vout"}),
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", sorted(_PATTERN_CASES))
def test_a_save_pattern_saves_what_its_pattern_names(build: str, case_id: str, tmp_path: Path):
    """Which signals ``.save V(*)``, ``.save I(*)`` and ``.save V(o*)`` save,
    and whether a ``.meas`` reads one the pattern names. Each deck has one
    ``.meas``, because LTspice 26 prints no measurement at all when one of a
    deck's fails (recorded: ``deck/meas_function_vdb``). The lint does not
    refuse such a deck on a guess (``save-pattern-unrecorded`` says what it did
    not check); once this is recorded, the reading here is what the lint may
    rely on."""
    assert refusals(case_id) == set()
    # Skipped only while the case is pending: once it is recorded, a build that
    # writes no raw for a pattern fails here rather than skipping unseen.
    pending = rec.CASES.behaviours["save-pattern"].pending
    if pending:
        pytest.skip(pending)
    traces, data = pair_run(build, case_id, tmp_path)
    saved, measured = _PATTERN_CASES[case_id]
    assert sorted(traces) == sorted(saved)
    assert set(data["measurements"]) == measured


# --------------------------------------------------------------------------
# A mismatch draw on a MOSFET inside a subcircuit
# --------------------------------------------------------------------------


def source_currents(build: str, case_id: str, tmp_path: Path) -> dict[str, float]:
    """The current through each 0 V source of a recorded operating point, by name."""
    values = rec.operating_point(build, case_id, tmp_path / case_id.replace("/", "-"))
    return {name[2:-1]: value for name, value in values.items() if name.startswith("i(v")}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_delvto_on_a_bsim4_device_is_its_signed_vth0_shifted(build: str, tmp_path: Path):
    """``delvto=0.1`` on a BSIM4 device draws the current of a model with
    ``vth0`` 0.1 V higher. On a p-channel device that is ``vth0`` -0.4 for -0.5,
    the signed shift ngspice also makes, not -0.6."""
    i = source_currents(build, "deck/mos_delvto_bsim4", tmp_path)
    assert i["vn1"] == pytest.approx(i["vn2"], rel=1e-9)
    assert i["vn1"] < i["vn0"]
    assert i["vp1"] == pytest.approx(i["vp2"], rel=1e-9)
    assert i["vp1"] != pytest.approx(i["vp3"], rel=1e-3)


#: Decks giving a device an instance parameter LTspice does not take, each
#: device with it paired with its twin without it.
UNKNOWN_INSTANCE_PARAMETER = {
    "deck/mos_mulu0_bsim4": [("v1", "v0")],
    "deck/mos_delvto_bsim3": [("vn1", "vn0"), ("vp1", "vp0")],
    "deck/mos_mulu0_bsim3": [("v1", "v0")],
}


@pytest.mark.parametrize(
    ("build", "case_id"), [(b, c) for b in rec.BUILDS for c in UNKNOWN_INSTANCE_PARAMETER]
)
def test_an_instance_parameter_ltspice_lacks_stops_26_and_xvii_runs_without_it(
    build: str, case_id: str, tmp_path: Path
):
    """``mulu0`` on BSIM4 and BSIM3, and ``delvto`` on BSIM3, are unknown to
    both builds. LTspice 26 stops on "Unknown parameter"; XVII prints the same
    error and runs on with the parameter dropped, so the device draws its twin's
    current."""
    assert "Unknown parameter" in read_spice_text(rec.recorded(build, f"{case_id}.log"))
    if rec.generation(build) == "xvii":
        i = source_currents(build, case_id, tmp_path)
        for given, twin in UNKNOWN_INSTANCE_PARAMETER[case_id]:
            assert i[given] == i[twin]
    else:
        assert rec.entry(build, case_id)["exit_code"] == 1
        assert not rec.has(build, f"{case_id}.raw")


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_model_copied_with_vth0_or_u0_changed_takes_effect(build: str, tmp_path: Path):
    """On BSIM4 and BSIM3 alike, a model with ``u0`` scaled by 1.2 draws more
    current than its original, and one with ``vth0`` 0.1 V higher draws less."""
    i = source_currents(build, "deck/mos_model_variants", tmp_path)
    assert i["vb"] > i["va"]
    assert i["vd"] < i["vc"] < i["ve"]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_subcircuit_copy_uses_the_model_copy_it_names(build: str, tmp_path: Path):
    """A copy of a subcircuit that carries a copy of its local model, and one
    that names a copy of a top-level model, each draw the shifted model's
    current, while the originals draw the unshifted one."""
    i = source_currents(build, "deck/subckt_model_copy", tmp_path)
    reference = source_currents(build, "deck/mos_delvto_bsim4", tmp_path)
    assert i["va"] == i["vc"] == pytest.approx(reference["vn0"], rel=1e-9)
    assert i["vb"] == i["vd"] == pytest.approx(reference["vn2"], rel=1e-9)


# --------------------------------------------------------------------------
# What a deck means
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
class TestDeckSemantics:
    def test_a_parameter_named_temp_never_sets_the_temperature(self, build: str, tmp_path: Path):
        """LTspice 26 refuses ``.param temp=50``; XVII runs the deck at 27
        degrees as if the line were not there. The lint refuses it for both."""
        findings = lint_input("deck/param_temp")
        assert [f["rule_id"] for f in findings if f["severity"] == "error"] == ["temp-as-param"]
        if rec.generation(build) == "xvii":
            # 1 V across 1k with tc1=0.01: 1 mA only at the nominal 27 degrees.
            current = rec.operating_point(build, "deck/param_temp", tmp_path)["i(r1)"]
            assert current == pytest.approx(1e-3)
        else:
            log = read_spice_text(rec.recorded(build, "deck/param_temp.log"))
            assert '"temp" is a reserved symbol for temperature' in log
        hot = rec.operating_point(build, "deck/options_temp", tmp_path / "hot")["i(r1)"]
        assert hot == pytest.approx(1 / (1000 * (1 + 0.01 * (50 - 27))), rel=1e-5)

    async def test_the_caret_is_not_a_power_and_the_server_does_not_guess_it(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        """``2^3^2`` is 1 and ``(2^3)+5`` is 5: the caret is exclusive-or of
        two true values. ``2**3`` is 8 and ``2**3**2`` is 512."""
        read = rec.operating_point(build, "deck/caret_power", tmp_path)
        assert [read[f"v({node})"] for node in "abcd"] == pytest.approx([1, 8, 512, 5])
        rows = await hierarchy_rows(state_no_sim, work_dir, "deck/caret_power")
        for reference, node in (("R1", "a"), ("R2", "b"), ("R3", "c"), ("R4", "d")):
            fact = rows[(reference,)]["value"]
            if fact.get("value") is not None:
                assert fact["value"] == pytest.approx(read[f"v({node})"]), reference
        # The two the server cannot be wrong about because it declines them:
        # unresolved, with no value in the reply.
        for reference in ("R1", "R4"):
            assert rows[(reference,)]["value"]["status"] == "unresolved"
            assert "value" not in rows[(reference,)]["value"]
        with pytest.raises(ValueError, match="caret"):
            evaluate("2^3", lambda name: 0.0, simulator="ltspice", ngbehavior=None)

    async def test_a_subcircuits_header_default_beats_a_param_in_its_body(
        self, build: str, tmp_path: Path, state_no_sim, work_dir: Path
    ):
        read = rec.operating_point(build, "deck/subckt_param_precedence", tmp_path)
        rows = await hierarchy_rows(state_no_sim, work_dir, "deck/subckt_param_precedence")
        for instance, node, ohms in (
            (("X1", "R1"), "a", 2000.0),  # the header's 2k, not the body's 3k
            (("X2", "R1"), "b", 7000.0),  # the call's own value
            (("X3", "X1", "R1"), "c", 2000.0),  # a value given to the wrapper stops there
        ):
            assert read[f"v({node})"] == pytest.approx(ohms)
            assert rows[instance]["value"]["value"] == pytest.approx(ohms), instance


# --------------------------------------------------------------------------
# Includes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_an_include_beside_the_deck_is_found(build: str, tmp_path: Path):
    assert rec.operating_point(build, "deck/include_relative", tmp_path)["v(a)"] == (
        pytest.approx(3000.0)
    )


@pytest.mark.parametrize("build", rec.BUILDS)
def test_ltspice_reads_a_lib_section_name_as_part_of_the_file_name(build: str):
    """``.lib corners.lib tt`` selects a section in ngspice. LTspice has no
    sections: it looks for a file called ``corners.lib tt`` and stops. The lint
    refuses the deck before the run."""
    assert not ran(build, "deck/lib_section")
    log = read_spice_text(rec.recorded(build, "deck/lib_section.log"))
    if rec.generation(build) == "xvii":
        assert 'Could not open library file "corners.lib tt"' in log
    else:
        assert "File not found." in log
        assert ".lib corners.lib tt" in log
    findings = lint_input("deck/lib_section")
    assert [f["rule_id"] for f in findings if f["severity"] == "error"] == ["lib-section-ltspice"]


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("stem", ["rout", "rtt", "rff"])
def test_ltspice_refuses_a_lib_with_no_section_of_a_file_that_declares_sections(
    build: str, stem: str
):
    """``.lib sections.lib`` on a file that declares sections tt and ff: LTspice
    has no sections, so it reads the file's own ``.lib tt`` as an include of a
    file ``tt`` that does not exist, and runs none of the three decks, whether
    the parameter they read sits outside every section or inside one. The
    server reads none of the file's cards, and the lint refuses each deck."""
    case_id = f"deck/lib_whole_sectioned_{stem}"
    assert not ran(build, case_id)
    log = read_spice_text(rec.recorded(build, f"{case_id}.log"))
    if rec.generation(build) == "xvii":
        assert 'Could not open library file "tt"' in log
    else:
        assert "File not found." in log
        assert ".lib tt" in log
    assert refusals(case_id) == {"lib-section-ltspice"}


# --------------------------------------------------------------------------
# Three-node transistors
# --------------------------------------------------------------------------


def waves(build: str, case_id: str, scratch: Path) -> dict[str, np.ndarray]:
    """Every trace of a recorded run, by lower-cased name."""
    raw = rec.decode(build, case_id, scratch).raw
    return {name.lower(): np.asarray(raw.get_wave(name, 0)) for name in raw.get_trace_names()}


def same_wave(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.allclose(a, b, rtol=1e-9, atol=0))


def card_of(text: str, ref: str) -> str:
    """The top-level card named ``ref``: the cards before the first ``.subckt``."""
    top = re.split(r"(?im)^\.subckt", text, maxsplit=1)[0]
    (card,) = [line for line in top.splitlines() if line.split()[:1] == [ref]]
    return card


def with_card(text: str, old: str, new: str) -> str:
    lines = text.splitlines()
    assert lines.count(old) == 1, old
    return "\n".join(new if line == old else line for line in lines) + "\n"


def moved_to(card: str, stage: str) -> str:
    """A twin stage's card, renamed and rewired onto ``stage``'s nodes:
    ``Q3 c3 b3 e3 e3 QN`` onto stage 1 is ``Q1 c1 b1 e1 e1 QN``."""
    ref, *rest = card.split()
    twin = ref[1:]
    nodes = (re.sub(rf"^([a-z]+){twin}$", rf"\g<1>{stage}", token) for token in rest)
    return " ".join((f"{ref[0]}{stage}", *nodes))


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_comparison_reads_a_three_node_q_card_as_ltspice_runs_it(build: str, tmp_path: Path):
    """A three-node Q card compares equal to a four-node card exactly when
    LTspice's run of the two is the same, which is with the substrate at
    ground and not at the emitter or the collector: NPN, PNP, and inside a
    subcircuit."""
    case_id = "deck/bjt_three_node"
    read = waves(build, case_id, tmp_path)
    text = deck_text(case_id)
    matched: list[str] = []
    for stage, twins in (("1", "234"), ("5", "678")):
        three = card_of(text, f"Q{stage}")
        for twin in twins:
            four = moved_to(card_of(text, f"Q{twin}"), stage)
            same = all(same_wave(read[f"v({n}{twin})"], read[f"v({n}{stage})"]) for n in "cbe")
            result = compare_graphs(text, with_card(text, three, four), reader=LTSPICE_READER)
            assert result.equivalent == same, (four, result.as_dict())
            if same:
                matched.append(four)
    assert matched == ["Q1 c1 b1 e1 0 QN", "Q5 c5 b5 e5 0 QP"]

    assert same_wave(read["v(c9)"], read["v(c10)"])
    assert compare_graphs(
        text, with_card(text, "Q1 c b e QN", "Q1 c b e 0 QN"), reader=LTSPICE_READER
    ).equivalent


@pytest.mark.parametrize("build", rec.BUILDS)
def test_three_node_q_cards_match_the_export_of_three_pin_transistors(build: str):
    """The export writes a three-pin transistor's substrate as 0, so a
    reference that leaves it out describes the same sheet."""
    export = rec.export_text(build, "export/boilerplate")
    written: list[str] = []
    for line in export.splitlines():
        tokens = line.split()
        if tokens[:1] and tokens[0][0] == "Q":
            assert tokens[4] == "0", line
            line = " ".join(tokens[:4] + tokens[5:])
        written.append(line)
    assert compare_graphs("\n".join(written) + "\n", export, reader=LTSPICE_READER).equivalent


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_three_node_m_card_is_not_the_card_an_export_writes(build: str, tmp_path: Path):
    """With a level-1 model LTspice 26 refuses a three-node M card and XVII
    runs it with the bulk at ground, where the export puts the bulk at the
    source. The comparison reports the arity and says what to write."""
    case_id = "deck/mos_three_node"
    if rec.generation(build) == "xvii":
        read = waves(build, case_id, tmp_path)
        for stage, at_source, at_ground in (("1", "2", "3"), ("4", "5", "6")):
            assert same_wave(read[f"v(s{stage})"], read[f"v(s{at_ground})"])
            assert not same_wave(read[f"v(s{stage})"], read[f"v(s{at_source})"])
    else:
        assert not ran(build, case_id)
        log = read_spice_text(rec.recorded(build, f"{case_id}.log"))
        assert log.count("Node or model name expected.") == 2
        assert "M1 vdd gn s1 NM" in log
        assert "M4 vss gp s4 PM" in log
    text = deck_text(case_id)
    result = compare_graphs(
        text, with_card(text, "M1 vdd gn s1 NM", "M1 vdd gn s1 s1 NM"), reader=LTSPICE_READER
    )
    assert not result.equivalent
    (error,) = result.arity_errors
    assert (error.ref, error.reference_arity, error.candidate_arity) == ("M1", 3, 4)
    assert "Write the bulk as the fourth node, at the source" in error.detail


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_vdmos_card_runs_the_same_with_three_nodes_or_its_bulk_at_its_source(
    build: str, tmp_path: Path
):
    """What the arity detail says of VDMOS: three nodes are the bulk at the
    source, and a bulk anywhere else is refused."""
    read = waves(build, "deck/vdmos_three_node", tmp_path)
    for node in "dgs":
        assert same_wave(read[f"v({node}1)"], read[f"v({node}2)"]), node
    assert not ran(build, "deck/vdmos_bulk_elsewhere")
    log = read_spice_text(rec.recorded(build, "deck/vdmos_bulk_elsewhere.log"))
    assert "requires the source and bulk to be the same node" in log


# --------------------------------------------------------------------------
# Which words of a card are its nodes
# --------------------------------------------------------------------------

WAVEFILE_DECKS = rec.cases_of("wavefile-source-nodes")
#: The nodes of each source that plays level.wav, which holds half of full
#: scale, and what each build ran: V1 between a and b over two 1k resistors,
#: V2 and I1 with their second node at ground.
WAVEFILE_NODES = {"V1": ["a", "b"], "V2": ["c", "0"], "I1": ["d", "0"]}
WAVEFILE_VOLTAGES = {"v(a)": 0.25, "v(b)": -0.25, "v(c)": 0.5, "v(d)": -500.0}


def instance_lines(text: str) -> dict[str, InstanceLine]:
    return {line.ref: line for line in map(read_instance, lex_deck(text).cards) if line}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", WAVEFILE_DECKS)
def test_both_words_of_a_source_that_plays_a_file_were_run_as_its_nodes(
    build: str, case_id: str, tmp_path: Path
):
    """Quoted or not, both builds wire V1 between a and b: v(a) is 0.25 and
    v(b) -0.25, which no reading of b as a value gives."""
    read = waves(build, case_id, tmp_path)
    for name, volts in WAVEFILE_VOLTAGES.items():
        if name in read:
            wave = read[name]
            assert (wave.min(), wave.max()) == (pytest.approx(volts), pytest.approx(volts)), name
    assert {"v(a)", "v(b)", "v(c)"} <= set(read)


@pytest.mark.parametrize("case_id", WAVEFILE_DECKS)
async def test_every_reader_takes_both_words_of_a_source_that_plays_a_file_as_nodes(
    case_id: str, state_no_sim, work_dir: Path
):
    """The card view, the arity and node checks, the comparison and the
    components listing all read V1's b as its node, as the run did; and the
    drive-level reading, which cannot know how loud the file is, disarms."""
    text = deck_text(case_id)
    cards = lex_deck(text).cards
    lines = instance_lines(text)
    for ref, nodes in WAVEFILE_NODES.items():
        if ref in lines:
            assert (lines[ref].nodes, lines[ref].value) == (nodes, None), ref
            assert _instance_terminals(lines[ref])[0] == nodes, ref
    assert validate_netlist_arity(cards) == []
    assert validate_netlist_dangling_nodes(cards, reader=LTSPICE_READER) == []
    assert validate_netlist_bias_topology(cards, reader=LTSPICE_READER) == []
    graph = {
        c.ref: c.nodes
        for c in flatten_graph(parse_netlist_graph(text, reader=LTSPICE_READER)).components
    }
    assert graph["V1"] == ("a", "b")
    assert not compare_graphs(
        text, text.replace("V1 a b ", "V1 a 0 "), reader=LTSPICE_READER
    ).structurally_equivalent
    assert parse_source_amplitudes(text) == {}
    path = work_dir / Path(case_id).with_suffix(".cir").name
    path.write_text(text, encoding="utf-8")
    (result,) = await _run(
        state_no_sim, [{"kind": "components", "path": str(path), "detail": "full"}]
    )
    assert result["ok"], result
    rows = {row["reference"]: row for row in result["data"]["components"]}
    assert rows["V1"]["nodes"] == ["a", "b"]


async def _recoverable(
    case_id: str, simulator: str, config: ServerConfig, work_dir: Path, monkeypatch
) -> tuple[dict, list[str], SessionState]:
    """A recoverable run of the recorded deck, and the runs it submitted."""
    submitted: list[str] = []

    def submit(self, netlist, run_filename, callback, **_kwargs):
        submitted.append(run_filename)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    source = INPUTS / rec.CASES.case(case_id).source
    deck = work_dir / source.name
    deck.write_bytes(source.read_bytes())
    (work_dir / "level.wav").write_bytes((INPUTS / "deck" / "level.wav").read_bytes())
    state = SessionState.create(config, available={"sim": type(simulator, (FakeSim,), {})})
    args = RunExperimentsInput.model_validate(
        {
            "request_id": f"recoverable-{source.stem}-{simulator}",
            "circuits": [{"path": str(deck)}],
            "execution": {"recoverable": True, "wait_s": 0},
            "lint": "off",
        }
    )
    result = await handle_run_experiments(args, state)
    return (result.structured_content or {}).get("error") or {}, submitted, state


@pytest.mark.parametrize("case_id", WAVEFILE_DECKS)
async def test_a_recoverable_run_checks_a_source_that_plays_a_file(
    case_id: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Both builds play level.wav, named in quotes or not (the drive levels of
    the test above come from it). Staging copies it and recovery freezes the
    copy with the deck, so the deck check a recoverable LTspice run makes
    passes each card. What refuses this run here is a later stage (an
    LTspice startup is verified on Windows only), and names no file."""
    error, _submitted, state = await _recoverable(
        case_id, "LTspice", config, work_dir, monkeypatch
    )
    assert error.get("code") != "recovery_external_reader", error
    assert "wavefile" not in error.get("message", ""), error
    await state.settled()


@pytest.mark.parametrize("case_id", WAVEFILE_DECKS)
async def test_a_recoverable_ngspice_run_refuses_a_source_that_plays_a_file(
    case_id: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice plays no .wav file, so the reader of data cards reads none on
    these cards for it and staging copies nothing; the refusal of any card
    that names a file by its text (``recovery_external_reader``) refuses the
    run before anything is submitted, naming each card."""
    error, submitted, state = await _recoverable(
        case_id, "NGspiceSimulator", config, work_dir, monkeypatch
    )
    assert (error["code"], error["commit_state"]) == (
        "recovery_external_reader",
        "not_started",
    ), error
    played = [
        (number, line)
        for number, line in enumerate(deck_text(case_id).splitlines(), start=1)
        if "wavefile=" in line
    ]
    message = error["message"]
    assert "`wavefile=`, which reads a file" in message, message
    assert f": {played[0][1]};" in message, message
    assert [int(n) for n in re.findall(r" line (\d+)", message)] == [n for n, _ in played]
    assert not state.all_jobs
    assert submitted == []


#: What each build ran with each element (element-terminals), from its nodes:
#: the voltages of an operating point that only that reading gives.
ELEMENT_RUNS = {
    # 1 A through the lossy line's 10 ohms into 1k.
    "deck/element_o": {"v(a)": 1010.0, "v(b)": 1000.0},
    # 1 A through the RC line's 1k into 1k, its capacitance to ground.
    "deck/element_u": {"v(a)": 2000.0, "v(b)": 1000.0},
    # 1 A through the lossless line into 1k.
    "deck/element_t": {"v(a)": 1000.0, "v(b)": 1000.0},
    # 1 mA through the switch, which 1 A in Vsense turns on to its 1 ohm.
    "deck/element_w": {"v(a)": 1e-3},
}
#: Each element's card as the server reads it: nodes, model, and what follows
#: the model.
ELEMENT_READINGS = {
    "deck/element_z": {
        "Z1": (["d", "g", "s1"], "nmf", None),
        "Z2": (["d", "g", "s2"], "nmf", "2"),
    },
    "deck/element_o": {"O1": (["a", "0", "b", "0"], "lossy", None)},
    "deck/element_u": {"U1": (["a", "b", "0"], "rcline", None)},
    "deck/element_t": {"T1": (["a", "0", "b", "0"], None, None)},
    "deck/element_w": {"W1": (["a", "0"], "sw", None)},
    "deck/element_fra": {"@1": (["a", "b"], None, None)},
}


def test_every_element_deck_is_listed():
    assert sorted(ELEMENT_READINGS) == sorted(rec.cases_of("element-terminals", kind="run"))


@pytest.mark.parametrize("build", rec.BUILDS)
def test_each_element_ran_on_the_nodes_the_server_reads(build: str, tmp_path: Path):
    """Z2 is Z1 with an area of 2 after its model, and draws twice its
    current. LTspice 26 runs the frequency response analyzer in series between
    a and b; XVII has no such element."""
    for case_id, voltages in ELEMENT_RUNS.items():
        read = rec.operating_point(build, case_id, tmp_path / Path(case_id).name)
        assert {name: read[name] for name in voltages} == pytest.approx(voltages), case_id
    z = rec.operating_point(build, "deck/element_z", tmp_path / "z")
    assert z["v(s2)"] / z["v(s1)"] == pytest.approx(2, rel=0.01)
    if rec.generation(build) == "xvii":
        assert not ran(build, "deck/element_fra")
        log = read_spice_text(rec.recorded(build, "deck/element_fra.log"))
        assert 'Unknown SPICE device type "@"' in log
    else:
        fra = rec.operating_point(build, "deck/element_fra", tmp_path / "fra")
        assert (fra["v(a)"], fra["v(b)"], fra["i(@1)"]) == pytest.approx((1, 1, 1e-3), rel=1e-4)


@pytest.mark.parametrize("case_id", sorted(ELEMENT_READINGS))
def test_every_reader_takes_an_elements_nodes_as_ltspice_ran_them(case_id: str):
    """The card view, the node and arity checks and the comparison read each
    element's nodes as the run did: a T line and the analyzer have no model,
    a W switch's controlling source is no node, and a MESFET's word after
    its model is its area. Moving a node elsewhere, or a W switch onto
    another source, makes another circuit."""
    text = deck_text(case_id)
    cards = lex_deck(text).cards
    lines = instance_lines(text)
    wanted = ELEMENT_READINGS[case_id]
    assert {
        ref: (lines[ref].nodes, lines[ref].model, lines[ref].value) for ref in wanted
    } == wanted
    for ref, (nodes, _model, _value) in wanted.items():
        assert _instance_terminals(lines[ref])[0] == nodes, ref
    assert validate_netlist_arity(cards) == []
    assert validate_netlist_dangling_nodes(cards, reader=LTSPICE_READER) == []
    graph = {
        c.ref: c.nodes
        for c in flatten_graph(parse_netlist_graph(text, reader=LTSPICE_READER)).components
    }
    for ref, (nodes, _model, _value) in wanted.items():
        assert graph[ref] == tuple(nodes), ref
        card = card_of(text, ref)
        # The card's last node, by its place: the reference, then the nodes.
        words = card.split()
        assert words[len(nodes)] == nodes[-1], card
        moved = " ".join([*words[: len(nodes)], "elsewhere", *words[len(nodes) + 1 :]])
        assert not compare_graphs(
            text, with_card(text, card, moved), reader=LTSPICE_READER
        ).structurally_equivalent
    if case_id == "deck/element_w":
        assert lines["W1"].control == "Vsense"
        other = text.replace("W1 a 0 Vsense sw", "W1 a 0 Vother sw")
        assert not compare_graphs(text, other, reader=LTSPICE_READER).equivalent


# --------------------------------------------------------------------------
# A source's own parameters after its value
# --------------------------------------------------------------------------

#: What both builds ran in deck/source_parameters (a transient): each source
#: into 1k through Rser=1k, whatever form its value takes, and I1 as a load,
#: which gives e none of its current.
SOURCE_VOLTAGES = {"v(a)": 2.5, "v(b)": 1.0, "v(c)": 1.5, "v(d)": 2.0, "v(e)": 0.0}
#: And in deck/source_ac (at 1 kHz): AC 2 after a PULSE, AC 4 into 1k through
#: Rser=1k, AC=6, AC 1 through Rser=1k into 1k with Cpar=1u across it, and a
#: current source's AC 2m into 1k.
SOURCE_AC = {
    "v(a)": 2.0,
    "v(b)": 2.0,
    "v(c)": 6.0,
    "v(d)": abs(1 / (1 + 1000 / (1 / (1 / 1000 + 2j * math.pi * 1000 * 1e-6)))),
    "v(e)": 2.0,
}
#: Each source's words after its nodes, as its value and its own parameters.
SOURCE_TEXTS = {
    "deck/source_parameters": {
        "V1": SourceText("5", ("Rser=1k",)),
        "V2": SourceText("PWL(0 2 1 2)", ("Rser=1k",)),
        "V3": SourceText("SINE(3 0 1k)", ("AC=1", "Rser=1k", "Cpar=1p")),
        "V4": SourceText("PWL TIME_SCALE_FACTOR=2 (0 4 1 4)", ("Rser=1k",)),
        "I1": SourceText("1m", ("load",)),
    },
    "deck/source_ac": {
        "V1": SourceText("PULSE(0 1 0 1n 1n 1u 2u)", ("AC 2",)),
        "V2": SourceText("3", ("AC 4", "Rser=1k")),
        "V3": SourceText("1", ("AC=6",)),
        "V4": SourceText("SINE(0 1 1k)", ("AC 1", "Rser=1k", "Cpar=1u")),
        "I1": SourceText("1m", ("AC 2m",)),
    },
}
#: A new value for each source, which keeps its own parameters.
NEW_SOURCE_VALUES = {"V1": "4", "V2": "7", "V3": "SINE(0 1 1k)", "V4": "3", "I1": "2m"}


def source_cards_of(text: str) -> dict[str, SpiceCard]:
    return {card.name: card for card in lex_deck(text).cards if card.name}


def source_cards(case_id: str) -> dict[str, SpiceCard]:
    return source_cards_of(deck_text(case_id))


def fresh_card(case_id: str, ref: str) -> SpiceCard:
    """A card of a recorded deck, lexed afresh for an edit to change."""
    (card,) = lex_deck(f"* t\n{source_cards(case_id)[ref].body}\n").cards
    return card


def after_nodes(card: SpiceCard) -> str:
    return card.body.split(None, 3)[3]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_sources_own_parameters_follow_its_value_whatever_its_form(build: str, tmp_path: Path):
    tran = waves(build, "deck/source_parameters", tmp_path / "tran")
    for name, volts in SOURCE_VOLTAGES.items():
        wave = tran[name]
        assert (wave.min(), wave.max()) == (pytest.approx(volts), pytest.approx(volts)), name
    ac = waves(build, "deck/source_ac", tmp_path / "ac")
    for name, volts in SOURCE_AC.items():
        assert abs(ac[name][0]) == pytest.approx(volts, rel=1e-3), name


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
def test_a_sources_text_reads_as_its_value_and_its_own_parameters(case_id: str):
    cards = source_cards(case_id)
    for ref, wanted in SOURCE_TEXTS[case_id].items():
        assert read_source_text(after_nodes(cards[ref]), ref[:1]) == wanted, ref


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
async def test_every_edit_of_a_sources_value_keeps_its_own_parameters(
    case_id: str, work_dir: Path
):
    """The value is what an edit replaces, and the source's own parameters
    stay, every one: through ``apply_value_to_instance``, which an assign
    variation and the edit of an instance's value in a subcircuit
    (``instance_targeting.apply_edit``) write a card with. A PWL's scale
    keyword is its value's and goes with it."""
    text = deck_text(case_id)
    for ref, value in NEW_SOURCE_VALUES.items():
        own = SOURCE_TEXTS[case_id][ref].own
        card = fresh_card(case_id, ref)
        apply_value_to_instance(card, value)
        assert after_nodes(card) == " ".join([value, *own]), ref
        card = fresh_card(case_id, ref)
        apply_edit(card, InstanceEdit(instance=(ref,), attribute="value", value=value))
        assert after_nodes(card) == " ".join([value, *own]), ref
    path = work_dir / Path(case_id).with_suffix(".cir").name
    path.write_text(text, encoding="utf-8")
    circuit = CircuitDeck("dut", path, text)
    (case,) = materialize_variants(
        circuit,
        expand_variations(
            [circuit],
            [AssignVariation(kind="assign", assign={"V1": ["PULSE(0 2 0 1u 1u 1 2)"], "I1": [3]})],
        ),
        work_dir / "case",
    )
    edited = source_cards_of(case.text)
    for ref, value in (("V1", "PULSE(0 2 0 1u 1u 1 2)"), ("I1", "3")):
        assert after_nodes(edited[ref]) == " ".join([value, *SOURCE_TEXTS[case_id][ref].own])


def test_an_edit_that_gives_a_parameter_sets_it_and_keeps_the_rest():
    """A new value may give a parameter of its own, which replaces the one
    the card has, and a comment after it is left out, so a kept parameter
    never lands in it."""
    card = fresh_card("deck/source_ac", "V4")
    apply_value_to_instance(card, "2 rser=2k AC 3 ; a note")
    assert after_nodes(card) == "2 AC 3 rser=2k Cpar=1u"
    card = fresh_card("deck/source_parameters", "V4")
    apply_value_to_instance(card, "PWL TIME_SCALE_FACTOR=3 (0 4 1 4)")
    assert after_nodes(card) == "PWL TIME_SCALE_FACTOR=3 (0 4 1 4) Rser=1k"
    # Keyed parameters alone edit those; any other word is the whole value.
    card = fresh_card("deck/source_parameters", "V1")
    apply_value_to_instance(card, "Rser=2k")
    assert after_nodes(card) == "5 Rser=2k"
    apply_value_to_instance(card, "AC 1")
    assert after_nodes(card) == "Rser=2k AC 1"


def keyed_pairs(source: SourceText) -> list[tuple[str, str]]:
    """A source's own parameters written with ``=``, as ``(key, value)``."""
    return [tuple(word.split("=", 1)) for word in source.own if "=" in word]  # type: ignore[misc]


def unkeyed(source: SourceText) -> tuple[str, ...]:
    """A source's own parameters written without ``=`` (``AC 2``, ``load``)."""
    return tuple(word for word in source.own if "=" not in word)


def shown(source: SourceText) -> str:
    """What a display of the source reads: its value, then its own words
    without ``=``; the keyed ones are its parameters."""
    return " ".join(word for word in (source.value, *unkeyed(source)) if word)


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
def test_the_card_view_reads_a_source_by_the_rule_an_edit_does(case_id: str):
    """Both builds run every card of these decks as written: V4's ``PWL
    TIME_SCALE_FACTOR=2 (0 4 1 4)``, and I1's ``load``, read as a flag (v(d) 2
    and v(e) 0 above). The card view, which display, the components listing,
    comparison and nested-instance edits read a card through, reads each by
    the rule an edit does (``read_source_text``): the value, the own keyed
    parameters as its parameters, its own words without ``=`` apart. The lint
    warns of none of them, and the drive-level reader reads no own parameter
    as a level."""
    text = deck_text(case_id)
    cards = source_cards(case_id)
    for ref, wanted in SOURCE_TEXTS[case_id].items():
        view = read_instance(cards[ref])
        assert view is not None, ref
        assert view.nodes == cards[ref].body.split()[1:3], ref
        assert view.source == wanted, ref
        assert view.value == wanted.value, ref
        assert view.model is None, ref
        assert view.param_pairs() == keyed_pairs(wanted), ref
        assert view.own_words == unkeyed(wanted), ref
        assert view.display_value() == shown(wanted), ref
        assert netlist_card_value(cards[ref]) == shown(wanted), ref
    assert lint_input(case_id) == []
    assert validate_netlist_arity(lex_deck(text).cards) == []
    graph = {c.ref: c for c in parse_netlist_graph(text, reader=LTSPICE_READER).components}
    for ref, wanted in SOURCE_TEXTS[case_id].items():
        assert graph[ref].value == shown(wanted), ref
        assert list(graph[ref].params) == keyed_pairs(wanted), ref
    # Each source's level: the value alone, never an AC magnitude after it.
    assert (
        parse_source_amplitudes(text)
        == {
            "deck/source_ac": {"V1": 1.0, "V2": 3.0, "V3": 1.0, "V4": 1.0},
            # A PWL whose points are scaled is not bounded by them.
            "deck/source_parameters": {},
        }[case_id]
    )


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
async def test_the_listings_read_a_source_by_the_rule_an_edit_does(
    case_id: str, state_no_sim, work_dir: Path
):
    """``inspect(kind="components")``, the netlist info and the hierarchy
    read every source of the decks both builds ran, with its value and own
    parameters as the card view has them."""
    path = work_dir / Path(rec.CASES.case(case_id).source).name
    path.write_bytes((INPUTS / rec.CASES.case(case_id).source).read_bytes())
    (result,) = await _run(
        state_no_sim, [{"kind": "components", "path": str(path), "detail": "full"}]
    )
    assert result["ok"], result
    rows = {row["reference"]: row for row in result["data"]["components"]}
    listed = {row["reference"]: row["value"] for row in extract_netlist_info(path)["components"]}
    hierarchy = await hierarchy_rows(state_no_sim, work_dir, case_id)
    for ref, wanted in SOURCE_TEXTS[case_id].items():
        assert rows[ref]["value"] == shown(wanted), ref
        assert rows[ref]["nodes"] == source_cards(case_id)[ref].body.split()[1:3], ref
        assert rows[ref].get("params", {}) == dict(keyed_pairs(wanted)), ref
        assert listed[ref] == shown(wanted), ref
        row = hierarchy[(ref,)]
        assert [node["name"] for node in row["nodes"]] == rows[ref]["nodes"], ref
        assert row["value"]["expression"] == wanted.value, ref


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
def test_a_comparison_sees_each_word_of_a_source(case_id: str):
    """A change to a word of a source's value (V4's time scale) or of one of
    its own parameters (I1's ``load``, an ``AC`` magnitude) is a change to the
    circuit, in both comparisons."""
    text = deck_text(case_id)
    changed = {
        "deck/source_parameters": [
            ("TIME_SCALE_FACTOR=2", "TIME_SCALE_FACTOR=3"),
            ("1m load", "1m"),
            ("Rser=1k Cpar=1p", "Rser=1k Cpar=2p"),
        ],
        "deck/source_ac": [("2u) AC 2", "2u) AC 3"), ("AC=6", "AC=7"), ("AC 2m", "AC 3m")],
    }[case_id]
    for old, new in changed:
        (card,) = [line for line in text.splitlines() if old in line]
        other = with_card(text, card, card.replace(old, new))
        assert not compare_graphs(text, other, reader=LTSPICE_READER).equivalent, old
        assert not no_structural_change(structural_delta(read_deck(text), read_deck(other))), old
    assert compare_graphs(text, text, reader=LTSPICE_READER).equivalent


@pytest.mark.parametrize("case_id", sorted(SOURCE_TEXTS))
def test_an_edit_through_the_card_view_keeps_a_sources_own_parameters(case_id: str):
    """``set_value``, which a random draw of a component writes with, replaces
    the value and keeps the own parameters; ``set_param`` sets an own one and
    refuses a keyword of the value, naming the fix."""
    for ref, wanted in SOURCE_TEXTS[case_id].items():
        card = fresh_card(case_id, ref)
        view = InstanceLine.from_card(card)
        view.set_value("7")
        assert after_nodes(card) == " ".join(["7", *wanted.own]), ref
        assert InstanceLine.from_card(card).source == SourceText("7", wanted.own), ref
    card = fresh_card("deck/source_parameters", "V4")
    InstanceLine.from_card(card).set_param("Rser", "2k")
    assert after_nodes(card) == "PWL TIME_SCALE_FACTOR=2 (0 4 1 4) Rser=2k"
    with pytest.raises(NetlistError, match=r"TIME_SCALE_FACTOR= is part of its value"):
        InstanceLine.from_card(card).set_param("TIME_SCALE_FACTOR", "3")
    assert after_nodes(card) == "PWL TIME_SCALE_FACTOR=2 (0 4 1 4) Rser=2k"


def test_a_source_that_plays_a_file_has_no_value_to_edit():
    """``V1 a b wavefile=...`` has its level from the file (wavefile-source-
    nodes), so an edit of its value is refused, naming what to change."""
    (card,) = [c for c in lex_deck(deck_text("deck/wavefile_nodes")).cards if c.name == "V1"]
    with pytest.raises(NetlistError, match=r"plays a \.wav file \(wavefile=\"level\.wav\"\)"):
        apply_value_to_instance(card, "5")


# --------------------------------------------------------------------------
# A .step with nothing to step
# --------------------------------------------------------------------------

#: What each build says of each deck: LTspice 26 reads neither line as a
#: directive, and XVII names what is missing.
STEP_REFUSED = {
    "current": {
        "deck/step_bare": "Expected device instantiation or directive here.",
        "deck/step_param_bare": "Expected number here.",
    },
    "xvii": {
        "deck/step_bare": "Empty .step command",
        "deck/step_param_bare": "Missing step range in .STEP command.",
    },
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", rec.cases_of("step-without-values"))
def test_a_step_with_nothing_to_step_stops_ltspice_and_is_refused_before_the_run(
    build: str, case_id: str
):
    assert not ran(build, case_id)
    log = read_spice_text(rec.recorded(build, f"{case_id}.log"))
    assert STEP_REFUSED[rec.generation(build)][case_id] in log
    blocking = [f["rule_id"] for f in lint_input(case_id) if f["severity"] == "error"]
    assert blocking == ["step-without-values-ltspice"]
    (step,) = [
        card for card in lex_deck(deck_text(case_id)).cards if directive_head(card) == ".step"
    ]
    assert validate_directive(step.body) is not None
    # As a sheet's text holds it: with a comment, and with another card after
    # a line break, which an export writes as a card of its own.
    assert validate_directive(f"{step.body} ; sweep it") is not None
    assert validate_directive(f"{step.body}\n.op") is not None
    assert validate_directive(f".op\n{step.body}") is not None


def test_a_step_with_values_and_a_comment_passes():
    assert validate_directive(".step param r list 1k 2k ; sweep it") is None
    assert validate_directive(".step param r list 1k 2k\n.op") is None


def test_no_recorded_step_that_ran_is_refused():
    """Every ``.step`` line of every recorded deck both builds ran passes the
    check: it refuses only what LTspice refuses."""
    checked = 0
    for case in rec.CASES.cases:
        if case.kind != "run" or not case.source.endswith(".cir"):
            continue
        if not all(
            rec.has(build, f"{case.case_id}.log") and ran(build, case.case_id)
            for build in rec.BUILDS
        ):
            continue
        for card in lex_deck(deck_text(case.case_id)).cards:
            if card.kind == "directive" and directive_head(card) == ".step":
                assert validate_directive(card.body) is None, (case.case_id, card.body)
                checked += 1
    assert checked > 10


# --------------------------------------------------------------------------
# Questions the code answered without a recording
# --------------------------------------------------------------------------


def _log(build: str, case_id: str) -> str:
    return read_spice_text(rec.recorded(build, f"{case_id}.log"))


#: The body LTspice XVII runs of a subcircuit defined twice: the last (2k).
#: LTspice 26 refuses the deck.
LAST_BODY_RUN_BY_XVII = 2000.0

#: Who reads the deck on each recorded build, as a run names it.
_RECORDED_READER = {
    "ltspice26": Producer("ltspice", "LTspice 26.1.1 for Windows", None),
    "ltspice17": Producer("ltspice", "Linear Technology Corporation LTspice XVII", None),
}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_subcircuit_defined_twice(build: str, tmp_path: Path):
    """LTspice 26 refuses the deck ("more than one sub-circuit definition with
    this name, which is ill-formed"), and the server's checks refuse it
    before a run; XVII runs the second body (2k), which the server reads for
    it (``spice_lex.definition_rule``)."""
    case_id = "deck/subckt_defined_twice"
    reader = _RECORDED_READER[build]
    text = deck_text(case_id)
    profile = SemanticProfile.of(reader, None)
    graph = parse_netlist_graph(text, reader=profile)
    path = INPUTS / rec.CASES.case(case_id).source
    lint = {
        f["rule_id"]
        for f in lint_deck(text, path, "ltspice", "LTspice", reader=reader)
        if f["severity"] == "error"
    }
    if rec.generation(build) == "xvii":
        assert ran(build, case_id)
        v_in = rec.operating_point(build, case_id, tmp_path)["v(in)"]
        assert v_in == LAST_BODY_RUN_BY_XVII
        (body,) = graph.subckts["amp"].components
        assert body.value is not None
        assert parse_spice_value(body.value) == v_in
        assert lint == set()
    else:
        assert not ran(build, case_id)
        assert LTSPICE_26_REFUSAL in _log(build, case_id)
        assert "amp" not in graph.subckts
        assert lint == {"subckt-defined-twice"}
        (record,) = graph.duplicate_subckts
        assert record.reason is not None and LTSPICE_26_REFUSAL in record.reason


#: What v(a) is when a build reads the copy of the data file beside the deck;
#: the copy in the folder the build was started in holds 0.75.
DATA_BESIDE_THE_DECK = 0.5


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("stem", ["relative_wavefile", "relative_pwl_file"])
def test_a_relative_data_file_is_read_beside_the_deck(build: str, stem: str, tmp_path: Path):
    """Both builds read ``data/level.wav`` and ``data/level.txt`` from the
    deck's folder, not the folder they were started in, and fail when only
    that folder holds the file: LTspice 26 "Could not open wavefile." or
    "File ... not found.", XVII "Could not open"."""
    raw = rec.decode(build, f"deck/{stem}", tmp_path).raw
    assert set(np.asarray(raw.get_wave("V(a)", 0)).round(6)) == {DATA_BESIDE_THE_DECK}
    alone = f"deck/{stem}_cwd_only"
    assert not ran(build, alone)
    log = _log(build, alone)
    assert "ould not open" in log or "not found." in log


def test_staging_copies_a_relative_data_file_and_names_the_copy(tmp_path: Path):
    """A staged run starts from a copy of the deck in a folder of its own,
    where a relative ``file=`` or ``wavefile=`` names no file, which both
    builds then fail to open (the test above). Staging copies the data file
    and the staged card names the copy by its whole path."""
    for stem, data in (("relative_wavefile", "level.wav"), ("relative_pwl_file", "level.txt")):
        root = tmp_path / stem
        (root / "data").mkdir(parents=True)
        deck = root / f"{stem}.cir"
        deck.write_bytes((INPUTS / "deck" / f"{stem}.cir").read_bytes())
        source = INPUTS / "deck" / "data" / data
        (root / "data" / data).write_bytes(source.read_bytes())
        staged = stage_deck(
            deck, tmp_path / f"stage_{stem}", [root], origin=deck, dialect="ltspice"
        )
        (reference,) = scan_data_references(lex_deck(staged.text).cards, "ltspice")
        assert Path(reference.raw_path).is_absolute()
        assert Path(reference.raw_path).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(
    "stem",
    [
        "absolute_wavefile",
        "absolute_pwl_file",
        "absolute_quoted_wavefile",
        "absolute_quoted_pwl_file",
    ],
)
def test_a_data_file_named_by_an_absolute_path_is_read(build: str, stem: str, tmp_path: Path):
    """A staged deck names the staged copy of each data file by its absolute
    path, in quotes when it holds a space; both builds read it."""
    raw = rec.decode(build, f"deck/{stem}", tmp_path).raw
    assert set(np.asarray(raw.get_wave("V(a)", 0)).round(6)) == {DATA_BESIDE_THE_DECK}


#: What v(a) is when LTspice 26 reads a relative data path on a card in an
#: included file: the copy beside the included file holds 0.75.
DATA_BESIDE_THE_INCLUDED_FILE = 0.75


@pytest.mark.parametrize("build", rec.BUILDS)
def test_ltspice_26_reads_an_included_files_relative_data_path_from_its_folder_and_xvii_from_the_decks(
    build: str, tmp_path: Path
):
    """The builds differ on a relative data path on a card in an included
    file: LTspice 26 reads it from the included file's folder, XVII from the
    deck's. Staging does not know which build runs the deck, so it
    establishes no folder for it and refuses the card
    (``data_file_unestablished``, ``tests/test_staged_data_files.py``)."""
    raw = rec.decode(build, "deck/included_relative_pwl_file", tmp_path).raw
    (level,) = set(np.asarray(raw.get_wave("V(a)", 0)).round(6))
    expected = {"xvii": DATA_BESIDE_THE_DECK, "current": DATA_BESIDE_THE_INCLUDED_FILE}
    assert level == expected[rec.generation(build)]
    assert not relative_data_path_established("ltspice", in_deck=False)
    assert relative_data_path_established("ltspice", in_deck=True)


#: The library each build reads for a ``.lib`` or ``.include`` that names a
#: file with no folder, by the output it gives (``libsearch/*.cir``): v(out)
#: of a 1 V input is 1 through the build's own UniversalOpAmp2.lib, 2 through
#: the stand-in beside the deck and 4 through the one beside the included
#: file; 3 through the made-up library the case puts in lib/sub and 5 through
#: the one in lib/cmp; ``None`` when the build reads no file and runs nothing.
#: The bipolar decks name a file only lib/cmp holds, and give v(out) no value.
BARE_LIBRARY_READ: dict[str, dict[str, float | None]] = {
    "current": {
        "lib_sub": 1.0,
        "include_sub": 1.0,
        "lib_beside": 2.0,
        "include_beside": 2.0,
        "lib_folder_spelled": None,
        "include_folder_spelled": None,
        "lib_missing": None,
        "include_missing": None,
        "lib_other_case": 1.0,
        "include_other_case": 1.0,
        "lib_sub_and_cmp": 5.0,
        "include_sub_and_cmp": 5.0,
        "nested_bare": 1.0,
        "nested_bare_beside_included": 4.0,
        "nested_bare_beside_deck": 1.0,
        "nested_bare_beside_both": 4.0,
    },
    "xvii": {
        "lib_sub": 1.0,
        "include_sub": 1.0,
        "lib_beside": 1.0,
        "include_beside": 1.0,
        "lib_folder_spelled": None,
        "include_folder_spelled": None,
        "lib_missing": None,
        "include_missing": None,
        "lib_other_case": 1.0,
        "include_other_case": 1.0,
        "lib_sub_and_cmp": 5.0,
        "include_sub_and_cmp": 3.0,
        "nested_bare": 1.0,
        "nested_bare_beside_included": 4.0,
        "nested_bare_beside_deck": 1.0,
        "nested_bare_beside_both": 4.0,
    },
}

#: Whether each build reads a file that only its lib/cmp holds, named bare.
BARE_CMP_NAME_READ = {
    "current": {"lib_cmp": True, "include_cmp": True},
    "xvii": {"lib_cmp": True, "include_cmp": False},
}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_where_each_build_reads_a_library_named_with_no_folder(build: str, tmp_path: Path):
    """A bare name is looked for in the build's own lib/sub and lib/cmp as
    well as beside the deck, and the builds differ on the order. LTspice 26
    reads a copy beside the deck first, and lib/cmp before lib/sub. XVII
    reads its lib/sub copy before one beside the deck; its ``.lib`` reads
    lib/cmp before lib/sub and its ``.include`` reads lib/sub alone. On both,
    a bare name in an included file is read beside that file before the
    library, and never beside the deck; ``sub/<name>`` is not found."""
    generation = rec.generation(build)
    for stem, expected in BARE_LIBRARY_READ[generation].items():
        case_id = f"libsearch/{stem}"
        if expected is None:
            assert not rec.has(build, f"{case_id}.raw"), case_id
            continue
        assert rec.operating_point(build, case_id, tmp_path)["v(out)"] == pytest.approx(
            expected, abs=1e-3
        ), case_id
    for stem, read in BARE_CMP_NAME_READ[generation].items():
        assert rec.has(build, f"libsearch/{stem}.raw") is read, stem


@pytest.mark.parametrize("build", rec.BUILDS)
def test_an_export_names_a_library_parts_model_file_with_no_folder(build: str):
    """A part from the build's library whose symbol names a model file of
    lib/sub is exported with a ``.lib`` card that names the file bare, so the
    exported deck relies on the lookup above."""
    libraries = [
        card.body.strip()
        for card in rec.export_cards(build, "libsearch/opamp_sheet")
        if card.body.lower().startswith(".lib")
    ]
    assert libraries == [".lib UniversalOpAmp2.lib"]


@pytest.mark.xfail(
    strict=True,
    raises=DeckStagingError,
    reason="staging looks for a library named with no folder beside the deck "
    "only, so it refuses a deck that both builds run from their own lib/sub",
)
def test_staging_finds_a_library_named_with_no_folder_in_the_simulators_library(
    tmp_path: Path,
):
    deck = tmp_path / "deck" / "lib_sub.cir"
    deck.parent.mkdir()
    deck.write_bytes((INPUTS / "libsearch" / "lib_sub.cir").read_bytes())
    library = tmp_path / "lib"
    (library / "sub").mkdir(parents=True)
    (library / "sub" / "UniversalOpAmp2.lib").write_bytes(
        (INPUTS / "libsearch" / "UniversalOpAmp2.lib").read_bytes()
    )
    staged = stage_deck(
        deck,
        tmp_path / "stage",
        None,
        origin=deck,
        dialect="ltspice",
        simulator_roots=[library],
    )
    assert library / "sub" / "UniversalOpAmp2.lib" in {entry.path for entry in staged.manifest}


#: ``V1 a 0 wavefile level.wav``, with no ``=``: both builds play the file, and
#: the source view reads ``wavefile level.wav`` as the source's value. The
#: reader of data cards (``scan_data_references``) reads it as playing the file,
#: so staging copies it and a recoverable run checks it is frozen.
PLAYED_BY_LTSPICE_AND_READ_AS_A_VALUE_BY_THE_SERVER = "wavefile level.wav"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_wavefile_written_without_equals_is_played(build: str, tmp_path: Path):
    raw = rec.decode(build, "deck/wavefile_no_equals", tmp_path).raw
    assert set(np.asarray(raw.get_wave("V(a)", 0)).round(6)) == {0.5}
    (card,) = [c for c in lex_deck(deck_text("deck/wavefile_no_equals")).cards if c.name == "V1"]
    line = read_instance(card)
    assert line is not None
    assert line.value == PLAYED_BY_LTSPICE_AND_READ_AS_A_VALUE_BY_THE_SERVER
    assert line.source is not None and line.source.played is None
    (reference,) = scan_data_references([card], "ltspice")
    assert reference.raw_path == "level.wav"


async def test_a_recoverable_run_does_not_refuse_a_wavefile_without_equals(
    config: ServerConfig, work_dir: Path
):
    """The card both builds play (the test above) is staged and its file
    frozen, so the deck check a recoverable run makes passes it, as it passes
    ``wavefile=`` (``test_a_recoverable_run_checks_a_source_that_plays_a_file``).
    What refuses this run, if anything, is a later stage, and names no file."""
    source = INPUTS / "deck" / "wavefile_no_equals.cir"
    deck = work_dir / source.name
    deck.write_bytes(source.read_bytes())
    (work_dir / "level.wav").write_bytes((INPUTS / "deck" / "level.wav").read_bytes())
    state = SessionState.create(config, available={"sim": type("LTspice", (FakeSim,), {})})
    args = RunExperimentsInput.model_validate(
        {
            "request_id": "recoverable-wavefile-no-equals",
            "circuits": [{"path": str(deck)}],
            "execution": {"recoverable": True, "wait_s": 0},
            "lint": "off",
        }
    )
    result = await handle_run_experiments(args, state)
    error = (result.structured_content or {}).get("error") or {}
    assert error.get("code") != "recovery_external_reader", error
    assert "wavefile" not in error.get("message", ""), error
    await state.settled()


#: Each spelling and the node voltage the deck gives when the directive is read.
DIRECTIVE_SPELLINGS = {
    "deck/directive_opt": 1230.0,
    "deck/directive_params": 2000.0,
    "deck/directive_function": 2000.0,
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", sorted(DIRECTIVE_SPELLINGS))
def test_a_short_or_variant_directive_name_is_read(build: str, case_id: str, tmp_path: Path):
    """``.opt``, ``.params`` and ``.function`` are read as ``.options``,
    ``.param`` and ``.func`` on both builds, and the checks pass each deck."""
    v_a = rec.operating_point(build, case_id, tmp_path)["v(a)"]
    assert v_a == pytest.approx(DIRECTIVE_SPELLINGS[case_id], rel=1e-6)
    assert refusals(case_id) == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_fourier_is_read_as_four(build: str):
    assert "Fourier components of V(a)" in _log(build, "deck/directive_fourier")
    assert refusals("deck/directive_fourier") == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_save_in_an_included_file_is_read(build: str, tmp_path: Path):
    """``probes.inc`` holds ``.save V(in)``: both builds save V(in) alone and
    so do not take the ``.meas`` of V(out) (LTspice 26 "Voltage not found.",
    XVII FAIL'ed). A list split between the deck and the file saves both."""
    traces, data = pair_run(build, "deck/save_in_include", tmp_path)
    assert traces == ["time", "V(in)"]
    taken = {
        name for name, entry in data["measurements"].items() if entry["values"][0] is not None
    }
    assert "vout" not in taken
    split = rec.decode(build, "deck/save_split_include", tmp_path / "split").raw
    assert split.get_trace_names() == ["time", "V(in)", "V(out)"]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_global_named_inside_a_body_is_the_global(build: str, tmp_path: Path):
    """v(c) is 6: the body's vdd is the global 5 V rail."""
    values = rec.operating_point(build, "deck/global_in_body", tmp_path)
    assert values["v(c)"] == pytest.approx(6.0, rel=1e-6)
    assert refusals("deck/global_in_body") == set()


#: How each build refuses a Z, O or U card naming a model nothing defines. The
#: server's checks pass all three decks: no rule asks whether an element's
#: model is defined, so the run is what fails.
UNDEFINED_ELEMENT_MODEL_PASSED_BY_THE_CHECKS = {
    "current": 'Undefined model "{model}".',
    "xvii": 'Unable to find definition of model "{model}"',
}


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(
    ("case_id", "model"),
    [
        ("deck/undefined_model_z", "mesmod"),
        ("deck/undefined_model_o", "lossy"),
        ("deck/undefined_model_u", "urcmod"),
    ],
)
def test_an_undefined_element_model_stops_the_run(build: str, case_id: str, model: str):
    """Every run fails the same way (a re-recording with ``--check`` reads
    each log back unchanged), and the failure is classified as a missing
    model naming it."""
    assert not ran(build, case_id)
    wording = UNDEFINED_ELEMENT_MODEL_PASSED_BY_THE_CHECKS[rec.generation(build)]
    assert wording.format(model=model) in _log(build, case_id)
    errors = extract_log_diagnostics(rec.recorded(build, f"{case_id}.log"))["errors"]
    assert classify_failure_code(errors) == ("missing_model", {"missing_refs": [model]})
    assert refusals(case_id) == set()


#: Both builds run ``10Ω`` as 10 ohms, and so does the server's value parser,
#: which skips any letter after a number; the lint warns of a non-ASCII suffix
#: (``value-suffix-nonascii``).
READ_AS_TEN_BY_LTSPICE_AND_BY_THE_VALUE_PARSER = "10Ω"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_value_written_with_an_ohm_sign_is_its_number(build: str, tmp_path: Path):
    """``10Ω`` runs as 10 ohms in UTF-8, in UTF-16 and in cp1253 on both
    builds (cp1252 has no ohm sign; XVII reads the UTF-8 bytes as two cp1252
    letters, which it skips as it skips any unit). The checks pass the
    decks, and the server's value parser reads the same 10."""
    for stem in ("ohm_utf8", "ohm_utf16le_bom", "ohm_cp1253"):
        assert rec.operating_point(build, f"deck/{stem}", tmp_path / stem)["v(a)"] == 10.0
        assert refusals(f"deck/{stem}") == set()
    assert parse_spice_value(READ_AS_TEN_BY_LTSPICE_AND_BY_THE_VALUE_PARSER) == 10.0


@pytest.mark.parametrize("build", rec.BUILDS)
def test_params_with_no_space_after_the_colon_is_passed(build: str, tmp_path: Path):
    """``X1 a 0 sub params:g=3`` runs with g=3 (3000 V) on both builds."""
    assert rec.operating_point(build, "deck/params_no_space", tmp_path)["v(a)"] == 3000.0
    assert refusals("deck/params_no_space") == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_lib_path_holding_a_space_is_one_path(build: str, tmp_path: Path):
    for stem in ("lib_path_space_unquoted", "lib_path_space_quoted"):
        assert rec.operating_point(build, f"deck/{stem}", tmp_path / stem)["v(a)"] == 2000.0
    # Both builds read an unquoted path holding a space as one path, and so
    # does the server (``deck_staging.scan_include_references``).
    assert refusals("deck/lib_path_space_quoted") == set()
    assert refusals("deck/lib_path_space_unquoted") == set()


#: The spelling of XAMP's node mid each build's ``.meas`` takes when the
#: settings save subcircuit nodes; on the defaults neither build takes either.
OWN_MEAS_SPELLING = {"current": "deck/meas_subckt_node_x", "xvii": "deck/meas_subckt_node_no_x"}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_measurement_of_a_node_inside_a_subcircuit(build: str):
    """LTspice 26 takes ``V(xamp:mid)`` and XVII ``V(amp:mid)``, each only with
    the subcircuit's nodes saved: on the defaults both fail (LTspice 26
    "Voltage not found.", XVII FAIL'ed), and the other build's spelling fails
    either way. Linted for the build that runs it, the other build's
    spelling is refused and the build's own is a warning
    (``tests/test_names_through_the_resolver.py``); for no known build,
    neither is refused, as which spelling the run takes is not established."""
    taken = OWN_MEAS_SPELLING[rec.generation(build)]
    for stem in ("deck/meas_subckt_node_x", "deck/meas_subckt_node_no_x"):
        for suffix in ("", "_saved"):
            data = parse_measurements(rec.recorded(build, f"{stem}{suffix}.log"))
            values = [entry["values"][0] for entry in data["measurements"].values()]
            if stem == taken and suffix:
                assert values == [0.5]
            else:
                assert values in ([], [None])
        refused = {
            f["rule_id"]
            for f in lint_input(stem, reader=rec.producer(build))
            if f["severity"] == "error"
        }
        assert refused == (set() if stem == taken else {"save-meas-coverage"})
        assert refusals(stem) == set()


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_dotted_path_through_an_instance_is_no_name_to_ltspice(build: str, tmp_path: Path):
    """``.save V(xamp.mid)`` stores nothing and ``.meas ... V(xamp.mid)``
    reads nothing on either build (LTspice 26 "Voltage not found.", XVII
    FAIL'ed); XVII does not refuse the ``.save`` for it, which still stores
    ``V(in)``. Linted for the build that runs it or for none, the ``.save``
    entry is a warning and the ``.meas`` is refused, both established."""
    case_id = "deck/save_subckt_dotted"
    log = rec.recorded(build, f"{case_id}.log")
    assert "Invalid .save" not in log.read_text(encoding="utf-8", errors="replace").replace(
        "\0", ""
    )
    values = [entry["values"] for entry in parse_measurements(log)["measurements"].values()]
    assert values in ([], [[]], [[None]])
    traces = rec.decode(build, case_id, tmp_path).raw.get_trace_names()
    assert sorted(name.lower() for name in traces) == ["time", "v(in)"]
    for options in ({}, {"reader": rec.producer(build)}):
        findings = lint_input(case_id, **options)
        rules = {(f["rule_id"], f["severity"]) for f in findings}
        assert ("save-meas-coverage", "error") in rules, options
        assert any(
            f["rule_id"] == "save-name-not-stored" and "xamp.mid" in str(f).lower()
            for f in findings
        ), options
        assert "save-meas-spelling-unestablished" not in {rule for rule, _ in rules}, options


#: The two spellings of each pair in ``deck/node_name_nonascii_case``.
NON_ASCII_CASE_PAIRS = (("Äb", "äb"), ("Maß", "MASS"))


def _one_node_by_route(build: str, first: str, second: str, scratch: Path) -> dict[str, bool]:
    """Whether each route that answers "are these two spellings one node"
    reads ``first`` and ``second`` as one node, for ``build``'s run."""
    deck = f"* pair\nI1 0 {first} 1m\nR1 {second} 0 1k\n.op\n.end\n"
    nets = flatten_graph(parse_netlist_graph(deck, reader=LTSPICE_READER)).nets
    stored = rec.decode(build, "deck/node_name_nonascii_case", scratch).raw.get_trace_names()
    found = {
        find_trace(stored, f"V({name})", xvii=build == "ltspice17", schematic=False)
        for name in (first, second)
    }
    probe = scratch / "probe.cir"
    probe.write_text(
        f"* probe\nV1 {first} 0 PULSE(0 1 0 1u 1u 1 2)\nR1 {first} 0 1k\n.save V({first})\n"
        f".tran 1m\n.meas tran x FIND V({second}) AT=0.5m\n.end\n",
        encoding="utf-8",
    )
    findings = lint_deck(
        probe.read_text(encoding="utf-8"), probe, "ltspice", "LTspice", reader=rec.producer(build)
    )
    return {
        "deck nets (netlist_graph.canon_net)": len(nets - {"0"}) == 1,
        "sheet nets (connectivity.fold_case)": fold_case(first) == fold_case(second),
        "trace lookup (trace_names.find_trace)": len(found) == 1 and None not in found,
        "lint (save-meas-coverage)": all(f["rule_id"] != "save-meas-coverage" for f in findings),
    }


#: How many routes read two node names that differ only in case beyond ASCII
#: otherwise than the build's recording, per build. LTspice 26 joins them,
#: ``ß`` with ``SS`` too; every route reads them apart through the one fold
#: (``device_names.fold_name``), which folds ASCII case only. A count may only
#: fall: a fix lowers it here in the same change.
NON_ASCII_CASE_DIFFERENCES = {"ltspice26": 4, "ltspice17": 0}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_ltspice26_joins_names_differing_in_case_beyond_ascii_which_every_route_reads_apart(
    build: str, tmp_path: Path
):
    """In ``deck/node_name_nonascii_case`` each current source drives one
    spelling and a resistor sits on the other. LTspice 26 reads ``Äb`` with
    ``äb`` and ``Maß`` with ``MASS`` as one node each (1 V across each
    resistor, 1 mA through it); XVII reads each spelling as its own node
    (each current source's node floats, no current flows in the resistors)."""
    case_id = "deck/node_name_nonascii_case"
    point = rec.operating_point(build, case_id, tmp_path / "op")
    joined = build == "ltspice26"
    if joined:
        assert point["i(r1)"] == pytest.approx(1e-3) and point["i(r2)"] == pytest.approx(1e-3)
        assert point["v(mass)"] == pytest.approx(1.0) and point["v(äb)"] == pytest.approx(1.0)
    else:
        assert point["i(r1)"] == pytest.approx(0, abs=1e-12) and point["i(r2)"] == pytest.approx(
            0, abs=1e-12
        )
        log = (
            rec.recorded(build, f"{case_id}.log")
            .read_text(encoding="utf-8", errors="replace")
            .replace("\0", "")
        )
        assert log.count("is floating and connected to current source") == 2
    differing = {
        route
        for index, (first, second) in enumerate(NON_ASCII_CASE_PAIRS)
        for route, one in _one_node_by_route(build, first, second, tmp_path / str(index)).items()
        if one != joined
    }
    assert len(differing) == NON_ASCII_CASE_DIFFERENCES[build], sorted(differing)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_options_seed_is_refused_and_draws_repeat_without_it(build: str, tmp_path: Path):
    """Neither build takes ``.options seed`` (LTspice 26 "syntax error", XVII
    "unrecognized option"), which the checks pass. With no seed, ``mc()``,
    ``gauss()`` and ``flat()`` draw the same numbers on every run of a build,
    and other numbers on the other build."""
    for stem in ("seed_7", "seed_7_again", "seed_8"):
        assert not ran(build, f"deck/{stem}")
    assert refusals("deck/seed_7") == set()
    first = rec.operating_point(build, "deck/seed_none", tmp_path / "first")
    again = rec.operating_point(build, "deck/seed_none_again", tmp_path / "again")
    assert first == again
    assert 1000.0 not in {first["v(a)"], first["v(b)"], first["v(c)"]}


#: The scopes that may ask for a part's other names (``section_sign_names``)
#: or for the name an ngspice copy of an export records (``exported_names``),
#: with the reason. A variation asks ``variations._other_names``, which reads
#: both, so a target answers to the same names on either simulator's copy.
PART_NAME_ASKERS = {
    "lib/spice_lex_ops.py:section_sign_names": "the one answer for a name holding the marker",
    "lib/spice_lex_ops.py:exported_names": "reads the record the copy writes",
    "lib/spice_lex_ops.py:exported_part": "a part's names on either copy of a deck",
    "lib/variations.py:_deck_targets": "reads the copy's record once per file",
    "lib/lint_rules.py:_instances": "reads the copy's record once per file",
    "lib/device_names.py:_own": "a result's names (section_sign_spellings), which LTspice writes",
}


def test_only_the_owners_ask_for_a_parts_other_names():
    import ast

    from tests._source_scan import modules, scopes

    asked = {"section_sign_names", "exported_names"}
    found = {
        f"{name}:{scope}"
        for name, tree in modules().items()
        for scope, nodes in scopes(tree)
        if any(
            isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None)) in asked
            for node in nodes
        )
    }
    assert found <= set(PART_NAME_ASKERS), sorted(found - set(PART_NAME_ASKERS))


def test_the_lint_reads_a_part_exported_with_a_section_sign_on_either_copy(tmp_path: Path):
    """The ``.save``/``.meas`` lint asks for a part's other names through the
    same answer a variation does (``spice_lex_ops.exported_part``). On the
    LTspice export, ``U1`` is the own name of ``X§U1``, and which instance
    LTspice reads it as is not recorded. On ngspice's copy, which renamed the
    part ``XU1``, ngspice's own reading decides: a colon path stores nothing.
    Read as LTspice would, the copy gives the export's answer, from its
    record of the name it changed."""
    from ltspice_mcp.lib.spice_lex_ops import ExportedPart, exported_names, exported_part

    text = (
        "* sheet\n.subckt blk a\nR1 a n 1k\nR2 n 0 1k\n.ends blk\n"
        "V1 in 0 1\nX§U1 in blk\n.save V(U1:n) V(in)\n.op\n.end\n"
    )
    export = tmp_path / "sheet.net"
    export.write_text(text, encoding="utf-8")
    _stem, data = deck_prep._read_export(export, for_ngspice=True)
    copy = decode_spice_bytes_with_encoding(data)[0]

    def findings(deck: str, dialect: str, simulator: str) -> list[tuple[str, str]]:
        build = "LTspice 26.1.1 for Windows" if dialect == "ltspice" else "ngspice-42"
        return [
            (f["rule_id"], f["subject"])
            for f in lint_deck(
                deck, export, dialect, simulator, reader=Producer(dialect, build, None)
            )
            if f["rule_id"].startswith("save-")
        ]

    unestablished = [("save-meas-spelling-unestablished", "V(U1:n)")]
    assert findings(text, "ltspice", "LTspice") == unestablished
    assert findings(copy, "ltspice", "LTspice") == unestablished
    assert findings(copy, "ngspice", "NGspiceSimulator") == [("save-name-not-stored", "V(U1:n)")]

    part = ExportedPart("X§U1", "XU1", "U1")
    assert exported_part("X§U1", exported_names(lex(text).cards)) == part
    assert exported_part("XU1", exported_names(lex(copy).cards)) == part


_MISSING_NODE_SAVES = ["raw/save_one_missing", "raw/save_only_missing"]


@pytest.mark.parametrize("case_id", _MISSING_NODE_SAVES)
@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_save_of_a_node_the_circuit_lacks_is_said_before_and_after_the_run(
    build: str, case_id: str, tmp_path: Path
):
    """``.save V(nothere)``, a node the divider lacks: neither build stores a
    trace for it, beside ``V(b)`` or alone (recorded). The lint warns before
    the run and the run names the entry after it, with the same reason."""
    text = deck_text(case_id)
    deck = INPUTS / rec.CASES.case(case_id).source
    producer = rec.producer(build)
    traces = [name for name, _ in first_plot_traces(rec.recorded(build, f"{case_id}.raw")) or []]
    assert not any("nothere" in name.lower() for name in traces), traces
    (warned,) = [
        f
        for f in lint_deck(text, deck, "ltspice", "LTspice", reader=producer)
        if f["rule_id"] == "save-name-not-stored"
    ]
    assert warned["subject"] == "V(nothere)"
    reason = warned["evidence"]["reason"]
    assert "no node nothere" in reason
    staged = tmp_path / deck.name
    shutil.copyfile(deck, staged)
    observed = _saves_observation(
        rec.recorded(build, f"{case_id}.raw"), staged, producer, None, "c"
    )
    assert observed is not None and "evidence" in observed
    assert observed["evidence"]["not_stored"] == [{"save": "V(nothere)", "reason": reason}]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_xvii_saves_every_signal_for_a_save_naming_only_a_node_the_circuit_lacks(
    build: str,
):
    """``raw/save_only_missing``: XVII refuses ``.save V(nothere)`` ("Invalid
    .save command") and stores every signal; LTspice 26 stores none. So a
    ``.meas`` of ``V(b)`` beside it is held back on LTspice 26 alone."""
    case_id = "raw/save_only_missing"
    traces = [name for name, _ in first_plot_traces(rec.recorded(build, f"{case_id}.raw")) or []]
    log = _log(build, case_id)
    text = deck_text(case_id).replace(".op", ".meas op vb find V(b)\n.op")
    deck = INPUTS / rec.CASES.case(case_id).source
    blocked = {
        f["subject"]
        for f in lint_deck(text, deck, "ltspice", "LTspice", reader=rec.producer(build))
        if f["rule_id"] == "save-meas-coverage"
    }
    if rec.generation(build) == "xvii":
        assert "Invalid .save command" in log
        assert "V(b)" in traces
        assert blocked == set()
    else:
        assert traces == []
        assert blocked == {"vb"}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_an_m_card_whose_model_is_a_subcircuit_is_refused_before_the_run(build: str):
    """``raw/msub_stored``: M1 names ``msub``, a ``.subckt``. Neither build
    runs it (recorded: no raw, and each log refuses the card), so the lint
    holds M1 back as a model the deck does not declare."""
    case_id = "raw/msub_stored"
    log = _log(build, case_id)
    if rec.generation(build) == "xvii":
        assert 'Unable to find definition of model "m1"' in log
    else:
        assert 'Consider using the prefix "X" instead of "M"' in log
    deck = INPUTS / rec.CASES.case(case_id).source
    refused = [
        f
        for f in lint_deck(
            deck_text(case_id), deck, "ltspice", "LTspice", reader=rec.producer(build)
        )
        if f["rule_id"] == "model-missing"
    ]
    assert [(f["subject"], f["severity"]) for f in refused] == [("M1", "error")]
    assert "raw/msub_stored" in refused[0]["evidence"]["reason"]
