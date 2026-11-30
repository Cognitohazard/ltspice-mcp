"""The rules of a component value edit, one parametrized test per rule.

Every expected card below follows from a rule stated in
``lib/component_value.py`` (its docstrings and the comment that heads each
element class) or in ``docs/design/mcp_surface.md``, not from what the editor
happens to write. Each row goes through the public ``apply_value_to_instance``
and takes a different path through it; a row for a dispatch letter that no
other test edits is the only path to that letter's entry.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.component_value import apply_value_to_instance
from ltspice_mcp.lib.spice_lex import emit, lex
from ltspice_mcp.lib.spice_lex_views import InstanceLine
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import handle_run_experiments
from tests.test_run_experiments import _args, _assert_schema, _deck


class Refused(str):
    """The ``match`` pattern of a refusal, where a row expects one."""


def _check(card_text: str, value: str, expected: str) -> None:
    """Apply ``value`` to ``card_text`` and check the card it becomes, or that
    the edit is refused with ``expected`` and the card is left as it was."""
    cards = lex(card_text + "\n").cards
    (card,) = [c for c in cards if c.kind == "instance"]
    if isinstance(expected, Refused):
        with pytest.raises(NetlistError, match=expected):
            apply_value_to_instance(card, value)
        assert emit(cards).strip() == card_text
    else:
        apply_value_to_instance(card, value)
        assert emit(cards).strip() == expected


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        # A card whose reference is not a bare word is not an element card.
        pytest.param(
            "R1=5 a b 1k", "2k", Refused("malformed instance card body"), id="reference-not-a-word"
        ),
        # A card is one line: a line feed or a carriage return would start another.
        pytest.param("R1 a b 1k", "{1\n+2}", Refused("single line"), id="line-feed"),
        pytest.param("R1 a b 1k", "{1\r+2}", Refused("single line"), id="carriage-return"),
        # Outside a source, a word after a KEY=VALUE would be read as a node.
        pytest.param(
            "R1 a b 1k",
            "tc=1 2k",
            Refused("trailing tokens after a KEY=VALUE"),
            id="word-after-key",
        ),
        # A coupling is refused by name, so the reply says which card to edit.
        pytest.param(
            "K1 L1 L2 1",
            "0.9",
            Refused(r"mutual-inductance K elements \(got 'K1'\)"),
            id="coupling",
        ),
    ],
)
def test_a_value_the_card_cannot_hold_is_refused(card: str, value: str, expected: str):
    _check(card, value, expected)


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        pytest.param("L1 a b 1u", "2u", "L1 a b 2u", id="value"),
        pytest.param("R1 a b 1k", "2k tc=1", "R1 a b 2k tc=1", id="value-and-key"),
        # A resistor's "1 k" puts a token where LTspice reads another node.
        pytest.param(
            "R1 a b 1k",
            "1 k",
            Refused(r"whitespace .* \(got 2 positional tokens\)"),
            id="two-words",
        ),
    ],
)
def test_a_passive_takes_one_value_and_keyed_parameters(card: str, value: str, expected: str):
    _check(card, value, expected)


def test_keyed_parameters_alone_edit_a_sources_parameters_and_keep_its_value():
    # edited_source: ``new`` keyed parameters alone is an edit of those.
    _check("V1 a 0 1", "Rser=2", "V1 a 0 1 Rser=2")


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        # A bare expression goes in the I= the card already has.
        pytest.param("B1 a 0 I=1", "3", "B1 a 0 I=3", id="keeps-current-type"),
        # One type at a time, so V= replaces I=.
        pytest.param("B1 a 0 I=1", "V=2", "B1 a 0 V=2", id="switches-type"),
    ],
)
def test_a_behavioural_source_carries_one_type_at_a_time(card: str, value: str, expected: str):
    _check(card, value, expected)


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        # KV form: the parameter is replaced.
        pytest.param(
            "E1 o 0 VALUE={V(i)}", "VALUE={2*V(i)}", "E1 o 0 VALUE={2*V(i)}", id="key-form"
        ),
        # Gain form: only the gain changes, and H keeps its control source.
        pytest.param("H1 o 0 Vs 2", "5", "H1 o 0 Vs 5", id="h-gain"),
        # A gain or KEY=VALUE parameters, not both.
        pytest.param(
            "E1 o 0 i 0 10", "20 m=2", Refused("single gain value .* not both"), id="gain-and-key"
        ),
        # "ctrl_ref gain" swaps the control source, which this card does not have.
        pytest.param(
            "F1 a 0", "V2 3", Refused("lacks the control-source ref slot"), id="no-control-source"
        ),
    ],
)
def test_a_controlled_source_takes_a_gain_or_keyed_parameters(
    card: str, value: str, expected: str
):
    _check(card, value, expected)


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        pytest.param("Q1 c b e 2N3904", "2N2222", "Q1 c b e 2N2222", id="bjt-model"),
        pytest.param("J1 d g s 2N5457", "J310", "J1 d g s J310", id="jfet-model"),
        pytest.param("X1 a b old", "XOR2", "X1 a b XOR2", id="subcircuit-name"),
        # A KEY=VALUE alone is a parameter; the model name stays.
        pytest.param("M1 d g s b NMOS", "W=10u", "M1 d g s b NMOS W=10u", id="key-alone"),
        pytest.param(
            "X1 a b sub", "s1 s2", Refused("X-instance value takes a single name"), id="two-names"
        ),
    ],
)
def test_a_device_takes_one_model_name_and_keyed_parameters(card: str, value: str, expected: str):
    _check(card, value, expected)


class TestThroughAnAssignVariation:
    """A caller of ``run_experiments`` whose assign variation names a card
    the editor refuses gets a failure of the case, and nothing is run."""

    async def test_a_card_whose_reference_is_not_a_word_is_no_target(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        # ``R1=5`` is not an element card, so no part of the deck is named
        # R1, and a target that names nothing is ``ambiguous_target``
        # (docs/design/mcp_surface.md, the failure codes).
        deck = _deck(
            work_dir / "keyed.cir", "* d\nV1 in 0 1\nR1=5 in 0 1k\nR2 in 0 1k\n.op\n.end\n"
        )
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck, "keyed-ref", variations=[{"kind": "assign", "assign": {"R1": ["2k"]}}]
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["submitted"] == 0
        assert [f["code"] for f in data["failures"]] == ["ambiguous_target"]

    async def test_an_assigned_value_with_a_line_break_is_refused_before_submission(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        deck = _deck(work_dir / "newline.cir")
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck, "newline", variations=[{"kind": "assign", "assign": {"R1": ["{1\n+2}"]}}]
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["submitted"] == 0
        (failure,) = data["failures"]
        assert failure["code"] == "submission_failed"
        assert "single-line" in failure["message"]


# A transistor's or diode's area factor follows its model name on the card:
# both builds read ``Q2 c2 b2 0 QN 2`` (three nodes), ``Q1 c b 0 0 QN 2``
# (four) and ``D1 d 0 DN 3`` as those devices at that area (recorded:
# deck/device_area), and export ``Q1 ... 2N2222 2`` and ``D1 ... 1N4148 3``
# from a symbol whose Value2 holds the area (export/attributes).
@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        pytest.param("Q1 c b e 2N3904", "2N3904 2", "Q1 c b e 2N3904 2", id="bjt-adds-area"),
        pytest.param(
            "Q1 c b e 2N3904 2", "2N2222 3", "Q1 c b e 2N2222 3", id="bjt-replaces-model-and-area"
        ),
        pytest.param("D1 a k 1N4148", "1N4148 3", "D1 a k 1N4148 3", id="diode-adds-area"),
        pytest.param("D1 a k 1N4148 3", "1N4148 2", "D1 a k 1N4148 2", id="diode-replaces-area"),
        pytest.param(
            "Q1 c b e s 2N3904", "2N3904 2", "Q1 c b e s 2N3904 2", id="bjt-keeps-substrate-node"
        ),
        pytest.param(
            "Q1 c b e 2N3904 2 ; matched pair",
            "2N2222 3",
            "Q1 c b e 2N2222 3 ; matched pair",
            id="comment-kept",
        ),
    ],
)
def test_a_bjt_or_diode_value_may_carry_an_area_after_its_model(
    card: str, value: str, expected: str
):
    _check(card, value, expected)


@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 2 3",
            Refused(r"'2N3904 2 3' is not a model name, then an optional area factor"),
            id="two-areas",
        ),
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 foo",
            Refused(r"'2N3904 foo' is not a model name, then an optional area factor"),
            id="word-after-model",
        ),
        pytest.param(
            "D1 a k 1N4148",
            "1N4148 1e999",
            Refused(r"'1N4148 1e999' is not a model name, then an optional area factor"),
            id="area-beyond-float-range",
        ),
        pytest.param(
            "M1 d g s b NMOS",
            "NMOS 2",
            Refused(
                r"is not a model name, then optional 'off' and KEY=VALUE parameters\. "
                r"Pass the model name alone"
            ),
            id="mosfet-takes-no-area",
        ),
    ],
)
def test_a_device_value_that_is_no_model_and_area_is_refused_and_the_card_kept(
    card: str, value: str, expected: str
):
    _check(card, value, expected)


# No recording of either build shows a card with ``off``, a JFET with an area
# factor, an area written as a braced expression or an area followed by
# parameters, so the value edit does not write one (the sheet ops, which
# LTspice netlists itself, accept them). An area written over a card's ``off``
# would drop it or set the two together, which no recording shows either.
@pytest.mark.parametrize(
    ("card", "value", "expected"),
    [
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 off",
            Refused(r"no recording shows how LTspice reads 'off' on a Q card"),
            id="bjt-off",
        ),
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 2 off",
            Refused(r"no recording shows how LTspice reads 'off' on a Q card"),
            id="bjt-area-and-off",
        ),
        pytest.param(
            "M1 d g s b NMOS",
            "NMOS off",
            Refused(r"no recording shows how LTspice reads 'off' on a M card"),
            id="mosfet-off",
        ),
        pytest.param(
            "J1 d g s NJF",
            "NJF 2",
            Refused(r"no recording shows how LTspice reads an area factor on a J card"),
            id="jfet-area",
        ),
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 {a}",
            Refused(r"no recording shows how LTspice reads an area factor in braces"),
            id="braced-area",
        ),
        pytest.param(
            "Q1 c b e 2N3904 temp=50",
            "2N3904 2",
            Refused(r"no recording shows how LTspice reads an area factor followed by KEY=VALUE"),
            id="area-before-kept-parameters",
        ),
        pytest.param(
            "Q1 c b e 2N3904",
            "2N3904 2 temp=60",
            Refused(r"no recording shows how LTspice reads an area factor followed by KEY=VALUE"),
            id="area-and-parameter-in-one-value",
        ),
        pytest.param(
            "Q1 c b e 2N3904 off",
            "2N2222 2",
            Refused(r"an area factor together with the 'off' the Q card already has"),
            id="area-over-existing-off",
        ),
    ],
)
def test_a_device_value_no_recording_shows_is_refused_and_the_card_kept(
    card: str, value: str, expected: str
):
    _check(card, value, expected)


def test_a_model_name_alone_replaces_the_model_and_keeps_the_area_after_it():
    """Guard: a value of one model name edits the model slot only, so an area
    factor already on the card stays after it."""
    _check("Q1 c b e 2N3904 2", "2N2222", "Q1 c b e 2N2222 2")
    _check("D1 a k 1N4148 3", "1N914", "D1 a k 1N914 3")


def test_the_card_refuses_what_the_sheet_accepts_for_want_of_a_recording():
    """The sheet ops and the value edit read ``MODEL [area] [off] KEY=VALUE``
    with the one function, but LTspice netlists the sheet itself, so the sheet
    takes ``off`` and a JFET area while the card refuses both until a
    recording shows LTspice reading them."""
    from ltspice_mcp.lib import component_value, schematic_ops

    assert schematic_ops.read_device_value is component_value.read_device_value
    schematic_ops._validate_component_value("Q1", "2N3904 off", "Q")
    schematic_ops._validate_component_value("J1", "NJF 2", "J")
    _check("J1 d g s NJF", "NJF 2", Refused("no recording shows how LTspice reads an area"))
    _check("Q1 c b e 2N3904", "2N3904 off", Refused("no recording shows how LTspice reads 'off'"))


def test_the_card_reader_peels_a_tail_the_value_edit_does_not_write():
    """Reading a card takes every tail a simulator reads after a model
    (``2 off`` on a JFET); the value edit writes only the recorded forms, so
    the same tail given as a value is refused."""
    (card,) = [c for c in lex("J1 d g s JN 2 off\n").cards if c.kind == "instance"]
    inst = InstanceLine.from_card(card)
    assert (inst.model, inst.value) == ("JN", "2 off")
    _check("J1 d g s JN", "JN 2 off", Refused("no recording shows how LTspice reads 'off'"))


class TestThroughEveryRoute:
    """A model and area factor reach the card through each caller of the
    value edit: an assign variation, a nested instance edit and the Python
    API, each staging the card the value edit writes."""

    _DECK = (
        "* area\nV1 c 0 5\nR1 c b 100k\nQ1 c b 0 QN\nD1 c 0 DN\n"
        ".model QN NPN\n.model DN D\n.op\n.end\n"
    )

    def test_an_assign_variation_stages_the_model_and_area(self, tmp_path: Path):
        from ltspice_mcp.lib.variations import (
            AssignVariation,
            CircuitDeck,
            expand_variations,
            materialize_variants,
        )

        circuit = CircuitDeck("dut", tmp_path / "dut.cir", self._DECK, ())
        variants = materialize_variants(
            circuit,
            expand_variations(
                [circuit],
                [AssignVariation(kind="assign", assign={"Q1": ["QN 2"], "D1": ["DN 3"]})],
            ),
            tmp_path / "staged",
        )
        (variant,) = variants
        assert "\nQ1 c b 0 QN 2\n" in variant.text
        assert "\nD1 c 0 DN 3\n" in variant.text

    def test_a_nested_instance_edit_stages_the_model_and_area(self, tmp_path: Path):
        from tests.test_nested_targeting import materialize, target_circuit

        circuit = target_circuit(tmp_path, device="Q0 p g 0 QN", model=".model QN NPN")
        (case,) = materialize(
            circuit,
            tmp_path,
            [
                {
                    "kind": "assign",
                    "instances": [
                        {"instance": ["XA", "Xleaf", "Q0"], "attribute": "value", "values": ["QN 4"]}
                    ],
                }
            ],
        )
        assert "Q0 p g 0 QN 4\n" in case.text
        # The other instance of the leaf keeps the card as it was.
        assert "Q0 p g 0 QN\n" in case.text

    def test_a_nested_instance_edit_refuses_two_areas(self, tmp_path: Path):
        from tests.test_nested_targeting import materialize, target_circuit

        circuit = target_circuit(tmp_path, device="Q0 p g 0 QN", model=".model QN NPN")
        with pytest.raises(NetlistError, match=r"is not a model name, then an optional area"):
            materialize(
                circuit,
                tmp_path,
                [
                    {
                        "kind": "assign",
                        "instances": [
                            {
                                "instance": ["XA", "Xleaf", "Q0"],
                                "attribute": "value",
                                "values": ["QN 4 5"],
                            }
                        ],
                    }
                ],
            )

    async def test_run_experiments_submits_the_model_and_area(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from ltspice_mcp.lib.experiment_runner import ExperimentRunner
        from tests.conftest import fake_simulator

        fake_simulator(monkeypatch, [])
        submit = ExperimentRunner.submit_netlist
        staged: list[str] = []

        def reading(self, netlist: Path, *args, **kwargs):
            staged.append(Path(netlist).read_text())
            return submit(self, netlist, *args, **kwargs)

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", reading)
        deck = _deck(work_dir / "area.cir", self._DECK)
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck, "area", variations=[{"kind": "assign", "assign": {"Q1": ["QN 2"]}}]
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["submitted"] == 1
        (text,) = staged
        assert "\nQ1 c b 0 QN 2\n" in text

    async def test_run_experiments_refuses_an_unrecorded_form_before_submission(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        deck = _deck(work_dir / "off.cir", self._DECK)
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck, "area-off", variations=[{"kind": "assign", "assign": {"Q1": ["QN off"]}}]
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["submitted"] == 0
        (failure,) = data["failures"]
        assert failure["code"] == "submission_failed"
        assert "no recording shows how LTspice reads 'off'" in failure["message"]

    def test_the_python_api_refuses_two_areas_before_submission(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        from tests.conftest import SyncApi

        deck = _deck(work_dir / "two.cir", self._DECK)
        reply = SyncApi(state_with_sim).run_experiments(
            request_id="area-api",
            circuits=[{"path": str(deck), "id": "dut"}],
            variations=[{"kind": "assign", "assign": {"Q1": ["QN 2 3"]}}],
            wait=False,
        )
        assert reply["completeness"]["submitted"] == 0
        (failure,) = reply["failures"]
        assert failure["code"] == "submission_failed"
        assert "'QN 2 3' is not a model name, then an optional area factor" in failure["message"]


@pytest.mark.parametrize(
    ("value", "missing"),
    [pytest.param("QN 2", [], id="declared-model"), pytest.param("QX 2", ["Q1"], id="undeclared")],
)
def test_model_missing_reads_the_model_before_the_area_on_an_edited_card(
    tmp_path: Path, value: str, missing: list[str]
):
    """The lint rule reads the model name, not the area factor after it, on
    the card the value edit writes."""
    from ltspice_mcp.lib.lint_rules import lint_deck

    cards = lex("* t\nV1 c 0 5\nR1 c b 100k\nQ1 c b 0 QN\n.model QN NPN\n.op\n.end\n").cards
    (card,) = [c for c in cards if c.kind == "instance" and c.name == "Q1"]
    apply_value_to_instance(card, value)
    findings = lint_deck(emit(cards), tmp_path / "deck.cir", None, "LTspice")
    assert [f["subject"] for f in findings if f["rule_id"] == "model-missing"] == missing
    if missing:
        (finding,) = [f for f in findings if f["rule_id"] == "model-missing"]
        assert finding["evidence"]["model"] == "QX"
