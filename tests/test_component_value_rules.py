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
