"""Tests for ``lib/spice_lex.py`` and ``lib/spice_lex_views.py``.

Three layers of coverage:

1. Layer 3 body tokenizer — one fixture per transition-table row.
2. Layer 1 lexer — round-trip byte-identical on representative netlists.
3. Layer 2 typed views — parse + mutate + re-emit.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.instance_targeting import InstanceEdit, apply_edit
from ltspice_mcp.lib.netlist_diff import read_deck, structural_delta
from ltspice_mcp.lib.netlist_graph import compare_graphs
from ltspice_mcp.lib.spice_lex import (
    SpiceCard,
    SpiceLexError,
    SpiceLexErrorCategory,
    Token,
    TokenKind,
    directive_head,
    emit,
    extract_meas_name,
    iter_body,
    iter_by_kind,
    lex,
    lex_deck,
    lex_for_edit,
    tokenize_body,
)
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    MeasCard,
    ModelCard,
    ParamCard,
    SubcktCard,
    body_has_stray_kv_remnant,
    find_model,
    iter_instances,
    iter_models,
    read_source_text,
)
from tests.conftest import LTSPICE_READER

# ---------------------------------------------------------------------------
# Layer 3: body tokenizer
# ---------------------------------------------------------------------------


class TestTokenizeBody:
    def test_empty(self) -> None:
        assert tokenize_body("") == []

    def test_whitespace_only(self) -> None:
        assert tokenize_body("   \t  ") == []

    def test_single_bare(self) -> None:
        toks = tokenize_body("R1")
        assert toks == [Token(TokenKind.BARE, "R1", body_offset=0, body_length=2)]

    def test_multiple_bare(self) -> None:
        toks = tokenize_body("R1 n1 n2 1k")
        assert [t.kind for t in toks] == [TokenKind.BARE] * 4
        assert [t.text for t in toks] == ["R1", "n1", "n2", "1k"]

    def test_quoted_string(self) -> None:
        toks = tokenize_body('M1 d g s b "NMOS_lvt" W=10u')
        # M1, d, g, s, b → 5 BARE; then QUOTED, then KEY_VALUE.
        assert toks[5].kind == TokenKind.QUOTED
        assert toks[5].text == '"NMOS_lvt"'

    def test_standalone_equals_in_meas_when_clause(self) -> None:
        # `.MEAS WHEN mag(V(out))=0.7` — `=` is a comparison, not a
        # key-value assignment. The `=` passes through as TokenKind.EQUALS
        # because the preceding atom is PARENED, not BARE/QUOTED.
        toks = tokenize_body("WHEN mag(V(out))=0.7")
        kinds = [t.kind for t in toks]
        assert TokenKind.EQUALS in kinds
        assert TokenKind.PARENED in kinds

    def test_braced_expression(self) -> None:
        toks = tokenize_body("R1 n1 n2 {2*Rd}")
        assert toks[3].kind == TokenKind.BRACED
        assert toks[3].text == "{2*Rd}"

    def test_braced_with_nested_parens(self) -> None:
        toks = tokenize_body("R1 n1 n2 {2*max(kp_n,kp_min)}")
        assert toks[3].kind == TokenKind.BRACED
        assert toks[3].text == "{2*max(kp_n,kp_min)}"

    def test_parened_group(self) -> None:
        toks = tokenize_body(".MODEL FOO NMOS (VTO=0.7 KP=100u)")
        # .MODEL FOO NMOS as 3 BARE then PARENED
        assert toks[0].kind == TokenKind.BARE
        assert toks[3].kind == TokenKind.PARENED
        assert toks[3].text == "(VTO=0.7 KP=100u)"

    def test_key_value_simple(self) -> None:
        toks = tokenize_body("M1 d g s NMOS W=10u")
        kv = toks[-1]
        assert kv.kind == TokenKind.KEY_VALUE
        assert kv.key == "W"
        assert kv.value == "10u"
        assert kv.text == "W=10u"

    def test_key_value_with_braced_value(self) -> None:
        toks = tokenize_body("M1 d g s NMOS W={2*W0}")
        kv = toks[-1]
        assert kv.kind == TokenKind.KEY_VALUE
        assert kv.key == "W"
        assert kv.value == "{2*W0}"

    def test_key_value_with_quoted_value(self) -> None:
        toks = tokenize_body('M1 d g s b "NMOS_lvt" W=10u L="100n"')
        # find the L= KEY_VALUE
        kv = next(t for t in toks if t.kind == TokenKind.KEY_VALUE and t.key == "L")
        assert kv.value == '"100n"'

    def test_key_value_whitespace_around_eq(self) -> None:
        toks = tokenize_body("R1 n1 n2 1k TC = 0.001")
        kv = next(t for t in toks if t.kind == TokenKind.KEY_VALUE)
        assert kv.key == "TC"
        assert kv.value == "0.001"

    def test_key_value_function_call_with_whitespace_around_eq(self) -> None:
        toks = tokenize_body("V = if(V(in)>1, 5, 0)")
        assert [(t.kind, t.text) for t in toks] == [(TokenKind.KEY_VALUE, "V=if(V(in)>1, 5, 0)")]
        assert toks[0].key == "V"
        assert toks[0].value == "if(V(in)>1, 5, 0)"

    def test_key_value_operator_after_call_is_one_token(self) -> None:
        # An unbraced behavioural expression with an operator AFTER a V()/I()
        # call must stay one KEY_VALUE — not split into ``V=V(in)`` plus a
        # stray ``*2`` that reads back truncated and corrupts a value-edit.
        toks = tokenize_body("V=V(in)*2")
        assert [(t.kind, t.text) for t in toks] == [(TokenKind.KEY_VALUE, "V=V(in)*2")]
        assert toks[0].key == "V"
        assert toks[0].value == "V(in)*2"

    def test_key_value_operator_between_two_calls_is_one_token(self) -> None:
        toks = tokenize_body("V=V(p)-V(n)")
        assert [(t.kind, t.text) for t in toks] == [(TokenKind.KEY_VALUE, "V=V(p)-V(n)")]
        assert toks[0].value == "V(p)-V(n)"

    def test_key_value_current_division_after_call_is_one_token(self) -> None:
        toks = tokenize_body("I=V(n)/1k")
        assert [(t.kind, t.text) for t in toks] == [(TokenKind.KEY_VALUE, "I=V(n)/1k")]
        assert toks[0].value == "V(n)/1k"

    def test_key_value_braced_with_trailing_operator_is_one_token(self) -> None:
        toks = tokenize_body("V={V(in)*3}*2")
        assert [(t.kind, t.text) for t in toks] == [(TokenKind.KEY_VALUE, "V={V(in)*3}*2")]
        assert toks[0].value == "{V(in)*3}*2"

    def test_glued_operator_chain_does_not_swallow_next_keyed_param(self) -> None:
        # A following ``key=`` separated by whitespace must stay its own token,
        # and even a missing space before it must not be swallowed.
        toks = tokenize_body("R=1k tc=0.1")
        kvs = [(t.key, t.value) for t in toks if t.kind == TokenKind.KEY_VALUE]
        assert kvs == [("R", "1k"), ("tc", "0.1")]
        glued = tokenize_body("V=V(in) tc=0.1")
        kvs2 = [(t.key, t.value) for t in glued if t.kind == TokenKind.KEY_VALUE]
        assert kvs2 == [("V", "V(in)"), ("tc", "0.1")]

    @pytest.mark.parametrize(
        ("body", "key", "value"),
        [
            ("M1 d g s s N1 L=1u W=1u IC=1,2,3", "IC", "1,2,3"),
            ("Q1 c b e QN IC=0.7, 5", "IC", "0.7,5"),
            ("R1 a 0 1k tc=0.001,1e-6", "tc", "0.001,1e-6"),
            ("R1 a 0 1k tc={a} ,{b}", "tc", "{a},{b}"),
        ],
    )
    def test_comma_continued_value_is_one_key_value(self, body, key, value) -> None:
        # ``IC=1,2,3`` / ``tc=a,b`` is one value written as a list. Split at the
        # commas it would leave bare remnants after the key=value, which read
        # back as an unparseable card.
        toks = tokenize_body(body)
        assert [(t.key, t.value) for t in toks if t.kind == TokenKind.KEY_VALUE][-1] == (
            key,
            value,
        )
        assert not body_has_stray_kv_remnant(body)
        kv = toks[-1]
        assert body[kv.body_offset : kv.body_end].endswith(value.split(",")[-1])

    def test_comma_before_the_next_key_does_not_join_it(self) -> None:
        # Model parameter lists separate keys with commas; the next key=value
        # stays its own token.
        toks = tokenize_body("Is=1e-14, N=1.05,Rs=0.1")
        assert [(t.key, t.value) for t in toks] == [
            ("Is", "1e-14"),
            ("N", "1.05"),
            ("Rs", "0.1"),
        ]

    def test_stray_remnant_detector_glued_vs_spaced(self) -> None:
        # The glued operator forms now parse cleanly (no remnant); the spaced
        # form (operators surrounded by whitespace) still cannot be re-joined
        # unambiguously, so it is flagged rather than silently truncated.
        assert not body_has_stray_kv_remnant("V=V(in)*2")
        assert not body_has_stray_kv_remnant("V=V(p)-V(n)")
        assert body_has_stray_kv_remnant("V = V(a) + V(b)")

    def test_comment_trail_semicolon(self) -> None:
        toks = tokenize_body("R1 n1 n2 1k ; this is a comment")
        assert toks[-1].kind == TokenKind.COMMENT_TRAIL
        assert toks[-1].text.startswith(";")

    def test_comment_trail_dollar(self) -> None:
        toks = tokenize_body("R1 n1 n2 1k $ HSPICE-style comment")
        assert toks[-1].kind == TokenKind.COMMENT_TRAIL
        assert toks[-1].text.startswith("$")

    def test_semicolon_inside_braces_is_literal(self) -> None:
        # ; inside {} should not start a comment.
        toks = tokenize_body("R1 n1 n2 {a;b}")
        assert toks[3].kind == TokenKind.BRACED
        assert toks[3].text == "{a;b}"

    def test_paren_inside_braces_is_literal(self) -> None:
        toks = tokenize_body("R1 n1 n2 {f(x)}")
        assert toks[3].kind == TokenKind.BRACED
        assert "(" in toks[3].text and ")" in toks[3].text

    def test_single_quote_inside_braces_is_opaque(self) -> None:
        # A single-quoted string inside {...} is opaque, matching the
        # double-quote handling and the documented contract: a brace inside the
        # quotes must not count toward nesting. Before the fix a single quote was
        # passed through, so the inner '}' closed the group early and the deck
        # failed to lex.
        toks = tokenize_body("R1 n1 n2 {'}'}")
        assert toks[3].kind == TokenKind.BRACED
        assert toks[3].text == "{'}'}"

    def test_unbalanced_brace_raises(self) -> None:
        with pytest.raises(SpiceLexError):
            tokenize_body("R1 n1 n2 {a*b")

    def test_unbalanced_paren_raises(self) -> None:
        with pytest.raises(SpiceLexError):
            tokenize_body(".MODEL FOO NMOS (VTO=0.7")

    @pytest.mark.parametrize(
        ("body", "quote"),
        [
            ('M1 d g s "unterminated W=10u', '"'),
            ("R1 n1 n2 r='(a + b", "'"),
            ("R1 n1 n2 r={a+'b}", "'"),
        ],
        ids=["double", "single", "single-in-braces"],
    )
    def test_unterminated_quote_is_reported_at_the_quote(self, body: str, quote: str) -> None:
        # The hint names the quote that was opened, and the position is that
        # quote's, also when it sits inside a braced expression.
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body(body)
        assert ei.value.category == SpiceLexErrorCategory.UNTERMINATED_QUOTE
        assert ei.value.position == body.index(quote)
        assert ei.value.suggestion == f"add a closing {quote} after the opening quote"

    def test_single_quoted_expression_is_one_value(self) -> None:
        # ngspice numparam spells expressions in single quotes; the spaces and
        # parentheses inside belong to the value, not to the token stream.
        toks = tokenize_body("R1 n1 n2 r='(a + b)*2' tc=0")
        assert [(t.kind, t.text) for t in toks[3:]] == [
            (TokenKind.KEY_VALUE, "r='(a + b)*2'"),
            (TokenKind.KEY_VALUE, "tc=0"),
        ]
        assert toks[3].value == "'(a + b)*2'"

    def test_stray_close_brace_raises(self) -> None:
        with pytest.raises(SpiceLexError):
            tokenize_body("R1 n1 n2 1k}")

    def test_leading_equals_passes_through(self) -> None:
        # ``=foo`` at body start has no preceding key, so the `=` passes
        # through as a standalone EQUALS token (no parse error).
        toks = tokenize_body("=foo")
        assert toks[0].kind == TokenKind.EQUALS
        assert toks[1].kind == TokenKind.BARE

    def test_quoted_with_spaces_inside(self) -> None:
        toks = tokenize_body('"a b c" "d e"')
        assert len(toks) == 2
        assert all(t.kind == TokenKind.QUOTED for t in toks)
        assert toks[0].text == '"a b c"'

    def test_comma_is_token_boundary_outside_groups(self) -> None:
        toks = tokenize_body("a,b,c")
        assert [t.text for t in toks] == ["a", "b", "c"]


class TestInterop:
    def test_cards_from_path_round_trip(self, tmp_path) -> None:
        text = "* test\nR1 a b 1k\n.END\n"
        p = tmp_path / "t.cir"
        p.write_text(text, newline="\n")
        from ltspice_mcp.lib.spice_lex import cards_from_path

        result = cards_from_path(p)
        assert result.warnings == []
        assert emit(result.cards) == text

    def test_cards_from_path_handles_utf16_bom(self, tmp_path) -> None:
        from ltspice_mcp.lib.spice_lex import cards_from_path

        text = ".MODEL FOO NMOS(VTO=0.7)\n"
        p = tmp_path / "utf16.lib"
        p.write_bytes(b"\xff\xfe" + text.encode("utf-16-le"))
        result = cards_from_path(p)
        assert any(c.kind == "model" for c in result.cards)


class TestOps:
    """Cross-card transformation passes (lib/spice_lex_ops.py)."""

    def test_inject_card_before_end(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import inject_card_before_end

        text = "R1 a b 1k\n.END\n"
        cards = lex(text).cards
        new = inject_card_before_end(cards, ".MODEL FOO NMOS(VTO=0.7)\n")
        assert new.kind == "model"
        # Verify it landed before the .END.
        kinds = [c.kind for c in cards]
        end_idx = kinds.index("end")
        assert kinds[end_idx - 1] == "model"

    def test_inject_card_when_no_end_appends(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import inject_card_before_end

        text = "R1 a b 1k\n"
        cards = lex(text).cards
        new = inject_card_before_end(cards, ".MODEL FOO NMOS(VTO=0.7)\n")
        assert new is cards[-1]

    def test_inject_card_no_end_no_trailing_newline(self) -> None:
        # Deck with no .END and no final newline: emit must not glue
        # the appended card onto the predecessor's last line.
        from ltspice_mcp.lib.spice_lex_ops import inject_card_before_end

        text = "R1 a b 1k"  # no trailing newline
        cards = lex(text).cards
        inject_card_before_end(cards, ".MODEL FOO NMOS(VTO=0.7)\n")
        out = emit(cards)
        # The two cards must be on separate lines, not glued.
        assert "1k.MODEL" not in out
        assert "1k\n.MODEL" in out

    def test_inject_card_without_trailing_newline_before_end(self) -> None:
        # The injected card's OWN text lacks a trailing newline. When it lands
        # before .END, emit must not glue ".END" onto its last line — the
        # predecessor guard only fixes the line before the insertion point.
        from ltspice_mcp.lib.spice_lex_ops import inject_card_before_end

        cards = lex("R1 a b 1k\n.END\n").cards
        inject_card_before_end(cards, ".MODEL FOO NMOS(VTO=0.7)")  # no trailing \n
        out = emit(cards)
        assert "NMOS(VTO=0.7).END" not in out
        assert "NMOS(VTO=0.7)\n.END" in out

    def test_inject_card_before_end_predecessor_missing_newline(self) -> None:
        # Same defect can hit when .END is present but the card before
        # .END lacks a trailing newline (rare but possible after
        # external editors).
        from ltspice_mcp.lib.spice_lex_ops import inject_card_before_end

        # Build a card list manually: instance card without trailing \n
        # then .END. The lexer wouldn't normally produce this from
        # text, so we patch the raw_lines directly to simulate it.
        cards = lex("R1 a b 1k\n.END\n").cards
        cards[0].raw_lines = ["R1 a b 1k"]  # strip trailing newline
        inject_card_before_end(cards, ".MODEL FOO NMOS(VTO=0.7)\n")
        out = emit(cards)
        assert "1k.MODEL" not in out
        assert "1k\n.MODEL" in out

    def test_injected_lines_take_the_files_line_break(self) -> None:
        """A block lexed from text with LF line breaks lands in a CRLF file with
        CRLF ones, each of its lines and a predecessor missing one alike."""
        from ltspice_mcp.lib.spice_lex_ops import inject_cards_before_end

        cards = lex("* t\r\nR1 a b 1k\r\n.END\r\n").cards
        cards[1].raw_lines = ["R1 a b 1k"]  # strip trailing newline
        inject_cards_before_end(cards, lex(".SUBCKT S a\nR2 a 0 1\n.ENDS S").cards)
        assert emit(cards) == "* t\r\nR1 a b 1k\r\n.SUBCKT S a\r\nR2 a 0 1\r\n.ENDS S\r\n.END\r\n"

    def test_rename_subckt_atomic(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import rename_subckt

        text = ".SUBCKT INV in out\nM1 out in 0 0 NMOS\n.ENDS INV\nX1 a b INV\nX2 c d INV\n"
        cards = lex(text).cards
        n = rename_subckt(cards, "INV", "BUF")
        assert n >= 4  # opener + closer + 2 X-callers (and scope updates)
        out = emit(cards)
        assert "INV" not in out
        # Opener, closer name, and both X-callers all use BUF.
        assert out.count("BUF") >= 4

    def test_rename_subckt_updates_body_card_scopes(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import rename_subckt

        text = ".SUBCKT INV in out\nR1 in out 1k\n.ENDS INV\n"
        cards = lex(text).cards
        rename_subckt(cards, "INV", "BUF")
        # The R1 card's scope should now be ("BUF",).
        r1 = next(c for c in cards if c.name == "R1")
        assert r1.scope == ("BUF",)

    def test_rename_subckt_validates_x_callers_first(self) -> None:
        # If any X-caller fails to parse, rename_subckt must raise
        # before any mutation lands.
        from ltspice_mcp.lib.spice_lex import SpiceLexError
        from ltspice_mcp.lib.spice_lex_ops import rename_subckt

        text = ".SUBCKT INV in out\n.ENDS INV\nX1 a b INV\n"
        cards = lex(text).cards
        # Corrupt one X-caller body so InstanceLine.from_card raises.
        cards[2].body = ""  # empty body — instance parse will fail
        cards[2].body_layout = []

        opener_body_before = cards[0].body
        with pytest.raises(SpiceLexError):
            rename_subckt(cards, "INV", "BUF")
        # Opener was not mutated despite being valid.
        assert cards[0].body == opener_body_before

    def test_rename_model_top_level(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import rename_model

        text = ".MODEL NMOS1 NMOS(VTO=0.7)\nM1 d g s b NMOS1 W=10u\nM2 d g s b NMOS1 W=20u\n"
        cards = lex(text).cards
        n = rename_model(cards, "NMOS1", "NMOS_v2")
        assert n == 3  # model + 2 instances
        out = emit(cards)
        assert "NMOS1" not in out
        assert out.count("NMOS_v2") == 3

    def test_rename_model_visible_in_inner_scope(self) -> None:
        from ltspice_mcp.lib.spice_lex_ops import rename_model

        text = (
            ".MODEL NMOS1 NMOS(VTO=0.7)\n"
            ".SUBCKT INV in out\n"
            "M1 out in 0 0 NMOS1 W=10u\n"
            ".ENDS INV\n"
        )
        cards = lex(text).cards
        n = rename_model(cards, "NMOS1", "NMOS_v2")
        # Outer model + inner instance.
        assert n == 2
        out = emit(cards)
        assert "NMOS1" not in out


class TestFindMatchingEnds:
    """Direct tests for the cross-card .SUBCKT / .ENDS matcher."""

    def test_simple_subckt(self) -> None:
        from ltspice_mcp.lib.spice_lex import find_matching_ends

        cards = lex(".SUBCKT INV in out\nR1 in out 1k\n.ENDS\n").cards
        opener_idx = next(i for i, c in enumerate(cards) if c.kind == "subckt")
        closer_idx = find_matching_ends(cards, opener_idx)
        assert closer_idx is not None
        assert cards[closer_idx].kind == "ends"

    def test_nested_subckt_outer_closer(self) -> None:
        from ltspice_mcp.lib.spice_lex import find_matching_ends

        text = (
            ".SUBCKT OUTER a b\n"
            ".SUBCKT INNER x y\n"
            "R1 x y 1k\n"
            ".ENDS INNER\n"
            "R2 a b 2k\n"
            ".ENDS OUTER\n"
        )
        cards = lex(text).cards
        outer_idx = next(
            i for i, c in enumerate(cards) if c.kind == "subckt" and c.name == "OUTER"
        )
        closer_idx = find_matching_ends(cards, outer_idx)
        assert closer_idx is not None
        assert cards[closer_idx].name == "OUTER"

    def test_nested_subckt_inner_closer(self) -> None:
        from ltspice_mcp.lib.spice_lex import find_matching_ends

        text = ".SUBCKT OUTER a b\n.SUBCKT INNER x y\nR1 x y 1k\n.ENDS INNER\n.ENDS OUTER\n"
        cards = lex(text).cards
        inner_idx = next(
            i for i, c in enumerate(cards) if c.kind == "subckt" and c.name == "INNER"
        )
        closer_idx = find_matching_ends(cards, inner_idx)
        assert closer_idx is not None
        assert cards[closer_idx].name == "INNER"

    def test_missing_closer_returns_none(self) -> None:
        from ltspice_mcp.lib.spice_lex import find_matching_ends

        # EOF before the closing .ENDS — lex still produces the cards
        # but find_matching_ends should report None.
        cards = lex(".SUBCKT INV in out\nR1 in out 1k\n").cards
        opener_idx = next(i for i, c in enumerate(cards) if c.kind == "subckt")
        assert find_matching_ends(cards, opener_idx) is None


class TestSpiceCardTypedAccessors:
    """``model_name`` / ``param_name`` / ``instance_ref`` / ``subckt_name`` / ``meas_label``."""

    def test_model_name(self) -> None:
        cards = lex(".MODEL FOO NMOS(VTO=0.7)\n").cards
        assert cards[0].model_name == "FOO"
        assert cards[0].instance_ref is None
        assert cards[0].param_name is None

    def test_quoted_model_name(self) -> None:
        cards = lex('.MODEL "NMOS_lvt" NMOS(VTO=0.7)\n').cards
        assert cards[0].model_name == "NMOS_lvt"
        assert ModelCard.from_card(cards[0]).name == "NMOS_lvt"
        assert find_model(cards, "NMOS_lvt") is not None

    def test_param_name(self) -> None:
        cards = lex(".PARAM Vdd=5\n").cards
        assert cards[0].param_name == "Vdd"
        assert cards[0].model_name is None

    @pytest.mark.parametrize(
        "line", [".PARAM Vdd = 5", ".PARAM Vdd =5", ".param  Vdd=  {2*x}", ".PARAM\tVdd\t=\t5"]
    )
    def test_param_name_with_whitespace_around_equals(self, line: str) -> None:
        assert lex(line + "\n").cards[0].param_name == "Vdd"

    @pytest.mark.parametrize("head", [".params", ".PARAMS"])
    def test_params_is_a_param_card(self, head: str) -> None:
        # LTspice 26 and XVII read .params as .param
        # (deck/card_grid_directive_variants_lower and _upper).
        card = lex(f"{head} pp=2k\n").cards[0]
        assert card.kind == "param"
        assert card.param_name == "pp"
        assert ParamCard.from_card(card).value == "2k"

    @pytest.mark.parametrize("head", [".opt", ".OPT", ".option", ".options", ".OPTIONS"])
    def test_opt_is_an_options_card_on_each_lex_reader(self, head: str) -> None:
        # LTspice 26 and XVII read .opt as .options
        # (deck/card_grid_directive_variants_lower and _upper).
        from ltspice_mcp.lib.spice_lex import is_options_card, lex_deck, lex_for_edit

        text = f"* t\n{head} reltol=1e-4\n.end\n"
        readers = (
            lex_deck(text).cards,
            # An included file, which has no title line.
            lex_deck(f"{head} reltol=1e-4\n", title=False).cards,
            lex_for_edit(text, deck=True).read,
        )
        for cards in readers:
            (card,) = [c for c in cards if c.kind == "directive" and c.body.startswith(head)]
            assert is_options_card(card)

    def test_ngspice_takes_more_heads_as_option_cards_than_ltspice(self) -> None:
        # Both LTspice builds read only .opt, .option and .options as options
        # (spice_lex.OPTIONS_HEADS); ngspice takes any directive whose name
        # starts .opt (ngspice_driver.is_option_card), so a run on ngspice asks
        # its own rule.
        from ltspice_mcp.lib.ngspice_driver import is_option_card
        from ltspice_mcp.lib.spice_lex import is_options_card, lex_deck

        (card,) = lex_deck("* t\n.optran 0 0 0 100p 2n 0\n").cards
        assert is_option_card(card)
        assert not is_options_card(card)

    def test_param_name_without_equals_is_the_bare_name(self) -> None:
        assert lex(".PARAM Vdd 5\n").cards[0].param_name == "Vdd"

    def test_param_name_missing_before_equals_is_none(self) -> None:
        assert lex(".PARAM =5\n").cards[0].param_name is None

    @pytest.mark.parametrize("line", [".PARAM a=1 b=2", ".param a = 1 b = 2", ".param a=1, b=2"])
    def test_multi_param_line_has_no_single_name(self, line: str) -> None:
        # No one name identifies a card that defines two parameters.
        assert lex(line + "\n").cards[0].param_name is None

    @pytest.mark.parametrize("line", [".PARAM a={x==1 ? 2 : 3}", ".param a='b=1'"])
    def test_an_equals_inside_the_value_is_not_a_second_parameter(self, line: str) -> None:
        assert lex(line + "\n").cards[0].param_name == "a"

    def test_single_quoted_semicolon_is_not_comment(self) -> None:
        cards = lex(".PARAM x='a;b'\n").cards
        assert cards[0].body == ".PARAM x='a;b'"
        view = ParamCard.from_card(cards[0])
        assert view.name == "x"
        assert view.value == "'a;b'"

    def test_instance_ref(self) -> None:
        cards = lex("R1 a b 1k\n").cards
        assert cards[0].instance_ref == "R1"
        assert cards[0].subckt_name is None

    def test_subckt_name(self) -> None:
        cards = lex(".SUBCKT INV in out\n.ENDS\n").cards
        assert cards[0].subckt_name == "INV"
        assert cards[0].meas_label is None

    def test_meas_label(self) -> None:
        cards = lex(".MEAS TRAN vmax MAX V(out)\n").cards
        assert cards[0].meas_label == "vmax"
        assert cards[0].model_name is None


class TestCanonicalThenSpanEdits:
    """After ``replace_body`` the body_layout collapses to one segment;
    subsequent ``replace_span`` calls must still work on the new layout."""

    def test_set_param_after_canonical_rerender(self) -> None:
        cards = lex(".MODEL FOO NMOS(VTO=0.7 KP=100u)\n").cards
        view = ModelCard.from_card(cards[0])
        # Adding a new param triggers _canonical_rerender — body_layout
        # collapses and the parameter offsets are dropped.
        view.set_param("LEVEL", "1")
        # A subsequent edit must still work; views go through canonical
        # again (no cached tokens after clear) but the result must be
        # correct.
        view.set_param("VTO", "0.8")
        out = emit(cards)
        assert "VTO=0.8" in out
        assert "KP=100u" in out
        assert "LEVEL=1" in out

    def test_replace_span_works_on_canonical_form(self) -> None:
        # After replace_body, body_layout has one segment covering the
        # whole new body. Re-deriving the view and editing should hit
        # the in-place path again on the new (single-segment) layout.
        cards = lex(".PARAM Vdd=5\n").cards
        v1 = ParamCard.from_card(cards[0])
        v1.set_value("3.3")
        # Re-derive: cached tokens were cleared after canonical fallback.
        # set_value should still work.
        v2 = ParamCard.from_card(cards[0])
        v2.set_value("12.0")
        out = emit(cards)
        assert "Vdd=12.0" in out


class TestACardThatGoesOnPastAComment:
    """A comment ends at the end of its line, and the card goes on on the next
    ``+`` line (recorded: deck/comment_then_continuation). An edit keeps every
    line's parameters: made in place it keeps the comment too, and a card
    written again whole loses only the comment."""

    @pytest.mark.parametrize(
        ("text", "edit", "written"),
        [
            (
                "M1 d g s b nmos W=1u ; width\n+ L=1u\n",
                lambda card: InstanceLine.from_card(card).set_param("L", "2u"),
                "M1 d g s b nmos W=1u ; width\n+ L=2u\n",
            ),
            (
                "M1 d g s b nmos W=1u ; width\n+ L=1u\n",
                lambda card: InstanceLine.from_card(card).set_param("AD", "1p"),
                "M1 d g s b nmos W=1u L=1u AD=1p\n",
            ),
            (
                ".subckt amp in out ; pins\n+ params: gain=2\n",
                lambda card: SubcktCard.from_card(card).set_param_default("gain", "3"),
                ".SUBCKT amp in out PARAMS: gain=3\n",
            ),
            (
                "M1 d g s b nmos W=1u\n* width\n+ L=1u\n",
                lambda card: InstanceLine.from_card(card).set_param("AD", "1p"),
                "M1 d g s b nmos W=1u L=1u AD=1p\n",
            ),
        ],
        ids=["in_place", "written_again", "subckt", "comment_on_a_line_of_its_own"],
    )
    def test_an_edit_keeps_the_lines_past_the_comment(
        self, text: str, edit: Callable[[SpiceCard], object], written: str
    ) -> None:
        cards = lex(text).cards
        edit(cards[0])
        assert emit(cards) == written

    def test_a_continuation_that_is_only_a_comment_gives_nothing(self) -> None:
        cards = lex("R1 a 0 1k\n+ ; only a comment\n").cards
        assert cards[0].body == "R1 a 0 1k"
        InstanceLine.from_card(cards[0]).set_param("tc1", "0.01")
        assert emit(cards) == "R1 a 0 1k tc1=0.01\n"


class TestADollarSign:
    """A ``$`` that stands alone begins a comment; one inside a word or at its
    start is part of it (recorded: deck/comment_dollar, deck/dollar_*)."""

    @pytest.mark.parametrize(
        ("text", "words", "comment"),
        [
            ("R1 a 0 1k $ 2k", ["R1", "a", "0", "1k"], "$ 2k"),
            ("R1 a 0 1k $", ["R1", "a", "0", "1k"], "$"),
            ("R1 N$1 0 1k", ["R1", "N$1", "0", "1k"], None),
            ("R1 $N_0001 0 1k", ["R1", "$N_0001", "0", "1k"], None),
            ("R1 $N_0001 0 1k $ load", ["R1", "$N_0001", "0", "1k"], "$ load"),
        ],
    )
    def test_only_a_dollar_sign_that_stands_alone_begins_a_comment(
        self, text: str, words: list[str], comment: str | None
    ) -> None:
        (card,) = lex(text + "\n").cards
        assert card.body.split() == words
        tokens = tokenize_body(text)
        assert [t.text for t in tokens if t.kind != TokenKind.COMMENT_TRAIL] == words
        trail = [t.text for t in tokens if t.kind == TokenKind.COMMENT_TRAIL]
        assert trail == ([comment] if comment else [])


class TestStructuredErrors:
    def test_unbalanced_brace_carries_category_and_position(self) -> None:
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body("R1 a b {2*Rd")
        assert ei.value.category == SpiceLexErrorCategory.UNBALANCED_BRACE
        assert ei.value.position == 7  # position of {
        assert "{" in ei.value.body
        assert ei.value.suggestion  # non-empty suggestion

    def test_unbalanced_paren_category(self) -> None:
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body(".MODEL FOO NMOS (VTO=0.7")
        assert ei.value.category == SpiceLexErrorCategory.UNBALANCED_PAREN

    def test_unterminated_quote_category(self) -> None:
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body('M1 a b "model_name')
        assert ei.value.category == SpiceLexErrorCategory.UNTERMINATED_QUOTE

    def test_stray_close_brace_category(self) -> None:
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body("R1 a b 1k}")
        assert ei.value.category == SpiceLexErrorCategory.UNEXPECTED_CHAR

    def test_str_includes_position_and_suggestion(self) -> None:
        with pytest.raises(SpiceLexError) as ei:
            tokenize_body("R1 a b {open")
        s = str(ei.value)
        assert "position" in s
        assert "suggestion" in s


# ---------------------------------------------------------------------------
# Layer 1: line lexer + round-trip
# ---------------------------------------------------------------------------


SIMPLE_NETLIST = """\
* Simple test netlist
.PARAM Vdd=5
V1 vdd 0 {Vdd}
R1 vdd out 1k
C1 out 0 1n
M1 out gate 0 0 NMOS1 W=10u L=1u
.MODEL NMOS1 NMOS(VTO=0.7 KP=100u)
.TRAN 1m
.END
"""


class TestLexAndEmit:
    def test_round_trip_simple(self) -> None:
        result = lex(SIMPLE_NETLIST)
        assert result.warnings == []
        assert emit(result.cards) == SIMPLE_NETLIST

    def test_round_trip_crlf(self) -> None:
        text = SIMPLE_NETLIST.replace("\n", "\r\n")
        result = lex(text)
        assert emit(result.cards) == text

    def test_card_kinds_classified(self) -> None:
        result = lex(SIMPLE_NETLIST)
        kinds = [c.kind for c in result.cards]
        assert "comment" in kinds  # the * line
        assert "param" in kinds
        assert "instance" in kinds
        assert "model" in kinds
        assert "directive" in kinds  # .TRAN
        assert "end" in kinds

    def test_continuation_merged_into_body(self) -> None:
        text = ".MODEL FOO NMOS\n+ (VTO=0.7\n+ KP=100u)\n"
        result = lex(text)
        assert len(result.cards) == 1
        card = result.cards[0]
        assert card.kind == "model"
        assert "VTO=0.7" in card.body
        assert "KP=100u" in card.body
        # Round-trip preserves the original line layout.
        assert emit(result.cards) == text

    def test_inline_comment_stripped_from_body_but_preserved_in_raw(self) -> None:
        text = "R1 n1 n2 1k ; trailing comment\n"
        result = lex(text)
        card = result.cards[0]
        assert ";" not in card.body
        assert card.body == "R1 n1 n2 1k"
        # Round-trip keeps the comment.
        assert emit(result.cards) == text

    def test_subckt_scope_tracking(self) -> None:
        text = (
            ".SUBCKT INV in out\n"
            "M1 out in vdd vdd PMOS\n"
            "M2 out in 0 0 NMOS\n"
            ".ENDS INV\n"
            "X1 a b INV\n"
        )
        result = lex(text)
        scopes = {c.line_start: c.scope for c in result.cards}
        # .SUBCKT and .ENDS both at top scope.
        # Inner Ms inside ("INV",).
        assert scopes[1] == ()  # .SUBCKT
        assert scopes[2] == ("INV",)  # M1
        assert scopes[3] == ("INV",)  # M2
        assert scopes[4] == ()  # .ENDS
        assert scopes[5] == ()  # X1

    def test_nested_subckt_scope(self) -> None:
        text = (
            ".SUBCKT OUTER a b\n"
            ".SUBCKT INNER x y\n"
            "R1 x y 1k\n"
            ".ENDS INNER\n"
            "X1 a b INNER\n"
            ".ENDS OUTER\n"
        )
        result = lex(text)
        scopes = [c.scope for c in result.cards]
        assert scopes == [
            (),  # .SUBCKT OUTER
            ("OUTER",),  # .SUBCKT INNER (inside OUTER)
            ("OUTER", "INNER"),  # R1
            ("OUTER",),  # .ENDS INNER
            ("OUTER",),  # X1
            (),  # .ENDS OUTER
        ]

    def test_unmatched_ends_warns_not_raises(self) -> None:
        text = ".ENDS\nR1 a b 1k\n"
        result = lex(text)
        assert any(".ENDS with no matching" in w for w in result.warnings)
        # Round-trip still works.
        assert emit(result.cards) == text

    def test_ends_name_matches_its_opener_case_insensitively(self) -> None:
        # SPICE names are case-insensitive: ``.ends opamp`` closes ``OPAMP``.
        result = lex(".SUBCKT OPAMP a b\nR1 a b 1k\n.ends opamp\n")
        assert result.warnings == []

    def test_ends_naming_another_subckt_still_warns(self) -> None:
        result = lex(".SUBCKT OPAMP a b\nR1 a b 1k\n.ends comparator\n")
        assert any("does not match opener" in w for w in result.warnings)

    def test_eof_in_open_subckt_warns(self) -> None:
        text = ".SUBCKT FOO a b\nR1 a b 1k\n"
        result = lex(text)
        assert any("unclosed" in w for w in result.warnings)
        assert emit(result.cards) == text

    def test_cards_after_end_marked_trailing(self) -> None:
        text = "R1 a b 1k\n.END\nR2 c d 2k\n"
        result = lex(text)
        last = result.cards[-1]
        assert last.kind == "instance"
        assert last.trailing is True

    def test_only_the_first_top_level_end_ends_the_deck(self) -> None:
        """A second ``.END`` is a card after the first, and trailing like any
        other; the first is not."""
        result = lex("R1 a b 1k\n.END\nR2 c d 2k\n.END\n")
        assert [(card.kind, card.trailing) for card in result.cards] == [
            ("instance", False),
            ("end", False),
            ("instance", True),
            ("end", True),
        ]

    @pytest.mark.parametrize("deck", [True, False], ids=["deck", "included-file"])
    def test_an_edit_reads_the_cards_the_deck_reading_reads(self, deck: bool) -> None:
        """``lex_for_edit`` offers an edit the cards ``lex_deck`` reads, with
        ``title=deck``: no title of a deck, and no card after a file's
        ``.END``. An included file's edit read ``R6`` after its ``.END``,
        which ``lex_deck(title=False)`` leaves out."""
        text = "R4 a 0 1k\nR5 a 0 1k\n.end\nR6 a 0 1k\n.include more.inc\n"
        edit = lex_for_edit(text, deck=deck)
        read = lex_deck(text, title=deck).cards
        assert [(card.body, card.line_start) for card in edit.read] == [
            (card.body, card.line_start) for card in read
        ]
        assert [card.name for card in edit.read if card.kind == "instance"] == (
            ["R5"] if deck else ["R4", "R5"]
        )
        assert emit(edit.cards) == text

    def test_meas_classified_separately(self) -> None:
        text = ".MEAS AC fc WHEN mag(V(out))=0.7\n"
        result = lex(text)
        assert result.cards[0].kind == "meas"

    def test_model_inside_subckt_has_correct_scope(self) -> None:
        text = (
            ".SUBCKT WRAP in out\n"
            ".MODEL NMOS1 NMOS(VTO=0.7)\n"
            "M1 out in 0 0 NMOS1 W=10u L=1u\n"
            ".ENDS WRAP\n"
        )
        result = lex(text)
        model_cards = [c for c in result.cards if c.kind == "model"]
        assert len(model_cards) == 1
        assert model_cards[0].scope == ("WRAP",)


# ---------------------------------------------------------------------------
# ngspice ``.control`` blocks
# ---------------------------------------------------------------------------

# Every command in this block collides with the SPICE element prefix that
# shares its first letter: let->L, dc->D, meas->M, foreach->F, alter->A,
# set->S, run->R, end->E, write->W.
CONTROL_DECK = (
    "* ngspice control-block deck\n"
    "V1 in 0 DC 1\n"
    "R1 in out 1k\n"
    ".tran 1u 1m\n"
    ".control\n"
    "set filetype=ascii\n"
    "let vo = v(out)\n"
    "dc VDD 1.0 1.8 0.005\n"
    "meas dc vhalf find vo when v(in)=0.5\n"
    "foreach il 0 10m\n"
    "alter ILOAD = $il\n"
    "run\n"
    "end\n"
    "write out.raw\n"
    "+ v(out) v(in)\n"
    ".endc\n"
    "R2 out 0 2k\n"
    ".end\n"
)


class TestControlBlock:
    """``.control``/``.endc`` is an opaque region.

    ngspice control commands are simulator script, not netlist cards, and
    every one of them collides with the element prefix sharing its first
    letter. Nothing between the delimiters may reach a device/arity/model
    rule.
    """

    def test_control_region_is_opaque(self) -> None:
        result = lex(CONTROL_DECK)
        region = [c for c in result.cards if 5 <= c.line_start <= 16]
        assert [c.raw_lines[0].rstrip("\n") for c in region] == [
            ".control",
            "set filetype=ascii",
            "let vo = v(out)",
            "dc VDD 1.0 1.8 0.005",
            "meas dc vhalf find vo when v(in)=0.5",
            "foreach il 0 10m",
            "alter ILOAD = $il",
            "run",
            "end",
            "write out.raw",
            "+ v(out) v(in)",
            ".endc",
        ]
        assert {c.kind for c in region} == {"control"}
        # Opaque means no body for a rule to inspect, not merely a kind
        # every rule remembers to filter out.
        assert all(c.body == "" for c in region)
        assert all(c.name is None for c in region)
        assert result.warnings == []

    def test_cards_outside_the_block_still_lex(self) -> None:
        result = lex(CONTROL_DECK)
        instances = [c for c in result.cards if c.kind == "instance"]
        assert [c.name for c in instances] == ["V1", "R1", "R2"]
        assert [c.kind for c in result.cards if c.kind in ("directive", "end")] == [
            "directive",
            "end",
        ]

    def test_round_trip_byte_identical(self) -> None:
        assert emit(lex(CONTROL_DECK).cards) == CONTROL_DECK

    def test_second_block_reopens_the_region(self) -> None:
        text = ".control\nrun\n.endc\nR1 a b 1k\n.control\nwrite out.raw\n.endc\n"
        result = lex(text)
        assert [c.kind for c in result.cards] == [
            "control",
            "control",
            "control",
            "instance",
            "control",
            "control",
            "control",
        ]
        assert emit(result.cards) == text

    def test_unterminated_control_runs_to_eof_and_warns(self) -> None:
        text = "R1 a b 1k\n.control\nlet vo = v(out)\nrun\n.end\n"
        result = lex(text)
        assert [c.kind for c in result.cards] == [
            "instance",
            "control",
            "control",
            "control",
            "control",
        ]
        assert any("no matching .endc" in w for w in result.warnings)
        assert emit(result.cards) == text

    def test_stray_endc_without_opener_is_a_plain_directive(self) -> None:
        text = ".endc\nR1 a b 1k\n"
        result = lex(text)
        assert [c.kind for c in result.cards] == ["directive", "instance"]
        assert emit(result.cards) == text


# ---------------------------------------------------------------------------
# Layer 2 typed views
# ---------------------------------------------------------------------------


class TestModelCard:
    def test_parse(self) -> None:
        card = lex(".MODEL NMOS1 NMOS(VTO=0.7 KP=100u LEVEL=1)\n").cards[0]
        view = ModelCard.from_card(card)
        assert view.name == "NMOS1"
        assert view.type == "NMOS"
        assert view.params == {"VTO": "0.7", "KP": "100u", "LEVEL": "1"}
        assert view.level == 1

    def test_parse_braced_value(self) -> None:
        card = lex(".MODEL NMOS1 NMOS(VTO={vto_n} KP=100u)\n").cards[0]
        view = ModelCard.from_card(card)
        assert view.params["VTO"] == "{vto_n}"

    def test_set_param_replaces_existing(self) -> None:
        cards = lex(".MODEL NMOS1 NMOS(VTO=0.7 KP=100u)\n").cards
        view = ModelCard.from_card(cards[0])
        view.set_param("VTO", 0.8)
        assert view.params["VTO"] == "0.8"
        assert cards[0].dirty
        # Re-emit and re-lex to confirm the new value sticks.
        text = emit(cards)
        assert "VTO=0.8" in text
        assert "KP=100u" in text

    def test_set_param_case_insensitive(self) -> None:
        cards = lex(".MODEL NMOS1 NMOS(VTO=0.7)\n").cards
        view = ModelCard.from_card(cards[0])
        view.set_param("vto", 0.9)
        # Original key case preserved.
        assert "VTO" in view.params
        assert view.params["VTO"] == "0.9"

    def test_set_param_appends_when_absent(self) -> None:
        cards = lex(".MODEL NMOS1 NMOS(VTO=0.7)\n").cards
        view = ModelCard.from_card(cards[0])
        view.set_param("KP", "100u")
        assert view.params["KP"] == "100u"
        text = emit(cards)
        assert "KP=100u" in text

    def test_remove_param(self) -> None:
        cards = lex(".MODEL NMOS1 NMOS(VTO=0.7 KP=100u)\n").cards
        view = ModelCard.from_card(cards[0])
        view.remove_param("KP")
        assert "KP" not in view.params
        assert "KP" not in emit(cards)

    def test_a_value_in_parentheses_is_replaced_where_it_stands(self) -> None:
        """A model card as a PDK writes one, over continuation lines: every
        copy of a value is set where it stands, a new parameter goes after the
        last, and the rest of the card keeps every character, where the card
        was rendered again on one line."""
        text = (
            ".model nch  nmos ( level=54  version=4.5\n+ vth0 = 0.4\n+ toxe=1.8e-9  vth0=0.41 )\n"
        )
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        view.set_param("VTH0", "0.45")
        view.set_param("toxe", "2e-9")
        view.set_param("k1", "0.5")
        assert emit(cards) == (
            ".model nch  nmos ( level=54  version=4.5\n"
            "+ vth0=0.45\n"
            "+ toxe=2e-9  vth0=0.45 k1=0.5 )\n"
        )
        assert ModelCard.from_card(lex(emit(cards)).cards[0]).param_pairs() == [
            ("level", "54"),
            ("version", "4.5"),
            ("vth0", "0.45"),
            ("toxe", "2e-9"),
            ("vth0", "0.45"),
            ("k1", "0.5"),
        ]

    def test_a_rename_changes_the_name_alone(self) -> None:
        """What a Monte Carlo variant does to a model card: renamed, then a
        value set, each in place."""
        text = ".model nch nmos (level=54\n+ vth0=0.4 )\n"
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        view.set_name("nch_mc1")
        view.set_param("vth0", "0.42")
        assert emit(cards) == ".model nch_mc1 nmos (level=54\n+ vth0=0.42 )\n"
        assert cards[0].name == "nch_mc1"

    @pytest.mark.parametrize(
        ("text", "edited"),
        [
            (
                ".model dx d(is=1e-14 ; saturation current\n+ n=2)\n",
                ".model dx d(is=2e-14 ; saturation current\n+ n=3 rs=1)\n",
            ),
            (
                ".model dx d is=1e-14 ; saturation current\n+ n=2\n",
                ".model dx d is=2e-14 ; saturation current\n+ n=3 rs=1\n",
            ),
        ],
        ids=["inside_the_parentheses", "at_the_end_of_a_line"],
    )
    def test_a_card_that_goes_on_past_a_comment_is_edited_where_it_stands(
        self, text: str, edited: str
    ) -> None:
        """The comment ends at the end of its line and the card goes on
        (recorded: deck/comment_*): every parameter is read, each is set where
        it stands, a new one follows the last, and the comment stays."""
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        assert view.params == {"is": "1e-14", "n": "2"}
        view.set_param("n", "3")
        view.set_param("is", "2e-14")
        view.set_param("rs", "1")
        assert emit(cards) == edited

    def test_clean_card_round_trips_byte_for_byte(self) -> None:
        text = ".MODEL NMOS1 NMOS  (VTO=0.7   KP=100u)\n"
        cards = lex(text).cards
        ModelCard.from_card(cards[0])  # parse without mutating
        assert emit(cards) == text  # whitespace preserved


class TestSequentialEditsCacheShift:
    """Repeated in-place edits on the same view must shift cached offsets.

    Without the shift, a second setter splices into stale offsets —
    e.g. editing IS in ``.MODEL D1 D IS=1e-14 N=1`` shifts N's body
    position by the IS length delta, and the next set_param("N") would
    then write into the wrong substring.
    """

    def test_model_two_param_edits_no_corruption(self) -> None:
        text = ".MODEL D1 D IS=1e-14 N=1\n"
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        view.set_param("IS", "2.3456e-14")
        view.set_param("N", "1.5")
        out = emit(cards)
        assert "IS=2.3456e-14" in out
        assert "N=1.5" in out
        # No concatenation of the two params (the corruption signature
        # was a body like "IS=2.3456N=" with N glued onto IS's value).
        assert "IS=2.3456e-14N" not in out
        re_view = ModelCard.from_card(lex(out).cards[0])
        assert re_view.params["IS"] == "2.3456e-14"
        assert re_view.params["N"] == "1.5"

    def test_instance_set_param_then_set_model(self) -> None:
        # First param edit shifts the model-token offset; the next
        # set_model must operate at the shifted position.
        text = "M1 d g s b NMOS1 W=10u L=1u\n"
        cards = lex(text).cards
        view = InstanceLine.from_card(cards[0])
        view.set_param("W", "200u")  # grows W=10u → W=200u (delta +1)
        view.set_model("NMOS_lvt")
        out = emit(cards)
        assert "NMOS_lvt" in out
        assert "W=200u" in out
        assert "L=1u" in out
        re_view = InstanceLine.from_card(lex(out).cards[0])
        assert re_view.model == "NMOS_lvt"
        assert re_view.params["W"] == "200u"
        assert re_view.params["L"] == "1u"

    def test_instance_two_param_edits(self) -> None:
        text = "M1 d g s b NMOS1 W=10u L=1u m=2\n"
        cards = lex(text).cards
        view = InstanceLine.from_card(cards[0])
        view.set_param("W", "100u")
        view.set_param("L", "0.1u")
        view.set_param("m", "4")
        out = emit(cards)
        assert "W=100u" in out
        assert "L=0.1u" in out
        assert "m=4" in out

    def test_param_card_repeated_set_value(self) -> None:
        # ParamCard caches a single token; sanity-check that repeated
        # edits on it work even though there's nothing to shift.
        cards = lex(".PARAM Vdd=5\n").cards
        view = ParamCard.from_card(cards[0])
        view.set_value("3.3")
        view.set_value("12.0")
        out = emit(cards)
        assert "Vdd=12.0" in out


class TestFormatPreservation:
    """Mutations should preserve original layout when possible."""

    def test_resistor_set_value_preserves_continuation_layout(self) -> None:
        text = "R1 n1 n2\n+ 1k\n"
        cards = lex(text).cards
        view = InstanceLine.from_card(cards[0])
        view.set_value("2k")
        out = emit(cards)
        # Multi-line layout preserved; only the `1k` slice changed.
        assert out == "R1 n1 n2\n+ 2k\n"

    def test_param_card_set_value_preserves_position(self) -> None:
        # The key=value span is rewritten where it stands: the gap after
        # .PARAM survives, while the spacing around `=` inside the span is
        # re-spelled as `key=value`.
        cards = lex(".PARAM   Vdd  =  5\n").cards
        ParamCard.from_card(cards[0]).set_value(3.3)
        assert emit(cards) == ".PARAM   Vdd=3.3\n"

    def test_model_set_param_in_place_preserves_continuation(self) -> None:
        text = ".MODEL NMOS1 NMOS\n+ VTO=0.7\n+ KP=100u\n"
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        view.set_param("VTO", 0.8)
        assert emit(cards) == ".MODEL NMOS1 NMOS\n+ VTO=0.8\n+ KP=100u\n"

    def test_second_edit_on_a_later_continuation_line_lands_in_place(self) -> None:
        # The first edit changes the length of line 2, so every later line's
        # body offsets move. The second edit and the line lookup must both
        # use the shifted layout.
        text = ".MODEL NMOS1 NMOS\n+ VTO=0.7\n+ KP=100u\n"
        cards = lex(text).cards
        view = ModelCard.from_card(cards[0])
        view.set_param("VTO", "0.725")
        kp_offset = cards[0].body.index("KP=")
        assert cards[0].line_at(kp_offset) == 3
        view.set_param("KP", "20u")
        assert emit(cards) == ".MODEL NMOS1 NMOS\n+ VTO=0.725\n+ KP=20u\n"

    def test_dirty_after_mutation(self) -> None:
        cards = lex(".PARAM Vdd=5\n").cards
        assert not cards[0].dirty
        view = ParamCard.from_card(cards[0])
        view.set_value(3.3)
        assert cards[0].dirty

    def test_clean_after_parse_only(self) -> None:
        cards = lex(".PARAM Vdd=5\n").cards
        ParamCard.from_card(cards[0])
        assert not cards[0].dirty


class TestParamCard:
    def test_parse(self) -> None:
        card = lex(".PARAM Vdd=5\n").cards[0]
        view = ParamCard.from_card(card)
        assert view.name == "Vdd"
        assert view.value == "5"

    def test_set_value(self) -> None:
        cards = lex(".PARAM Vdd=5\n").cards
        view = ParamCard.from_card(cards[0])
        view.set_value(3.3)
        text = emit(cards)
        assert "Vdd=3.3" in text


class TestInstanceLineRepeatedParameter:
    """A card that gives a parameter twice keeps both copies through every
    edit. Setting one copy left the other at its old value, and a re-render
    from the one-value-per-key dict dropped the earlier copies, so a run of a
    variation simulated a part nobody had written; which copy a simulator
    reads is not recorded here."""

    @pytest.mark.parametrize(
        ("deck", "key", "value", "expected"),
        [
            pytest.param(
                "M1 d g s b NMOS w=1u w=2u\n",
                "W",
                "3u",
                "M1 d g s b NMOS w=3u w=3u\n",
                id="same_spelling",
            ),
            pytest.param(
                "X1 a b sub Vt=2 vt=3\n",
                "VT",
                "4",
                "X1 a b sub Vt=4 vt=4\n",
                id="two_spellings",
            ),
            pytest.param(
                "M1 d g s b NMOS w=1u w=2u\n",
                "l",
                "1u",
                "M1 d g s b NMOS w=1u w=2u l=1u\n",
                id="a_new_key_keeps_both_copies",
            ),
            pytest.param(
                "R1 a b R=1k R=1k\n",
                None,
                "2k",
                "R1 a b R=2k R=2k\n",
                id="a_keyed_value",
            ),
        ],
    )
    def test_an_edit_writes_every_copy(
        self, deck: str, key: str | None, value: str, expected: str
    ) -> None:
        cards = lex(deck).cards
        view = InstanceLine.from_card(cards[0])
        if key is None:
            view.set_value(value)
        else:
            view.set_param(key, value)
        assert emit(cards) == expected
        assert view.param_pairs() == InstanceLine.from_card(cards[0]).param_pairs()

    @pytest.mark.parametrize(
        "deck",
        ["M1 d g s b NMOS w=1u W=1u\n", "M1 d g s b NMOS w=1u w=1u\n", "M1 d g s b NMOS W=1u\n"],
        ids=["two_spellings", "same_spelling", "once"],
    )
    def test_copies_that_agree_read_as_their_value(self, deck: str) -> None:
        view = InstanceLine.from_card(lex(deck).cards[0])
        assert view.get_param("w") == "1u"

    @pytest.mark.parametrize(
        "deck", ["M1 d g s b NMOS w=1u W=2u\n", "M1 d g s b NMOS w=1u w=2u\n"]
    )
    def test_copies_that_disagree_are_not_read_as_either(self, deck: str) -> None:
        """Which copy a simulator reads is not recorded here, so a reader
        such as a Monte Carlo mismatch, which sizes a shift by W, is told."""
        view = InstanceLine.from_card(lex(deck).cards[0])
        with pytest.raises(NetlistError, match=r"M1 gives W 2 times.*w=1u.*[wW]=2u"):
            view.get_param("W")

    def test_removing_a_parameter_removes_every_copy(self) -> None:
        cards = lex("M1 d g s b NMOS w=1u l=1u W=2u\n").cards
        view = InstanceLine.from_card(cards[0])
        view.remove_param("w")
        assert emit(cards) == "M1 d g s b NMOS l=1u\n"
        assert view.params == {"l": "1u"}


class TestModelAndSubcktRepeatedParameter:
    """A ``.MODEL`` card or a ``.SUBCKT`` opener that gives a parameter twice
    keeps both copies through every edit. Before, an edit set one copy, and
    any edit that rendered the card again (every edit of a parenthesised
    model, a rename, every subcircuit default) dropped the earlier copies."""

    @pytest.mark.parametrize(
        ("deck", "edit", "expected"),
        [
            pytest.param(
                ".model D1 D IS=1e-14 IS=2e-14\n",
                lambda view: view.set_param("is", "3e-14"),
                ".model D1 D IS=3e-14 IS=3e-14\n",
                id="set_in_place",
            ),
            pytest.param(
                ".MODEL NM NMOS(VTO=0.7 vto=0.8)\n",
                lambda view: view.set_param("Vto", "0.75"),
                ".MODEL NM NMOS(VTO=0.75 vto=0.75)\n",
                id="set_in_parentheses",
            ),
            pytest.param(
                ".MODEL NM NMOS(VTO=0.7 KP=100u VTO=0.8)\n",
                lambda view: view.set_param("KP", "90u"),
                ".MODEL NM NMOS(VTO=0.7 KP=90u VTO=0.8)\n",
                id="an_edit_of_another_key_keeps_both",
            ),
            pytest.param(
                ".MODEL NM NMOS(VTO=0.7 VTO=0.8)\n",
                lambda view: view.set_name("NM_1"),
                ".MODEL NM_1 NMOS(VTO=0.7 VTO=0.8)\n",
                id="a_rename_keeps_both",
            ),
            pytest.param(
                ".MODEL NM NMOS(VTO=0.7 KP=1 vto=0.8)\n",
                lambda view: view.remove_param("vto"),
                ".MODEL NM NMOS(KP=1)\n",
                id="a_removal_removes_both",
            ),
        ],
    )
    def test_a_model_card(self, deck: str, edit, expected: str) -> None:
        cards = lex(deck).cards
        edit(ModelCard.from_card(cards[0]))
        assert emit(cards) == expected

    @pytest.mark.parametrize(
        ("defaults", "key", "expected"),
        [
            ("g=1 G=2", "G", "g=3 G=3"),
            ("g=1 g=2", "h", "g=1 g=2 h=3"),
        ],
        ids=["set", "a_new_default_keeps_both"],
    )
    def test_a_subcircuit_default(self, defaults: str, key: str, expected: str) -> None:
        cards = lex(f".SUBCKT amp a b PARAMS: {defaults}\n.ENDS amp\n").cards
        SubcktCard.from_card(cards[0]).set_param_default(key, "3")
        assert emit(cards).splitlines()[0] == f".SUBCKT amp a b PARAMS: {expected}"

    def test_a_mismatch_variant_of_a_model_keeps_both_copies(self) -> None:
        from ltspice_mcp.lib.montecarlo import render_variant_model_card

        text = render_variant_model_card(
            ".MODEL NM NMOS(VTO=0.7 KP=1e-4 VTO=0.7)\n", "NM_M1", {"KP": 2e-4}
        )
        view = ModelCard.from_card(lex(text).cards[0])
        assert view.name == "NM_M1"
        assert [v for k, v in view.param_pairs() if k == "VTO"] == ["0.7", "0.7"]


class TestInstanceLine:
    def test_resistor(self) -> None:
        card = lex("R1 n1 n2 1k\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "R1"
        assert view.nodes == ["n1", "n2"]
        # Resistors carry value in .value, not .model.
        assert view.value == "1k"
        assert view.model is None
        assert view.params == {}

    def test_resistor_with_tc(self) -> None:
        card = lex("R1 n1 n2 1k TC=0.001\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.value == "1k"
        assert view.model is None
        assert view.params == {"TC": "0.001"}

    def test_resistor_keyed_primary_value(self) -> None:
        cards = lex("R1 n1 n2 R=1k\n").cards
        view = InstanceLine.from_card(cards[0])
        assert view.nodes == ["n1", "n2"]
        assert view.value == "1k"
        assert view.params == {"R": "1k"}
        view.set_value("2k")
        assert emit(cards) == "R1 n1 n2 R=2k\n"

    def test_b_source_function_value_with_spaced_equals(self) -> None:
        from ltspice_mcp.lib.component_value import apply_value_to_instance

        cards = lex("B1 out 0 V=0\n").cards
        apply_value_to_instance(cards[0], "V = if(V(in)>1, 5, 0)")
        assert emit(cards) == "B1 out 0 V=if(V(in)>1, 5, 0)\n"

    def test_mosfet_basic(self) -> None:
        card = lex("M1 d g s b NMOS1 W=10u L=1u\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "M1"
        assert view.nodes == ["d", "g", "s", "b"]
        assert view.model == "NMOS1"
        assert view.params == {"W": "10u", "L": "1u"}

    def test_mosfet_quoted_model(self) -> None:
        """The motivating adversarial case: `M1 d g s b "NMOS_lvt" W=10u`."""
        card = lex('M1 d g s b "NMOS_lvt" W=10u\n').cards[0]
        view = InstanceLine.from_card(card)
        assert view.nodes == ["d", "g", "s", "b"]
        assert view.model == "NMOS_lvt"  # quotes stripped from logical model

    def test_subckt_call_with_param_override(self) -> None:
        card = lex("X1 a b c MYSUB W=10u\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "X1"
        assert view.nodes == ["a", "b", "c"]
        assert view.model == "MYSUB"
        assert view.params == {"W": "10u"}

    def test_diode_with_area_factor(self) -> None:
        # A diode has exactly 2 nodes; a trailing area factor follows the model.
        # The model is the token after the nodes, not the last positional — that
        # would mistake the area "2" for the model and clobber the real model.
        view = InstanceLine.from_card(lex("D1 a k 1N4148 2\n").cards[0])
        assert view.nodes == ["a", "k"]
        assert view.model == "1N4148"
        assert view.value == "2"  # area preserved as the value tail

    def test_diode_numeric_model_name_not_regressed(self) -> None:
        # A diode with a numerically-named model and no area: the model is the
        # token after its 2 nodes (not parsed away as a number).
        view = InstanceLine.from_card(lex("D1 a k 555\n").cards[0])
        assert view.nodes == ["a", "k"]
        assert view.model == "555"
        assert view.value is None

    def test_subckt_call_with_params_keyword(self) -> None:
        # ``params:`` introduces the overrides; the subckt name is before it.
        cards = lex("X1 n1 0 mysub params: R=2k\n").cards
        view = InstanceLine.from_card(cards[0])
        assert view.nodes == ["n1", "0"]
        assert view.model == "mysub"
        assert view.params == {"R": "2k"}
        view.set_model("other")
        assert emit(cards).strip() == "X1 n1 0 other params: R=2k"

    def test_rerender_keeps_the_params_keyword(self) -> None:
        # Adding a parameter re-renders the card from the view; the keyword
        # the call was written with stays in front of its overrides.
        cards = lex("X1 n1 0 mysub PARAMS: R=2k\n").cards
        InstanceLine.from_card(cards[0]).set_param("C", "1n")
        assert emit(cards).strip() == "X1 n1 0 mysub PARAMS: R=2k C=1n"

    @pytest.mark.parametrize(
        ("card", "nodes", "model", "value"),
        [
            # The area factor of a bandgap's ratioed BJT pair.
            ("Q1 c b e QN 8", ["c", "b", "e"], "QN", "8"),
            ("Q2 c b e QN {N}", ["c", "b", "e"], "QN", "{N}"),
            ("Q1 c b e QN off", ["c", "b", "e"], "QN", "off"),
            ("Q1 c b e QN 8 off IC=0.7,5", ["c", "b", "e"], "QN", "8 off"),
            ("Q1 c b e sub QN 8", ["c", "b", "e", "sub"], "QN", "8"),
            ("J1 d g s JN 2", ["d", "g", "s"], "JN", "2"),
            ("M1 d g s b NCH off", ["d", "g", "s", "b"], "NCH", "off"),
            # Nothing to peel: a model whose name reads as a number, or a
            # substrate node before a model that starts with a digit.
            ("Q1 c b e 555", ["c", "b", "e"], "555", None),
            ("Q1 c b e sub 2N2222", ["c", "b", "e", "sub"], "2N2222", None),
        ],
    )
    def test_device_trailing_area_and_off_follow_the_model(
        self, card, nodes, model, value
    ) -> None:
        cards = lex(card + "\n").cards
        view = InstanceLine.from_card(cards[0])
        assert (view.nodes, view.model, view.value) == (nodes, model, value)

    def test_set_model_keeps_the_area_factor(self) -> None:
        cards = lex("Q1 c b e QN 8\n").cards
        InstanceLine.from_card(cards[0]).set_model("QP")
        assert emit(cards).strip() == "Q1 c b e QP 8"

    def test_switch_with_on_off_state(self) -> None:
        # A switch carries a trailing ON/OFF state after the model; the state is
        # never the model name.
        view = InstanceLine.from_card(lex("S1 n1 n2 nc1 nc2 MYSW ON\n").cards[0])
        assert view.nodes == ["n1", "n2", "nc1", "nc2"]
        assert view.model == "MYSW"
        assert view.value == "ON"

    def test_numeric_subckt_name_not_regressed(self) -> None:
        # A subcircuit named numerically (a 555 timer, a 741 opamp) with no
        # trailing token: the last positional is the model — the variable-arity
        # path must not strip it as a pseudo-area.
        view = InstanceLine.from_card(lex("X1 trig out 555\n").cards[0])
        assert view.nodes == ["trig", "out"]
        assert view.model == "555"

    def test_diode_model_named_on_not_stripped(self) -> None:
        # ON/OFF is a switch state only — a diode whose model is literally named
        # ON must keep it as the model, not peel it into a value tail (the
        # state-peel is gated on S/W).
        cards = lex("D1 a k ON\n").cards
        view = InstanceLine.from_card(cards[0])
        assert view.nodes == ["a", "k"]
        assert view.model == "ON"
        assert view.value is None
        view.set_model("1N4148")
        assert emit(cards).strip() == "D1 a k 1N4148"

    def test_subckt_model_named_off_not_stripped(self) -> None:
        cards = lex("X1 a b OFF\n").cards
        view = InstanceLine.from_card(cards[0])
        assert view.nodes == ["a", "b"]
        assert view.model == "OFF"
        view.set_model("MYSUB")
        assert emit(cards).strip() == "X1 a b MYSUB"

    def test_b_source_value_in_params(self) -> None:
        card = lex("B1 out 0 V={V(in)*2}\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "B1"
        assert view.nodes == ["out", "0"]
        assert view.model is None  # B sources have no model
        assert view.params == {"V": "{V(in)*2}"}

    def test_vcvs_positional_gain(self) -> None:
        # E1 out 0 in 0 10 — VCVS with positional gain.
        card = lex("E1 out 0 in 0 10\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "E1"
        assert view.nodes == ["out", "0", "in", "0"]
        assert view.value == "10"
        assert view.model is None
        assert view.params == {}

    def test_vcvs_value_form_is_params_only(self) -> None:
        # E1 out 0 VALUE={V(in)*2} — same prefix, params-only shape.
        card = lex("E1 out 0 VALUE={V(in)*2}\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.nodes == ["out", "0"]
        assert view.value is None
        assert view.model is None
        assert view.params == {"VALUE": "{V(in)*2}"}

    def test_vccs_positional_gain(self) -> None:
        card = lex("G1 out 0 in 0 1m\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.value == "1m"

    def test_cccs_positional_gain(self) -> None:
        # F1 out 0 V1 10 — CCCS: 2 nodes + controlling-source ref + gain.
        card = lex("F1 out 0 V1 10\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.ref == "F1"
        # The terminals split on the element's exact node count (2 for F/H), so
        # the controlling-source ref (V1) is part of the value spec, not a node.
        assert view.nodes == ["out", "0"]
        assert view.value == "V1 10"

    def test_source_function_spec_value_not_truncated(self) -> None:
        # A multi-token source spec must surface whole: the generic
        # last-token-is-the-value rule lexes ``PULSE(...)`` as ``PULSE`` + ``(...)``
        # and would drop the function name from the value projection.
        card = lex("V1 a 0 PULSE(0 5 0 1n 1n 1m 2m)\n").cards[0]
        view = InstanceLine.from_card(card)
        assert view.nodes == ["a", "0"]
        assert view.value == "PULSE(0 5 0 1n 1n 1m 2m)"
        assert view.display_value() == "PULSE(0 5 0 1n 1n 1m 2m)"

    def test_set_nodes_refuses_variable_arity_bjt(self) -> None:
        # A BJT may carry an optional 4th substrate node, so its terminal count
        # is not fixed — node editing must refuse it rather than rewrite a
        # hardcoded 3 and silently leave the substrate (or worse) in place.
        for body in ("Q1 c b e NPNMOD\n", "Q1 c b e sub NPNMOD\n"):
            view = InstanceLine.from_card(lex(body).cards[0])
            with pytest.raises(ValueError, match="not supported"):
                view.set_nodes(["x", "y", "z"])

    def test_set_nodes_refuses_controlled_source(self) -> None:
        # E/G have POLY/TABLE forms with variable control-node arity; refuse.
        view = InstanceLine.from_card(lex("E1 out 0 in 0 10\n").cards[0])
        with pytest.raises(ValueError, match="not supported"):
            view.set_nodes(["a", "b", "c", "d"])

    def test_set_nodes_continuation_line_falls_back(self) -> None:
        # When the node span crosses a continuation-line boundary it can't be
        # patched in place; set_nodes must fall back to a canonical re-render
        # (like set_model/set_param) instead of propagating the ValueError.
        cards = lex("R1 in\n+ out 1k\n").cards
        view = InstanceLine.from_card(cards[0])
        view.set_nodes(["a", "b"])
        re_view = InstanceLine.from_card(lex(emit(cards)).cards[0])
        assert re_view.nodes == ["a", "b"]
        assert re_view.value == "1k"

    def test_controlled_source_plain_value_still_parsed(self) -> None:
        # Removing E/G from the editable set must not change their value/node
        # projection: a plain VCVS still reads as 4 nodes + a single gain.
        view = InstanceLine.from_card(lex("E1 out 0 in 0 10\n").cards[0])
        assert view.nodes == ["out", "0", "in", "0"]
        assert view.value == "10"

    def test_vcvs_set_value_replaces_gain(self) -> None:
        cards = lex("E1 out 0 in 0 10\n").cards
        view = InstanceLine.from_card(cards[0])
        view.set_value("20")
        out = emit(cards)
        assert "E1 out 0 in 0 20" in out
        assert "E1 out 0 in 0 10 20" not in out  # not appended after old gain

    def test_set_model(self) -> None:
        cards = lex("M1 d g s b NMOS1 W=10u L=1u\n").cards
        view = InstanceLine.from_card(cards[0])
        view.set_model("NMOS_lvt")
        text = emit(cards)
        assert "NMOS_lvt" in text
        assert "NMOS1" not in text
        # Params survive.
        assert "W=10u" in text
        assert "L=1u" in text

    def test_set_param_replaces_existing(self) -> None:
        cards = lex("M1 d g s b NMOS1 W=10u L=1u\n").cards
        view = InstanceLine.from_card(cards[0])
        view.set_param("W", "20u")
        text = emit(cards)
        assert "W=20u" in text
        assert "W=10u" not in text


class TestASourceCardReadByTheSourceRule:
    """A V or I card read by ``read_source_text``, beyond the recorded decks
    (``tests/test_recorded_ltspice_decks.py`` checks those)."""

    def test_a_source_with_no_value_has_two_nodes(self) -> None:
        """``V1 a 0`` reads as its two nodes and no value, as a value edit
        reads it, so the arity check and the edit agree."""
        view = InstanceLine.from_card(lex("V1 a 0\n").cards[0])
        assert (view.nodes, view.value, view.display_value()) == (["a", "0"], None, "")
        card = lex("V1 a 0\n").cards[0]
        InstanceLine.from_card(card).set_value("7")
        assert card.body == "V1 a 0 7"

    def test_display_keeps_the_card_order(self) -> None:
        view = InstanceLine.from_card(lex("V1 a 0 DC 0 AC 1 SIN(0 1 1k) Rser=1\n").cards[0])
        assert view.value == "DC 0 SIN(0 1 1k)"
        assert view.own_words == ("AC 1",)
        assert view.display_value() == "DC 0 AC 1 SIN(0 1 1k)"

    @pytest.mark.parametrize(
        ("body", "after"),
        [
            ("V1 a 0 AC=1 PULSE(0 1 0 1n 1n 1u 2u)", "V1 a 0 AC=22 7"),
            ("V1 a 0 Rser=1 5", "V1 a 0 Rser=22 7"),
        ],
    )
    def test_a_value_edit_after_an_own_parameter_before_it(self, body: str, after: str) -> None:
        """An own parameter may come before the value; setting it moves the
        value, and a value edit on the same view then lands on the value where
        it now is."""
        card = lex(body + "\n").cards[0]
        view = InstanceLine.from_card(card)
        view.set_param("AC" if "AC" in body else "Rser", "22")
        view.set_value("7")
        assert card.body == after

    @pytest.mark.parametrize(
        ("body", "shown"),
        [
            ("V1 a 0 5 AC 1", "7 AC 1"),
            ("V1 a 0 AC=1 PULSE(0 1 0 1n 1n 1u 2u)", "7"),
            ("I1 a 0 1m load", "7 load"),
        ],
    )
    def test_display_follows_an_edit_on_the_same_view(self, body: str, shown: str) -> None:
        view = InstanceLine.from_card(lex(body + "\n").cards[0])
        view.set_value("7")
        assert (view.value, view.display_value()) == ("7", shown)
        assert view.display_value() == InstanceLine.from_card(view.card).display_value()

    def test_a_value_of_several_words_is_read_by_the_rule_after_the_edit(self) -> None:
        """``AC 1`` in a new value is an own parameter of the source, so a
        later value edit on the same view replaces only the value."""
        card = lex("V1 a 0 3 AC 2\n").cards[0]
        view = InstanceLine.from_card(card)
        view.set_value("5 AC 1")
        assert (view.value, view.own_words) == ("5", ("AC 1", "AC 2"))
        view.set_value("7")
        assert card.body == "V1 a 0 7 AC 1 AC 2"

    def test_both_comparisons_read_a_source_in_its_card_order(self) -> None:
        """``compare_graphs`` and ``netlist_diff`` sign a source by one
        projection, so they agree on a card whose words come in another order."""
        before = "* t\nV1 a 0 DC 0 AC 1 SIN(0 1 1k)\nR1 a 0 1k\n.end\n"
        after = "* t\nV1 a 0 DC 0 SIN(0 1 1k) AC 1\nR1 a 0 1k\n.end\n"
        delta = structural_delta(read_deck(before), read_deck(after))
        assert compare_graphs(before, before, reader=LTSPICE_READER).equivalent
        assert not compare_graphs(before, after, reader=LTSPICE_READER).equivalent
        assert delta["components_changed"]

    def test_a_value_edit_on_a_continued_card_keeps_its_own_parameters(self) -> None:
        card = lex("V1 a 0 5\n+ AC 1 Rser=1\n").cards[0]
        InstanceLine.from_card(card).set_value("7")
        assert InstanceLine.from_card(card).source == read_source_text("7 AC 1 Rser=1", "V")

    def test_a_parameter_a_source_does_not_own_is_refused(self) -> None:
        card = lex("I1 a 0 1m\n").cards[0]
        with pytest.raises(NetlistError, match=r"Rser= is no parameter of an I source"):
            InstanceLine.from_card(card).set_param("Rser", "1")
        card = lex("V1 a 0 PWL TIME_SCALE_FACTOR=2 (0 4 1 4)\n").cards[0]
        with pytest.raises(NetlistError, match=r"TIME_SCALE_FACTOR= is part of its value"):
            apply_edit(
                card,
                InstanceEdit(
                    instance=("V1",), attribute="parameter", value=3, parameter="TIME_SCALE_FACTOR"
                ),
            )
        assert card.body == "V1 a 0 PWL TIME_SCALE_FACTOR=2 (0 4 1 4)"


class TestSubcktCard:
    def test_basic(self) -> None:
        card = lex(".SUBCKT INV in out vdd vss\n").cards[0]
        view = SubcktCard.from_card(card)
        assert view.name == "INV"
        assert view.ports == ["in", "out", "vdd", "vss"]
        assert view.param_defaults == {}

    def test_with_params_marker(self) -> None:
        card = lex(".SUBCKT INV in out PARAMS: W=10u L=1u\n").cards[0]
        view = SubcktCard.from_card(card)
        assert view.ports == ["in", "out"]
        assert view.param_defaults == {"W": "10u", "L": "1u"}

    def test_implicit_params_no_marker(self) -> None:
        card = lex(".SUBCKT INV in out W=10u L=1u\n").cards[0]
        view = SubcktCard.from_card(card)
        assert view.ports == ["in", "out"]
        assert view.param_defaults == {"W": "10u", "L": "1u"}

    def test_set_name_local_in_place(self) -> None:
        cards = lex(".SUBCKT INV in out vdd vss\n").cards
        view = SubcktCard.from_card(cards[0])
        view.set_name_local("BUF")
        out = emit(cards)
        assert "BUF" in out
        assert "INV" not in out
        assert "in out vdd vss" in out  # ports preserved verbatim

    def test_set_param_default(self) -> None:
        cards = lex(".SUBCKT INV in out PARAMS: W=10u\n").cards
        view = SubcktCard.from_card(cards[0])
        view.set_param_default("L", "1u")
        out = emit(cards)
        assert "L=1u" in out
        assert "W=10u" in out


class TestExtractMeasName:
    def test_label_with_analysis_kind(self) -> None:
        assert extract_meas_name(".meas tran vout FIND V(out) AT 1m") == "vout"

    def test_label_without_analysis_kind(self) -> None:
        assert extract_meas_name(".meas vout FIND V(out) AT 1m") == "vout"

    def test_analysis_only_has_no_label(self) -> None:
        # ``.meas tran`` carries no measurement label — the analysis token must
        # not be returned as the name (it used to leak through as "tran").
        assert extract_meas_name(".meas tran") is None
        assert extract_meas_name(".meas ac") is None

    def test_label_equal_to_analysis_kind(self) -> None:
        # A measurement legitimately named after an analysis kind still resolves
        # to the label after the kind.
        assert extract_meas_name(".meas tran tran FIND V(x) AT 1m") == "tran"

    def test_directive_only_returns_none(self) -> None:
        assert extract_meas_name(".meas") is None


class TestMeasCard:
    def test_parse_with_analysis(self) -> None:
        card = lex(".MEAS AC fc WHEN mag(V(out))=0.7\n").cards[0]
        view = MeasCard.from_card(card)
        assert view.analysis == "ac"
        assert view.name == "fc"
        # mag and V are both function calls.
        names = [fc.name.lower() for fc in view.function_calls]
        assert "mag" in names
        assert "v" in names

    def test_parse_without_analysis_kind(self) -> None:
        card = lex(".MEAS gain MAX V(out)\n").cards[0]
        view = MeasCard.from_card(card)
        assert view.analysis is None
        assert view.name == "gain"

    def test_signal_refs_extracted(self) -> None:
        card = lex(".MEAS TRAN vmax MAX V(out)\n").cards[0]
        view = MeasCard.from_card(card)
        assert [probe.names for probe in view.signal_refs] == [("out",)]

    def test_function_call_with_vdb_detected(self) -> None:
        # The motivating Phase 5 case: detect vdb() inside .MEAS body.
        card = lex(".MEAS AC fc WHEN vdb(out)=-3\n").cards[0]
        view = MeasCard.from_card(card)
        assert any(fc.name.lower() == "vdb" for fc in view.function_calls)

    @pytest.mark.parametrize(
        ("directive", "names"),
        [
            (".MEAS TRAN x INTEG V(s)*cos(2*pi*fo*time)+0.5*SIN(1)", ["V", "cos", "SIN"]),
            (".MEAS TRAN x FIND V(a) WHEN time=cos(1) TD={atan(1)}", ["V", "cos", "atan"]),
        ],
        ids=["after-an-operator", "after-an-equals-sign"],
    )
    def test_a_call_inside_an_expression_is_named(self, directive: str, names: list[str]) -> None:
        view = MeasCard.from_card(lex(directive + "\n").cards[0])
        assert [fc.name for fc in view.function_calls] == names


# ---------------------------------------------------------------------------
# Convenience iterators
# ---------------------------------------------------------------------------


class TestIterators:
    def test_iter_models(self) -> None:
        text = ".MODEL NMOS1 NMOS(VTO=0.7)\n.MODEL PMOS1 PMOS(VTO=-0.7)\n"
        cards = lex(text).cards
        models = list(iter_models(cards))
        assert [m.name for m in models] == ["NMOS1", "PMOS1"]

    def test_iter_instances_by_prefix(self) -> None:
        text = "R1 a b 1k\nM1 d g s b NMOS1\nM2 d g s b NMOS1\nC1 a 0 1n\n"
        cards = lex(text).cards
        mosfets = list(iter_instances(cards, prefix="M"))
        assert [m.ref for m in mosfets] == ["M1", "M2"]

    def test_find_model_by_name_top_level(self) -> None:
        text = ".MODEL NMOS1 NMOS(VTO=0.7)\n"
        cards = lex(text).cards
        assert find_model(cards, "NMOS1") is not None
        assert find_model(cards, "nmos1") is not None  # case-insensitive
        assert find_model(cards, "PMOS1") is None

    def test_find_model_walks_outward(self) -> None:
        # Inner scope sees outer's models.
        text = ".MODEL NMOS1 NMOS(VTO=0.7)\n.SUBCKT INNER x y\nM1 x y 0 0 NMOS1\n.ENDS INNER\n"
        cards = lex(text).cards
        # From within INNER, NMOS1 must resolve.
        m = find_model(cards, "NMOS1", scope=("INNER",))
        assert m is not None
        assert m.name == "NMOS1"

    def test_find_model_inner_shadows_outer(self) -> None:
        text = (
            ".MODEL NMOS1 NMOS(VTO=0.7)\n"
            ".SUBCKT INNER x y\n"
            ".MODEL NMOS1 NMOS(VTO=0.5)\n"
            "M1 x y 0 0 NMOS1\n"
            ".ENDS INNER\n"
        )
        cards = lex(text).cards
        m = find_model(cards, "NMOS1", scope=("INNER",))
        assert m is not None
        assert m.params["VTO"] == "0.5"  # inner one wins

    def test_iter_by_kind_with_scope_filter(self) -> None:
        text = (
            ".MODEL NMOS1 NMOS(VTO=0.7)\n"
            ".SUBCKT INNER x y\n"
            ".MODEL NMOS2 NMOS(VTO=0.5)\n"
            ".ENDS INNER\n"
        )
        cards = lex(text).cards
        top = list(iter_by_kind(cards, "model", scope=()))
        assert [c.name for c in top] == ["NMOS1"]
        inner = list(iter_by_kind(cards, "model", scope=("INNER",)))
        assert [c.name for c in inner] == ["NMOS2"]

    def test_iter_body_recursive(self) -> None:
        text = (
            ".SUBCKT OUTER a b\n"
            ".SUBCKT INNER x y\n"
            "R1 x y 1k\n"
            ".ENDS INNER\n"
            "R2 a b 2k\n"
            ".ENDS OUTER\n"
        )
        cards = lex(text).cards
        body = list(iter_body(cards, ("OUTER",)))
        # Includes everything under OUTER: nested subckt + inner R1 + R2.
        kinds = [c.kind for c in body]
        assert "subckt" in kinds  # the nested INNER opener
        assert kinds.count("instance") == 2  # R1 + R2

    def test_iter_body_non_recursive(self) -> None:
        text = (
            ".SUBCKT OUTER a b\n"
            ".SUBCKT INNER x y\n"
            "R1 x y 1k\n"
            ".ENDS INNER\n"
            "R2 a b 2k\n"
            ".ENDS OUTER\n"
        )
        cards = lex(text).cards
        body = list(iter_body(cards, ("OUTER",), recursive=False))
        # Only direct children of OUTER, not INNER's body.
        kinds = [c.kind for c in body]
        assert "instance" in kinds  # R2
        # R1 is at scope ("OUTER","INNER") — excluded.
        refs = [c.name for c in body if c.kind == "instance"]
        assert refs == ["R2"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_continuation_across_trivia_preserves_later_token_span(newline: str) -> None:
    text = newline.join(
        [
            "M1 d g 0 0 n w=1u",
            "* interposed model comment",
            "",
            "  + l=2u",
            "* another comment",
            "+ delvto=0",
            "* trailing trivia",
            "",
            "R1 d 0 1k",
            "",
        ]
    )
    parsed = lex(text)
    assert not parsed.warnings
    assert emit(parsed.cards) == text
    card = parsed.cards[0]
    assert len(card.raw_lines) == 6
    view = InstanceLine.from_card(card)
    assert view.params["l"] == "2u"
    view.set_param("l", "3u")
    view.set_param("delvto", "0.01")
    assert emit(parsed.cards) == text.replace("l=2u", "l=3u").replace("delvto=0", "delvto=0.01")
    assert [c.kind for c in parsed.cards[1:]] == ["comment", "blank", "instance"]


def test_continuation_trivia_does_not_cross_control_or_new_card() -> None:
    text = "R1 a 0 1k\n* trailing\n.control\n+ opaque\n.endc\n* orphan\n+ bad=1\nR2 b 0 2k\n"
    parsed = lex(text)
    assert emit(parsed.cards) == text
    assert len(parsed.cards[0].raw_lines) == 1
    assert any("no preceding card" in warning for warning in parsed.warnings)


@pytest.mark.parametrize(
    ("readable", "unreadable"),
    [
        ('.include"models.lib"', '.include"models.lib'),
        (".tran 0 1m", ".tran 0 1m )"),
        (".save V(in)", ".save V(in"),
        (".param r={1k}", ".param r={1k"),
        (".lib(tt)", ".lib(tt"),
    ],
)
def test_a_directive_is_named_the_same_whether_or_not_it_can_be_split(
    readable: str, unreadable: str
):
    """Staging refuses an include it cannot read by its name; read up to the
    first space only, ``.include"models.lib`` was named ``.include"models.lib``
    and neither refused nor staged."""
    (read,) = [card for card in lex(readable + "\n", title=False).cards if card.body]
    (unread,) = [card for card in lex(unreadable + "\n", title=False).cards if card.body]
    with pytest.raises(SpiceLexError):
        tokenize_body(unread.body)

    assert directive_head(unread) == directive_head(read)


def subckt_block_texts(text: str) -> list[tuple[str | None, str]]:
    from ltspice_mcp.lib.spice_lex import library_parts

    return [(part.name, part.text) for part in library_parts(text) if not part.include]


class TestLibraryParts:
    """A library's outermost ``.SUBCKT`` blocks and the lines naming other
    files, found line by line as the lexer reads lines, so a reader lexes
    only the definitions it takes and knows where each named file stands."""

    def test_each_outermost_block_with_its_name(self):
        text = (
            "* lib\n.model d1 D\n.SUBCKT Outer a b\n.subckt inner p\nR1 p 0 1\n.ends inner\n"
            "X1 a b inner\n+ extra=1\n.ENDS Outer\nR9 x 0 1\n.subckt two q\nC1 q 0 1n\n.ends\n"
        )
        assert subckt_block_texts(text) == [
            (
                "outer",
                ".SUBCKT Outer a b\n.subckt inner p\nR1 p 0 1\n.ends inner\n"
                "X1 a b inner\n+ extra=1\n.ENDS Outer\n",
            ),
            ("two", ".subckt two q\nC1 q 0 1n\n.ends\n"),
        ]

    def test_a_control_block_opens_no_definition(self):
        text = ".control\n.subckt fake p\n.endc\n.subckt real p\nR1 p 0 1\n.ends\n"
        assert subckt_block_texts(text) == [("real", ".subckt real p\nR1 p 0 1\n.ends\n")]

    def test_a_line_naming_a_file_is_a_part_where_it_stands(self):
        from ltspice_mcp.lib.spice_lex import LibraryPart, library_parts

        text = (
            '.subckt a p\nR1 p 0 1\n.ends\n.include "b.lib"\n'
            ".subckt c p\n.include inner.lib\n.ends\n.LIB d.lib tt\n"
        )
        assert library_parts(text) == [
            LibraryPart("a", ".subckt a p\nR1 p 0 1\n.ends\n"),
            LibraryPart(None, '.include "b.lib"\n', include=True),
            LibraryPart("c", ".subckt c p\n.include inner.lib\n.ends\n"),
            LibraryPart(None, ".LIB d.lib tt\n", include=True),
        ]

    def test_the_blocks_lex_as_the_whole_text_lexes_them(self):
        from ltspice_mcp.lib.spice_lex import lex

        text = ".subckt a p q\nR1 p q 1k\n+ tc=1\n.ends\n* between\n.subckt b p\nX1 p a\n.ends b\n"
        whole = [
            (card.kind, card.body)
            for card in lex(text).cards
            if card.kind in ("subckt", "ends") or card.scope
        ]
        parts = [
            (card.kind, card.body)
            for _name, block in subckt_block_texts(text)
            for card in lex(block).cards
        ]
        assert parts == whole
