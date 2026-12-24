"""Foundation SPICE netlist lexer.

This module provides the line-level lexer (``lex``) and the body-level
tokenizer (``tokenize_body``) that every netlist-touching helper in the
codebase should build on. See ``docs/spice_lex.md``.

Layer split:
- **Layer 1** (``lex``): walks lines, classifies cards, merges
  ``+``-continuations, tracks ``.SUBCKT`` scope, holds ``.control``
  regions opaque, preserves raw lines for byte-faithful round-trip.
- **Layer 3** (``tokenize_body``): walks a merged card body once and
  emits classified tokens (BARE / QUOTED / BRACED / PARENED / KEY_VALUE
  / COMMENT_TRAIL). Layer 2 typed views (in ``spice_lex_views``) read
  classified tokens directly — no view re-parses character classes.

Layer 2 lives in ``spice_lex_views.py`` to keep this module focused on
parsing.

Round-trip contract: ``emit(lex(text)) == text`` byte-for-byte for any
well-formed netlist. For malformed input (unmatched ``.ENDS``, EOF
mid-subckt, trailing cards after ``.END``), the round-trip still holds
but ``LexResult.warnings`` carries diagnostics.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeVar

from ltspice_mcp.lib.families import DISPLAY
from ltspice_mcp.lib.format import is_scaled_number

if TYPE_CHECKING:
    from ltspice_mcp.lib.simulator_build import Producer

#: Directive heads whose first argument is a file path. LTspice XVII reads
#: ``.libfile`` as an include; LTspice 26 reads it as ``.lib`` followed by
#: the word ``file`` and stops on the file it names
#: (``deck/card_grid_libfile_lower``).
#: Which of them a simulator reads is :func:`include_head`'s to say.
INCLUDE_HEADS = frozenset({".include", ".inc", ".lib", ".libfile"})

#: The starts of the heads ngspice does more for than read the file:
#: ``.incpslt`` changes the mode the file is read in
#: (``deck_staging.read_in_another_mode``), and ``.libsave`` also writes the
#: section it read to a file. A staged copy keeps such a head as written.
KEPT_INCLUDE_HEADS = (".incpslt", ".libsave")


def include_head(head: str, family: str | None) -> str | None:
    """What a directive that starts with ``head`` (casefolded) is to the
    simulator ``family``: the include or library head it reads the card as, or
    None for a card that names no file to read. The one place that says which
    spellings a simulator reads.

    ngspice goes by how the name starts: ``.inc`` and anything after it
    (``.incl``, ``.incpslt``) is ``.include``, and ``.lib`` and anything after
    it (``.library``) is ``.lib`` (measured on ngspice-42 and ngspice-47:
    ``tests/test_staged_card_names.py``). Every other simulator is held to
    ``INCLUDE_HEADS``, which the LTspice recordings establish; so is
    ``family`` None, a reader not told which simulator reads the card.
    """
    if family == "ngspice":
        if head.startswith(".inc"):
            return ".include"
        return ".lib" if head.startswith(".lib") else None
    return head if head in INCLUDE_HEADS else None


def names_a_path(head: str) -> bool:
    """Whether the operand of a directive that starts with ``head`` is a path
    in a copy staging wrote, whichever simulator reads it."""
    return head in INCLUDE_HEADS or head.startswith(KEPT_INCLUDE_HEADS)


#: The heads of an options card, casefolded: LTspice 26 and LTspice XVII read
#: ``.opt`` as ``.options`` (``deck/card_grid_directive_variants_lower`` and
#: ``_upper``). ``is_options_card`` asks it. ngspice takes any directive whose
#: name starts ``.opt`` (``ngspice_driver.is_option_card``), a wider rule of
#: its own that the readers of a run on ngspice ask instead.
OPTIONS_HEADS = frozenset({".opt", ".option", ".options"})

CardKind = Literal[
    "model",
    "param",
    "instance",
    "subckt",
    "ends",
    "meas",
    "directive",
    "end",
    "comment",
    "blank",
    "control",
]


class SpiceLexErrorCategory(Enum):
    """Classification of tokenizer / view faults.

    Callers can pattern-match on category instead of parsing the
    message text. Each category implies a recovery strategy:

    - ``UNTERMINATED_QUOTE``, ``UNBALANCED_BRACE``, ``UNBALANCED_PAREN``:
      input has unmatched delimiters; no recovery, fix the source.
    - ``UNEXPECTED_CHAR``: stray closer at top level; fix the source.
    - ``MALFORMED_CARD``: a card body doesn't match the expected
      shape for its kind (raised by typed views, not by the tokenizer).
    - ``INVALID_RANGE``: caller passed bad offsets to a primitive like
      ``replace_span``.
    """

    UNTERMINATED_QUOTE = "unterminated_quote"
    UNBALANCED_BRACE = "unbalanced_brace"
    UNBALANCED_PAREN = "unbalanced_paren"
    UNEXPECTED_CHAR = "unexpected_char"
    MALFORMED_CARD = "malformed_card"
    INVALID_RANGE = "invalid_range"


class SpiceLexError(ValueError):
    """Structured tokenizer / view fault.

    Carries a machine-readable ``category``, the offending ``position``
    in the source body (when applicable), the source ``body``, and an
    optional ``suggestion`` for the user. Stringifies to a human
    message that bundles all of the above.
    """

    def __init__(
        self,
        category: SpiceLexErrorCategory,
        message: str,
        *,
        position: int = -1,
        body: str = "",
        suggestion: str = "",
    ) -> None:
        self.category = category
        self.position = position
        self.body = body
        self.suggestion = suggestion
        self.message = message
        super().__init__(self._format())

    def _format(self) -> str:
        parts: list[str] = [self.message] if self.message else []
        if self.position >= 0:
            parts.append(f"at position {self.position}")
        if self.body:
            display = self.body if len(self.body) <= 80 else self.body[:77] + "..."
            parts.append(f"in body {display!r}")
        if self.suggestion:
            parts.append(f"— suggestion: {self.suggestion}")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Layer 3: body tokenizer
# ---------------------------------------------------------------------------


class TokenKind(Enum):
    BARE = "bare"
    QUOTED = "quoted"
    BRACED = "braced"
    PARENED = "parened"
    KEY_VALUE = "key_value"
    EQUALS = "equals"
    COMMENT_TRAIL = "comment_trail"


@dataclass(frozen=True)
class Token:
    """One classified token from a card body.

    ``text`` always carries the original substring exactly as it appeared
    in the source — no normalization. For ``KEY_VALUE`` tokens, ``key``
    and ``value`` decompose ``text`` around the first ``=``; ``value`` may
    itself be a balanced ``{...}`` / ``(...)`` / ``"..."`` group.

    ``body_offset`` is the start position of the token in its source
    body and ``body_length`` is the actual byte span. For atomic
    tokens (BARE/QUOTED/BRACED/PARENED) ``body_length == len(text)``.
    For ``KEY_VALUE`` ``text`` is a canonical ``key=value`` rendering
    (no surrounding whitespace) but ``body_length`` covers the
    original span including any whitespace around ``=`` — setters use
    the body span for format-preserving replacement.
    """

    kind: TokenKind
    text: str
    key: str | None = None
    value: str | None = None
    body_offset: int = -1
    body_length: int = -1

    @property
    def body_end(self) -> int:
        """End offset in body (exclusive). ``body_offset + body_length``."""
        return self.body_offset + self.body_length


# Characters that terminate a BARE token outside any nesting context. A ``$``
# inside a word is part of it (``N$1``); one that stands alone begins a comment.
_BARE_TERMINATORS: frozenset[str] = frozenset(" \t\r\n={}(),\"';")


_T = TypeVar("_T")


def copies_by_name(items: Iterable[tuple[str, _T]]) -> dict[str, list[_T]]:
    """Each parameter name, case-folded as SPICE reads it, with what is given
    for it in order: a name given twice has two entries. The one rule for what
    counts as a parameter given more than once, which every reader that
    reports one shares."""
    copies: dict[str, list[_T]] = {}
    for name, item in items:
        copies.setdefault(name.casefold(), []).append(item)
    return copies


def tokenize_body(body: str) -> list[Token]:
    """Tokenize a merged card body into classified tokens.

    Single-pass hand-rolled state machine. State is implicit in the
    recursive structure: balanced ``{...}`` and ``(...)`` are consumed
    as one atom, quoted strings are consumed to their closing quote.
    ``KEY_VALUE`` is recognized in a post-pass that merges
    ``BARE/QUOTED  EQUALS  ATOM`` triples.

    Raises ``SpiceLexError`` on unbalanced delimiters. Empty / whitespace
    bodies return an empty list.
    """
    atoms = list(_iter_atoms(body))
    return list(_merge_key_values(atoms, body))


def key_value_tokens(text: str) -> list[Token]:
    """The ``KEY=VALUE`` tokens of ``text`` in order, or none when it does not
    lex: what a part's attribute or a card body gives as parameters."""
    try:
        tokens = tokenize_body(text)
    except SpiceLexError:
        return []
    return [tok for tok in tokens if tok.kind == TokenKind.KEY_VALUE and tok.key]


# Internal atom alias for the equals sentinel. Passed through to callers
# as ``TokenKind.EQUALS`` when not part of a ``KEY_VALUE`` triple — that
# matters for ``.MEAS WHEN expr=value`` clauses where ``=`` is a
# comparison, not an assignment.
_EQUALS = TokenKind.EQUALS.value


@dataclass(frozen=True)
class _Atom:
    kind: str  # TokenKind value or _EQUALS
    text: str
    offset: int  # start position in the body string


def _iter_atoms(body: str) -> Iterator[_Atom]:
    """Walk ``body`` once, emitting atomic tokens (incl. EQUALS sentinel)."""
    i = 0
    n = len(body)
    while i < n:
        c = body[i]

        # Whitespace and comma are token boundaries with no atom emitted.
        # Comma at top level is rare in SPICE bodies but harmless to skip.
        if c.isspace() or c == ",":
            i += 1
            continue

        # Comment trail consumes the rest of the body. Layer 1 strips
        # trailing comments before they reach us, but tokenize_body is
        # also called directly on raw bodies (e.g. ad-hoc validation).
        if c == ";" or (c == "$" and _lone_dollar(body, i)):
            yield _Atom(TokenKind.COMMENT_TRAIL.value, body[i:], i)
            return

        # Double-quoted strings, and single-quoted expressions (ngspice
        # numparam: rth='(expr)'): consume to the matching closing quote.
        if c in ('"', "'"):
            end = _closing_quote(body, i)
            yield _Atom(TokenKind.QUOTED.value, body[i : end + 1], i)
            i = end + 1
            continue

        if c == "{":
            end = _scan_balanced(body, i, "{", "}")
            yield _Atom(TokenKind.BRACED.value, body[i : end + 1], i)
            i = end + 1
            continue

        if c == "(":
            end = _scan_balanced(body, i, "(", ")")
            yield _Atom(TokenKind.PARENED.value, body[i : end + 1], i)
            i = end + 1
            continue

        if c == "=":
            yield _Atom(_EQUALS, "=", i)
            i += 1
            continue

        # Stray closer at top level — unbalanced.
        if c in (")", "}"):
            raise SpiceLexError(
                SpiceLexErrorCategory.UNEXPECTED_CHAR,
                f"unexpected {c!r} (no matching opener)",
                position=i,
                body=body,
                suggestion=f"check for a missing opening "
                f"{'(' if c == ')' else '{'} earlier in the body",
            )

        # BARE token: read until a terminator.
        start = i
        while i < n and body[i] not in _BARE_TERMINATORS:
            i += 1
        yield _Atom(TokenKind.BARE.value, body[start:i], start)


def _closing_quote(body: str, i: int, where: str = "") -> int:
    """Index of the quote that closes the one at ``body[i]``.

    Raises ``SpiceLexError`` at the opening quote, naming that quote, when
    nothing closes it. ``where`` adds context to the message.
    """
    quote = body[i]
    end = body.find(quote, i + 1)
    if end < 0:
        raise SpiceLexError(
            SpiceLexErrorCategory.UNTERMINATED_QUOTE,
            f"unterminated quoted string{where}",
            position=i,
            body=body,
            suggestion=f"add a closing {quote} after the opening quote",
        )
    return end


def _refuse_unclosed_paren(body: str, start: int) -> None:
    """Raise for the ``(`` at ``start`` when no ``)`` closes it, counting
    parentheses alone. A brace that fails inside an open parenthesis is then
    reported as the parenthesis left open, the fault a reader asks about
    (``spice_validator.meas_unclosed_paren_refused``), not as the brace."""
    depth = 0
    i = start
    while i < len(body):
        c = body[i]
        if c in ('"', "'"):
            end = body.find(c, i + 1)
            if end < 0:
                return  # a quote left open: that is the fault, not the parenthesis
            i = end + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return
        i += 1
    raise SpiceLexError(
        SpiceLexErrorCategory.UNBALANCED_PAREN,
        "unterminated (...)",
        position=start,
        body=body,
        suggestion="check for a missing ) matching the (",
    )


def _scan_balanced(body: str, start: int, opener: str, closer: str) -> int:
    """Return the index of the matching ``closer`` for ``body[start] == opener``.

    ``{`` and ``(`` nest inside their own kind; quoted strings inside them are
    skipped as opaque. A brace's contents are one value, read as an
    expression, so a parenthesis inside it is the expression's own. A
    parenthesis group's contents are parts of the card, which a view splits
    again (a ``.model`` card's parameters, a function's arguments), so a
    brace opened inside one closes before it: ``(is={1e-14)`` is as
    unreadable as ``is={1e-14``. Raises ``SpiceLexError`` on unbalanced input.
    """
    assert body[start] == opener
    depth = 1
    i = start + 1
    n = len(body)
    while i < n:
        c = body[i]
        if c == '"' or c == "'":
            i = _closing_quote(body, i, f" inside {opener}...{closer}") + 1
            continue
        if opener == "(" and c == "{":
            try:
                i = _scan_balanced(body, i, "{", "}") + 1
            except SpiceLexError:
                _refuse_unclosed_paren(body, start)
                raise
            continue
        if opener == "(" and c == "}":
            _refuse_unclosed_paren(body, start)
            raise SpiceLexError(
                SpiceLexErrorCategory.UNEXPECTED_CHAR,
                "unexpected '}' (no matching opener)",
                position=i,
                body=body,
                suggestion="check for a missing opening { earlier in the body",
            )
        if c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    cat = (
        SpiceLexErrorCategory.UNBALANCED_BRACE
        if opener == "{"
        else SpiceLexErrorCategory.UNBALANCED_PAREN
    )
    raise SpiceLexError(
        cat,
        f"unterminated {opener}...{closer}",
        position=start,
        body=body,
        suggestion=f"check for a missing {closer} matching the {opener}",
    )


def _merge_key_values(atoms: Sequence[_Atom], body: str) -> Iterator[Token]:
    """Merge ``BARE/QUOTED  EQUALS  ATOM`` triples into ``KEY_VALUE`` tokens.

    Atoms outside such a triple pass through as their original kind —
    including standalone ``EQUALS``, which appears when ``=`` is used
    as a comparison operator (``.MEAS WHEN mag(V(out))=0.7``) rather
    than a key-value assignment. ``body`` is the text the atoms were read
    from, consulted for the separator between two atoms.
    """
    n = len(atoms)
    i = 0
    while i < n:
        a = atoms[i]
        # KEY=VALUE merge: BARE/QUOTED followed by EQUALS followed by
        # any value-bearing atom.
        if (
            a.kind in (TokenKind.BARE.value, TokenKind.QUOTED.value)
            and i + 2 < n
            and atoms[i + 1].kind == _EQUALS
            and atoms[i + 2].kind
            in {
                TokenKind.BARE.value,
                TokenKind.QUOTED.value,
                TokenKind.BRACED.value,
                TokenKind.PARENED.value,
            }
        ):
            v = atoms[i + 2]
            value_text = v.text
            value_end = v.offset + len(v.text)
            consumed = 3
            # An unbraced behavioral expression splits into several atoms
            # because ``(`` ends a BARE run while operators (``* / - +``) do
            # not: ``V=V(in)*2`` lexes as BARE ``V`` / PARENED ``(in)`` / BARE
            # ``*2``, and ``V=V(p)-V(n)`` adds a second PARENED. Greedily
            # re-join atoms that are GLUED to the value (no whitespace gap) so
            # the whole expression lands in one KEY_VALUE instead of leaving
            # the tail as stray remnant tokens — which otherwise read back as
            # ``<unparseable>`` and silently corrupt a value-edit. This also
            # subsumes the whitespace-around-``=`` function-call case
            # (``V = if(...)``). A glued BARE that is itself the next ``key=``
            # (followed by EQUALS) is left alone, so a missing space before the
            # next parameter does not swallow it.
            #
            # A comma-continued list is one value too: ``IC=1,2,3`` (device
            # initial conditions) and ``tc=0.001,1e-6`` (temperature
            # coefficients). The comma is a separator, so it is skipped as an
            # atom; an atom whose only separator from the value is one comma,
            # with or without whitespace around it, continues the value. The
            # same next-``key=`` guard keeps ``Is=1e-14, N=1`` two parameters.
            j = i + 3
            while j < n and atoms[j].kind not in (_EQUALS, TokenKind.COMMENT_TRAIL.value):
                nxt = atoms[j]
                gap = body[value_end : nxt.offset]
                if gap and gap.strip() != ",":
                    break
                if nxt.kind == TokenKind.BARE.value and j + 1 < n and atoms[j + 1].kind == _EQUALS:
                    break
                value_text += ("," if gap else "") + nxt.text
                value_end = nxt.offset + len(nxt.text)
                consumed += 1
                j += 1
            # The body span runs from the start of the key to the end
            # of the value, so any whitespace around ``=`` (``KP = 100u``)
            # is included. ``text`` is the canonical no-whitespace form.
            body_length = value_end - a.offset
            yield Token(
                kind=TokenKind.KEY_VALUE,
                text=f"{a.text}={value_text}",
                key=a.text,
                value=value_text,
                body_offset=a.offset,
                body_length=body_length,
            )
            i += consumed
            continue
        # Plain atom passes through (EQUALS included — see docstring).
        yield Token(
            kind=TokenKind(a.kind),
            text=a.text,
            body_offset=a.offset,
            body_length=len(a.text),
        )
        i += 1


# ---------------------------------------------------------------------------
# Layer 1: line-level lexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BodySegment:
    """One contiguous slice of ``body`` mapped back to a raw line.

    Built by ``lex`` per card. For a single-line card there is exactly
    one segment covering the entire body. For a continuation card,
    one segment per raw line — ``raw_col_start`` accounts for the
    ``+`` continuation marker (which is replaced with a space in
    ``body`` so tokenizer offsets are 1:1 with raw column offsets).
    """

    body_start: int
    body_end: int  # exclusive
    raw_line_idx: int
    raw_col_start: int


@dataclass
class SpiceCard:
    """One logical SPICE card.

    ``raw_lines`` preserves the original source lines verbatim — emit
    copies them when the card is clean. ``body`` is the merged,
    comment-stripped string for parsers; for ``kind="comment"``,
    ``kind="blank"``, and ``kind="control"`` (the opaque ngspice
    ``.control`` region), ``body`` is the empty string.

    ``name`` is a kind-dependent fast-lookup field, set at lex time so
    iteration helpers (``find_model``, ``iter_by_kind``) don't have to
    re-parse every card. The exact meaning depends on ``kind``:

    - ``"model"`` — model name (``.MODEL <name> ...``)
    - ``"param"`` — param name (``.PARAM <name>=...``); ``None`` on a line
      that defines several
    - ``"instance"`` — instance ref (``Rxxx``, ``M1``, ...)
    - ``"subckt"`` — subcircuit name (``.SUBCKT <name> ...``)
    - ``"ends"`` — matching subckt name on ``.ENDS [name]``, else ``None``
    - ``"meas"`` — measurement label
    - everything else — ``None``

    For type-safe access prefer the typed properties below
    (``model_name``, ``instance_ref``, etc.) which return ``None`` when
    the card kind doesn't match.

    ``body_layout`` maps body offsets back to ``raw_lines`` positions
    so setters can do format-preserving in-place replacement via
    ``replace_span``. For multi-line continuation cards, ``body_layout``
    has one ``BodySegment`` per raw line.

    ``scope`` is the ``.SUBCKT`` nesting tuple — ``()`` is top level,
    ``("OUTER",)`` is inside ``.SUBCKT OUTER``, ``("OUTER", "INNER")``
    inside a nested ``.SUBCKT INNER`` within ``OUTER``.

    ``trailing`` is set on cards that appear after a top-level ``.END``;
    LTspice ignores them but we preserve them for round-trip.

    ``dirty`` is flipped by typed-view setters (in ``spice_lex_views``)
    when fields change. ``emit`` re-renders dirty cards; clean cards
    copy ``raw_lines`` verbatim.
    """

    kind: CardKind
    raw_lines: list[str]
    body: str
    line_start: int
    name: str | None = None
    scope: tuple[str, ...] = ()
    trailing: bool = False
    dirty: bool = False
    body_layout: list[BodySegment] = field(default_factory=list)

    # ---- typed name accessors -------------------------------------------------
    @property
    def model_name(self) -> str | None:
        """Model name if this is a ``.MODEL`` card, else ``None``."""
        return self.name if self.kind == "model" else None

    @property
    def param_name(self) -> str | None:
        """Param name if this is a ``.PARAM`` card, else ``None``."""
        return self.name if self.kind == "param" else None

    @property
    def instance_ref(self) -> str | None:
        """Instance reference (``R1``, ``M1``, ...) for instance cards, else ``None``."""
        return self.name if self.kind == "instance" else None

    @property
    def subckt_name(self) -> str | None:
        """Subcircuit name for ``.SUBCKT`` openers, else ``None``."""
        return self.name if self.kind == "subckt" else None

    @property
    def meas_label(self) -> str | None:
        """Measurement label for ``.MEAS`` cards, else ``None``."""
        return self.name if self.kind == "meas" else None

    def line_at(self, body_offset: int) -> int:
        """The 1-based source line that holds ``body[body_offset]``."""
        seg = _segment_for_offset(self.body_layout, body_offset)
        return self.line_start + (seg.raw_line_idx if seg is not None else 0)

    def replace_span(self, body_start: int, body_end: int, new_text: str) -> None:
        """Replace ``body[body_start:body_end]`` with ``new_text`` atomically.

        Format-preserving when the span sits within a single
        ``BodySegment`` — only the affected slice of one raw line is
        rewritten; other raw lines stay byte-identical.

        Raises ``ValueError`` for spans crossing segment boundaries
        (caller falls back to ``replace_body`` for the canonical
        rerender). Empty spans are allowed (``body_end == body_start``,
        meaning insertion at that position).
        """
        if body_start < 0 or body_end > len(self.body) or body_start > body_end:
            raise SpiceLexError(
                SpiceLexErrorCategory.INVALID_RANGE,
                f"replace_span: invalid range [{body_start}, {body_end}) "
                f"for body of length {len(self.body)}",
            )
        seg = _segment_for_offset(self.body_layout, body_start)
        if seg is None:
            raise SpiceLexError(
                SpiceLexErrorCategory.INVALID_RANGE,
                f"replace_span: offset {body_start} has no covering segment",
            )
        # End offset must fall within the same segment (inclusive of segment end).
        if body_end > seg.body_end:
            raise SpiceLexError(
                SpiceLexErrorCategory.INVALID_RANGE,
                f"replace_span: range [{body_start}, {body_end}) crosses segment boundary "
                f"at {seg.body_end}",
                suggestion="use replace_body for multi-segment edits",
            )
        # Map body offsets to raw column offsets.
        col_start = seg.raw_col_start + (body_start - seg.body_start)
        col_end = seg.raw_col_start + (body_end - seg.body_start)
        line = self.raw_lines[seg.raw_line_idx]
        self.raw_lines[seg.raw_line_idx] = line[:col_start] + new_text + line[col_end:]
        # Update body and shift downstream segment offsets by the length delta.
        delta = len(new_text) - (body_end - body_start)
        self.body = self.body[:body_start] + new_text + self.body[body_end:]
        self.body_layout = _shift_segments_after(self.body_layout, seg, body_end, delta)
        self.dirty = True

    def replace_body(self, new_body: str) -> None:
        """Canonical-form rerender. Collapses to a single line.

        Used when a setter's change can't be expressed as a span
        replacement — typically when appending or inserting new tokens.
        Preserves the trailing line ending of the original last raw
        line. After this call, ``body_layout`` holds a single segment.
        """
        eol = _trailing_newline_str(self.raw_lines)
        self.body = new_body
        self.raw_lines = [new_body + eol]
        self.body_layout = [
            BodySegment(
                body_start=0,
                body_end=len(new_body),
                raw_line_idx=0,
                raw_col_start=0,
            )
        ]
        self.dirty = True


def _segment_for_offset(segments: list[BodySegment], offset: int) -> BodySegment | None:
    """Return the segment containing ``offset``, or ``None`` if out of range."""
    for seg in segments:
        if seg.body_start <= offset < seg.body_end or (
            offset == seg.body_end and offset == seg.body_start
        ):
            return seg
    # Allow ``offset == body_end`` of last segment for insertion at end.
    if segments and offset == segments[-1].body_end:
        return segments[-1]
    return None


def _shift_segments_after(
    segments: list[BodySegment],
    target: BodySegment,
    body_end: int,
    delta: int,
) -> list[BodySegment]:
    """Return new segment list reflecting an edit of ``[body_start, body_end)``.

    The target segment grows/shrinks by ``delta``; segments after it
    shift by ``delta``.
    """
    new_segments: list[BodySegment] = []
    for seg in segments:
        if seg is target:
            new_segments.append(
                BodySegment(
                    body_start=seg.body_start,
                    body_end=seg.body_end + delta,
                    raw_line_idx=seg.raw_line_idx,
                    raw_col_start=seg.raw_col_start,
                )
            )
        elif seg.body_start >= body_end:
            new_segments.append(
                BodySegment(
                    body_start=seg.body_start + delta,
                    body_end=seg.body_end + delta,
                    raw_line_idx=seg.raw_line_idx,
                    raw_col_start=seg.raw_col_start,
                )
            )
        else:
            new_segments.append(seg)
    return new_segments


def _trailing_newline_str(raw_lines: list[str]) -> str:
    """Return the line ending of the last raw line ('', '\\n', '\\r\\n')."""
    if not raw_lines:
        return ""
    last = raw_lines[-1]
    if last.endswith("\r\n"):
        return "\r\n"
    if last.endswith("\n"):
        return "\n"
    return ""


@dataclass
class LexResult:
    """Output of ``lex``: cards plus any warnings from malformed input."""

    cards: list[SpiceCard]
    warnings: list[str] = field(default_factory=list)


# Directive recognition. Order matters: ``.ends`` must be checked before
# ``.end`` since the former is a prefix of the latter.
def _classify_directive(head: str) -> CardKind:
    """Classify a card by its first whitespace-delimited token (lowercased).

    ``head`` is ``.something`` already known to start with ``.``.
    """
    h = head.lower()
    if h == ".model":
        return "model"
    # LTspice 26, LTspice XVII and ngspice read ``.params`` as ``.param``
    # (``deck/card_grid_directive_variants_lower``).
    if h in (".param", ".params"):
        return "param"
    if h == ".subckt":
        return "subckt"
    if h == ".ends":
        return "ends"
    if h == ".end":
        return "end"
    if h in (".meas", ".measure"):
        return "meas"
    return "directive"


def _is_continuation(stripped: str) -> bool:
    """Continuation lines start with ``+`` (after optional whitespace).

    ``stripped`` is a raw line with its leading whitespace already removed —
    ``lex`` strips each line once and hands the result to every per-line
    predicate.
    """
    return stripped.startswith("+")


def _line_directive_head(stripped: str) -> str:
    """Lowercased leading ``.token`` of a leading-stripped line, or ``""``."""
    if not stripped.startswith("."):
        return ""
    return stripped.split(None, 1)[0].lower()


def _build_body_with_layout(
    raw_group: list[str],
) -> tuple[str, list[BodySegment]]:
    """Construct the merged body and the body→raw layout map.

    Each non-trivia raw line contributes one ``BodySegment``. Whitespace
    is preserved verbatim per line so a body offset within a segment
    maps 1:1 to a raw-line column. The ``+`` continuation marker is
    replaced with a space in the body so the tokenizer doesn't see it;
    that space lives at the same column where the ``+`` sat in the
    raw line, so any token positioned at or after the ``+`` in the
    raw line maps correctly to body offsets. Each line's comment
    (``_comment_column``) is left out of the body, the line's segment
    ending before it.
    """
    parts: list[str] = []
    segments: list[BodySegment] = []
    body_offset = 0
    brace = 0
    for j, raw_line in enumerate(raw_group):
        if j and _classify_line(raw_line.lstrip()) in ("comment", "blank"):
            continue
        # Strip line ending for body purposes. Raw line itself stays untouched.
        if raw_line.endswith("\r\n"):
            line_text = raw_line[:-2]
        elif raw_line.endswith("\n"):
            line_text = raw_line[:-1]
        else:
            line_text = raw_line
        if j == 0:
            piece = line_text
        else:
            # Continuation: replace the leading ``+`` with a space at
            # the same column. Find the ``+`` position (after any
            # leading whitespace).
            stripped = line_text.lstrip()
            assert stripped.startswith("+")
            plus_col = len(line_text) - len(stripped)
            piece = line_text[:plus_col] + " " + line_text[plus_col + 1 :]
        # A comment ends at the end of its line; the card goes on on the next
        # ``+`` line (recorded: deck/comment_then_continuation,
        # deck/comment_in_model_parens).
        # Only these characters change what the scan finds; most lines hold none.
        comment = None
        if _COMMENT_OR_BRACE.search(piece):
            comment, brace = _comment_column(piece, brace)
        if comment is not None:
            piece = piece[:comment].rstrip()
            if j and not piece:
                continue
        parts.append(piece)
        segments.append(
            BodySegment(
                body_start=body_offset,
                body_end=body_offset + len(piece),
                raw_line_idx=j,
                raw_col_start=0,
            )
        )
        body_offset += len(piece)
    return "".join(parts), segments


_COMMENT_OR_BRACE = re.compile(r"[;${}]")


def _lone_dollar(text: str, i: int) -> bool:
    """Whether the ``$`` at ``text[i]`` stands alone, which makes it a comment:
    at the start or after whitespace, and before whitespace or the end. Both
    LTspice builds read ``1k $ 2k`` as ``1k`` and a comment, and ``N$1`` and
    ``$N_0001`` as node names (deck/comment_dollar, deck/dollar_*)."""
    return (
        text[i] == "$"
        and (i == 0 or text[i - 1].isspace())
        and (i + 1 == len(text) or text[i + 1].isspace())
    )


def _comment_column(line: str, brace: int = 0) -> tuple[int | None, int]:
    """Where the comment on one line of a card starts, if it has one, and the
    brace depth at the end of the line given the depth at its start.

    A ``;`` begins a comment anywhere outside a quoted string or braces, inside
    parentheses too; a ``$`` begins one where it stands alone. Quotes do not
    carry across lines; an expression in braces may.
    """
    quote: str | None = None
    for i, c in enumerate(line):
        if quote is not None:
            if c == quote:
                quote = None
            continue
        if c in ('"', "'"):
            quote = c
        elif c == "{":
            brace += 1
        elif c == "}":
            brace = max(0, brace - 1)
        elif brace == 0 and (c == ";" or (c == "$" and _lone_dollar(line, i))):
            return i, brace
    return None, brace


def _classify_line(stripped: str) -> CardKind:
    """Classify a single leading-stripped, non-continuation line by its leading
    character.

    Continuation lines must be merged before classification.
    """
    if not stripped:
        return "blank"
    c = stripped[0]
    if c == "*":
        return "comment"
    if c == ".":
        return _classify_directive(_line_directive_head(stripped))
    # Element instance: any letter prefix is an element. Digits or
    # punctuation (other than ``.`` and ``*`` already handled) are
    # malformed but we treat them as raw instance for round-trip.
    return "instance"


# Directive pairs whose contents are NOT netlist cards, as opener → closer.
# Only ``.control`` qualifies in these dialects: an ``.if``/``.endif`` body IS
# made of netlist cards and must stay classified. Named so the next dialect that
# brings an opaque region has somewhere obvious to declare it. LTspice has no
# such region: LTspice 26 stops at the control cards, and LTspice XVII reports
# them as unknown and reads the cards between them
# (``deck/card_grid_control_lower``).
_OPAQUE_REGIONS: dict[str, str] = {".control": ".endc"}


def _control_card(
    raw_line: str,
    line_start: int,
    scope: list[str],
    trailing: bool,
) -> SpiceCard:
    """One line of an ngspice ``.control`` ... ``.endc`` region.

    The region is opaque: it holds simulator script, not netlist cards,
    and every control command collides with the SPICE element prefix
    sharing its first letter (``let`` → L, ``dc`` → D, ``meas`` → M,
    ``foreach`` → F, ``alter`` → A, ``set`` → S). Cards carry an empty
    ``body`` like comments do, so a rule that forgets to filter on
    ``kind`` still finds nothing to inspect. ``raw_lines`` keeps the
    source verbatim for round-trip.
    """
    return SpiceCard(
        kind="control",
        raw_lines=[raw_line],
        body="",
        line_start=line_start,
        scope=tuple(scope),
        trailing=trailing,
    )


def _extract_subckt_name(body: str) -> str | None:
    """Pull the subcircuit name from a ``.SUBCKT NAME ...`` body."""
    token = _extract_token_text(body, 1)
    if token is not None:
        return token
    parts = body.split(None, 2)
    if len(parts) < 2:
        return None
    return parts[1]


def _extract_ends_name(body: str) -> str | None:
    """Pull the optional name from a ``.ENDS [NAME]`` body."""
    token = _extract_token_text(body, 1)
    if token is not None:
        return token
    parts = body.split(None, 2)
    if len(parts) < 2:
        return None
    return parts[1]


#: The characters of a model name: one word with no space, quote, comma, '=',
#: ';', brace or parenthesis. A leading digit is allowed, as in ``2N2222``,
#: which both LTspice builds export as a model name (export/attributes).
_MODEL_NAME = r"[^\s={}(),\"';]+"
_PLAIN_MODEL_NAME = re.compile(rf"(?i:\s*\.model)\s+({_MODEL_NAME})(?=\s|$)")
_MODEL_NAME_TEXT = re.compile(_MODEL_NAME)


def is_model_name(text: str) -> bool:
    """Whether ``text`` is a model name as a ``.model`` card declares it.

    The one answer for reading a deck that exists: ``_extract_model_name``
    reads a ``.model`` card's name with the same characters, and a Monte Carlo
    model rule, which names a card the deck declares, asks here. A name the
    server writes asks ``written_model_name_refusal``, which is narrower. A
    lone ``$`` is a comment, never a name.
    """
    return _MODEL_NAME_TEXT.fullmatch(text) is not None and text != "$"


#: The characters a written model name may hold: those the recorded LTspice
#: decks show in a model name. The first is a letter, digit or underscore.
_RECORDED_MODEL_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]*")


def written_model_name_refusal(text: str) -> str | None:
    """Why the server must not write ``text`` into a deck as a model name, or
    None when it may.

    The one answer for a name the server writes (a ``REF@model`` swap, the
    ``instances`` form). It differs from ``is_model_name`` on purpose: that
    reads whatever name a user's deck declares, while a written name is held
    to what the recordings show LTspice reading in a model name, letters,
    digits and ``_ . : -``, so it never writes a name no recording vouches
    for. A leading digit is recorded: both builds run the model a swap to
    2N5486 names (``model-name-leading-digit``). A name that reads whole as a
    number is not, and is refused. ``tests/test_model_name_swap.py`` pins the
    difference.
    """
    fix = "write the model's name as its .model card declares it"
    if not text:
        return f"a model name is empty: {fix}"
    if any(unicodedata.category(c).startswith("C") for c in text):
        return f"{text!r} holds a control character, which a model name cannot: {fix}"
    if any(c.isspace() for c in text):
        return f"{text!r} holds white space, which ends a model name on a card: {fix}"
    if any(c in "\"'`" for c in text):
        return f"{text!r} holds a quote, which a model name cannot: {fix}"
    if _RECORDED_MODEL_NAME.fullmatch(text) is None:
        return (
            f"{text!r} holds a character that no recording shows LTspice reading in a "
            "model name, which may use letters, digits and '_ . : -' and start with a "
            f"letter, digit or '_' (a leading digit, as in 2N2222, is fine): {fix}"
        )
    # A text of those characters is one bare word to the lexer, so no further
    # check of its words is needed.
    if is_scaled_number(text):
        return (
            f"{text!r} reads whole as a number (a number with at most a scale suffix), "
            "which a simulator can take for an area or a value instead of a model "
            "name, and no recording shows LTspice reading such a name as a model: "
            f"{fix}; a name with more after the number is fine, as LTspice 26 and "
            "XVII both run a model named 2N5486"
        )
    return None


def _extract_model_name(body: str) -> str | None:
    """Pull the model name from a ``.MODEL NAME TYPE(...)`` body."""
    plain = _PLAIN_MODEL_NAME.match(body)
    if plain is not None:
        return plain.group(1)
    token = _extract_token_text(body, 1)
    if token is not None:
        return token
    parts = body.split(None, 3)
    if len(parts) < 2:
        return None
    return parts[1]


def _extract_param_name(body: str) -> str | None:
    """Pull the param name from a ``.PARAM NAME=VALUE`` body.

    Handles whitespace around the ``=`` sign. Returns ``None`` for
    multi-param ``.PARAM`` lines (rare; handled at typed-view layer), where
    no one name identifies the card.
    """
    rest = body.split(None, 1)
    if len(rest) < 2:
        return None
    # Two assignments need two "=", so most lines are settled by the count.
    if body.count("=") > 1 and _assigns_twice(body):
        return None
    tail = rest[1]
    eq = tail.find("=")
    if eq < 0:
        return tail.split(None, 1)[0]
    return tail[:eq].strip().split(None, 1)[0] if tail[:eq].strip() else None


def _assigns_twice(body: str) -> bool:
    """Whether a ``.PARAM`` body assigns more than one parameter.

    Every assignment has exactly one top-level ``=`` atom; an ``=`` inside
    quotes, braces or parentheses is part of its value's atom. The walk stops
    at the second, so a long parameter block is not tokenized to its end.
    """
    seen = 0
    try:
        for atom in _iter_atoms(body):
            if atom.kind == _EQUALS:
                seen += 1
                if seen > 1:
                    return True
    except SpiceLexError:
        return False  # malformed: keep the plain first-word reading
    return False


def _extract_instance_ref(body: str) -> str | None:
    """Pull the reference name from an instance line (first token)."""
    parts = body.split(None, 1)
    return parts[0] if parts else None


# The optional analysis-type token that may precede the NAME in a
# ``.MEAS [analysis] NAME ...`` directive. Distinct from
# ``spice_validator.ANALYSIS_KINDS`` (top-level analysis directives) and
# ``MEAS_KINDS`` (valid ``.meas <kind>`` forms): this set exists only to skip
# the token during NAME extraction, so it includes ngspice's ``sp``
# (S-parameter). ``spice_lex_views.MeasAnalysis`` mirrors these values at the
# type level (a Literal cannot be derived from a runtime constant — keep both
# in sync).
MEAS_ANALYSIS_TOKENS: frozenset[str] = frozenset({"tran", "ac", "dc", "op", "noise", "sp"})


def extract_meas_name(body: str) -> str | None:
    """Pull the measurement label from ``.MEAS [analysis] NAME ...``.

    LTspice accepts ``.MEAS NAME ...`` (analysis kind omitted, defaults
    to the active analysis) or ``.MEAS TRAN NAME ...``. We return the
    label in either case.
    """
    parts = body.split(None, 4)
    if len(parts) < 2:
        return None
    second = parts[1].lower()
    if second in MEAS_ANALYSIS_TOKENS:
        # ``.MEAS TRAN NAME ...`` — the label follows the analysis kind. A bare
        # ``.MEAS TRAN`` carries no label (the analysis token is not the name).
        return parts[2] if len(parts) >= 3 else None
    return parts[1]


def strip_matching_quotes(text: str) -> str:
    """Strip one matching quote pair from ``text`` if present."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text


def _extract_token_text(body: str, index: int) -> str | None:
    """Return token ``index`` from ``body`` using the body tokenizer.

    Falls back to caller-specific split logic when tokenization fails so
    ``lex`` preserves its round-trip-on-malformed-input contract.
    """
    try:
        tokens = [t for t in tokenize_body(body) if t.kind != TokenKind.COMMENT_TRAIL]
    except SpiceLexError:
        return None
    if len(tokens) <= index:
        return None
    return strip_matching_quotes(tokens[index].text)


_NAME_EXTRACTORS = {
    "model": _extract_model_name,
    "param": _extract_param_name,
    "instance": _extract_instance_ref,
    "subckt": _extract_subckt_name,
    "ends": _extract_ends_name,
    "meas": extract_meas_name,
}


def lex(netlist_text: str, *, title: bool = False) -> LexResult:
    """Tokenize ``netlist_text`` into a flat list of ``SpiceCard``.

    Round-trip invariant: ``emit(lex(text).cards) == text`` for
    well-formed netlists. Malformed input still round-trips
    byte-faithful; warnings are surfaced via ``LexResult.warnings``.

    With ``title`` line 1 is the deck's title: free text whatever it says,
    lexed as a comment card of its own, so it cannot open a ``.SUBCKT``,
    end the deck or take a ``+`` line. ``lex_deck`` is the reading of a
    deck that uses it.
    """
    # ``splitlines(keepends=True)`` preserves CRLF/LF for round-trip. It also
    # breaks at a carriage return alone, where LTspice 26 breaks a line and
    # LTspice XVII does not, and at a form feed, where neither build does
    # (``deck/card_grid_cr``, ``deck/card_grid_form_feed``).
    lines = netlist_text.splitlines(keepends=True)
    cards: list[SpiceCard] = []
    warnings: list[str] = []

    scope: list[str] = []
    seen_top_end = False
    open_region: str | None = None
    region_opener: int | None = None

    i = 0
    n = len(lines)
    if title and lines:
        cards.append(SpiceCard(kind="comment", raw_lines=[lines[0]], body="", line_start=1))
        i = 1
    while i < n:
        raw_line = lines[i]
        line_start = i + 1  # 1-based
        # Every per-line predicate below works on the leading-stripped line;
        # strip once here rather than inside each of them.
        stripped = raw_line.lstrip()

        # An opaque region is script, not netlist cards — see ``_control_card``.
        # Checked before continuation and classification so a ``+`` line
        # inside the region is neither merged into a script line nor
        # reported as an orphan continuation.
        head = _line_directive_head(stripped)
        if open_region is not None:
            cards.append(_control_card(raw_line, line_start, scope, seen_top_end))
            if head == _OPAQUE_REGIONS[open_region]:
                open_region = None
                region_opener = None
            i += 1
            continue
        if head in _OPAQUE_REGIONS:
            open_region = head
            region_opener = line_start
            cards.append(_control_card(raw_line, line_start, scope, seen_top_end))
            i += 1
            continue

        # Continuation lines without a preceding card become a "raw"
        # comment-style card so they round-trip without dropping.
        if _is_continuation(stripped):
            warnings.append(
                f"line {line_start}: continuation '+' with no preceding card; "
                "preserving as comment"
            )
            cards.append(
                SpiceCard(
                    kind="comment",
                    raw_lines=[raw_line],
                    body="",
                    line_start=line_start,
                    scope=tuple(scope),
                    trailing=seen_top_end,
                )
            )
            i += 1
            continue

        kind = _classify_line(stripped)

        # Comment / blank cards never have continuations; emit and move on.
        if kind in ("comment", "blank"):
            cards.append(
                SpiceCard(
                    kind=kind,
                    raw_lines=[raw_line],
                    body="",
                    line_start=line_start,
                    scope=tuple(scope),
                    trailing=seen_top_end,
                )
            )
            i += 1
            continue

        # Collect this line plus any following continuation lines.
        raw_group = [raw_line]
        i += 1
        while i < n:
            following = i
            while (
                following < n
                and _classify_line(lines[following].lstrip()) in ("comment", "blank")
                and not _is_continuation(lines[following].lstrip())
            ):
                following += 1
            if following == n or not _is_continuation(lines[following].lstrip()):
                break
            raw_group.extend(lines[i : following + 1])
            i = following + 1

        # Build the merged body and a body→raw layout map. Whitespace
        # is preserved verbatim per line so token offsets in body are
        # 1:1 with raw column offsets. ``+`` continuation markers are
        # replaced with a single space so tokenizer sees no leftover
        # syntax (the ``+`` itself never overlaps any token because
        # tokens never start at whitespace).
        body, segments = _build_body_with_layout(raw_group)

        name_extractor = _NAME_EXTRACTORS.get(kind)
        name = name_extractor(body) if name_extractor else None

        # Scope on the card is the *enclosing* (parent) scope for both
        # opener and closer — symmetric. Inner cards carry the extended
        # scope. This makes ``iter_body(scope=("FOO",))`` yield FOO's
        # body without its boundaries.
        if kind == "ends":
            if not scope:
                warnings.append(
                    f"line {line_start}: .ENDS with no matching .SUBCKT; treating as top-level"
                )
                card_scope: tuple[str, ...] = ()
            else:
                # SPICE names are case-insensitive: ``.ends opamp`` closes
                # ``.SUBCKT OPAMP``.
                if name and name.casefold() != scope[-1].casefold():
                    warnings.append(
                        f"line {line_start}: .ENDS {name!r} does not match "
                        f"opener {scope[-1]!r}; closing the open scope anyway"
                    )
                scope.pop()
                card_scope = tuple(scope)
        else:
            card_scope = tuple(scope)

        card = SpiceCard(
            kind=kind,
            raw_lines=raw_group,
            body=body,
            line_start=line_start,
            name=name,
            scope=card_scope,
            # The .END that ends the deck is read; every card after it is
            # trailing, a second .END among them.
            trailing=seen_top_end,
            body_layout=segments,
        )
        cards.append(card)

        if kind == "end" and not scope:
            seen_top_end = True

        if kind == "subckt":
            if name:
                scope.append(name)
            else:
                warnings.append(f"line {line_start}: .SUBCKT with no name")
                scope.append("<anon>")

    if scope:
        warnings.append(f"EOF with unclosed .SUBCKT scope(s): {scope}")
    if open_region is not None:
        warnings.append(
            f"line {region_opener}: {open_region} with no matching "
            f"{_OPAQUE_REGIONS[open_region]}; "
            "the rest of the deck is treated as control script"
        )

    return LexResult(cards=cards, warnings=warnings)


class LibraryPart(NamedTuple):
    """One part of a library a reader takes definitions from: an outermost
    ``.SUBCKT`` block, from its opener's line to its ``.ENDS`` line, with its
    name as definitions are keyed (None where the opener names none); or,
    with ``include`` set, a line outside every block that names another file
    (an ``.include`` or ``.lib`` line, ``name`` None)."""

    name: str | None
    text: str
    include: bool = False


def library_parts(text: str) -> list[LibraryPart]:
    """The outermost ``.SUBCKT`` blocks of a library's ``text`` and the lines
    outside them that name another file, in the file's order: what a reader
    that needs a few definitions of a large library lexes, and where the
    files it names stand, where :func:`lex` of the whole file would take
    seconds. A line opens or closes a block as :func:`lex` reads it, and
    none does inside an opaque region (``.control``)."""
    parts: list[tuple[str | None, list[str], bool]] = []
    depth = 0
    open_region: str | None = None
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.lstrip()
        head = _line_directive_head(stripped)
        if open_region is not None:
            if head == _OPAQUE_REGIONS[open_region]:
                open_region = None
        elif head in _OPAQUE_REGIONS:
            open_region = head
        elif head == ".subckt":
            if depth == 0:
                name = _extract_subckt_name(stripped.rstrip())
                parts.append((name.casefold() if name else None, [], False))
            depth += 1
        elif head in INCLUDE_HEADS and depth == 0:
            parts.append((None, [raw_line], True))
        if depth:
            parts[-1][1].append(raw_line)
        if open_region is None and head == ".ends" and depth:
            depth -= 1
    return [LibraryPart(name, "".join(lines), include) for name, lines, include in parts]


def _read_cards(cards: list[SpiceCard], *, title: bool) -> list[SpiceCard]:
    """The cards a simulator reads of ``lex``'s cards: not the title, which
    ``cards`` opens with when ``title``, nor a card after a top-level ``.END``.
    The one place ``lex_deck`` and ``lex_for_edit`` say so."""
    return [card for card in (cards[1:] if title else cards) if not card.trailing]


def lex_deck(netlist_text: str, *, title: bool = True) -> LexResult:
    """The cards a simulator reads from a deck, and ``lex``'s warnings.

    Line 1 of a deck is its title and is not read, whatever it says: both
    LTspice builds ran ``deck/title_card``, whose title is an ``I1`` card,
    with one ``I1``, and failed ``deck/title_directive``, whose title is the
    ``.param`` its resistor needs. Nor is a card after a top-level ``.END``
    (``deck/after_end``). ``title=False`` reads an included file, which
    begins with a card, and whose own ``.END`` ends that file alone: both
    builds read the file's first line as a card, left out the card after its
    ``.END``, and read on in the deck past the ``.include``
    (``deck/include_end``). Every reader of what a deck holds goes through here,
    so none of them can count a card the simulator never sees; an edit uses
    ``lex_for_edit``, which also holds every line for a byte-faithful
    ``emit``.
    """
    result = lex(netlist_text, title=title)
    return LexResult(cards=_read_cards(result.cards, title=title), warnings=result.warnings)


@dataclass
class EditCards:
    """A file lexed for an edit: every card, and the cards among them it may change.

    ``cards`` holds every line of the file, so ``emit(cards)`` writes it back
    byte for byte. ``read`` holds the cards among them that are read, the same
    objects, so a change made through one is in what ``emit`` writes. An edit
    chooses what to read or change from ``read`` alone: a change to a card
    outside it changes nothing the simulator runs, while its receipt says it
    did.
    """

    cards: list[SpiceCard]
    read: list[SpiceCard]
    warnings: list[str] = field(default_factory=list)
    _read_ids: frozenset[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._read_ids = frozenset(map(id, self.read))

    def reads(self, card: SpiceCard) -> bool:
        """Is ``card``, one of ``cards``, a card that is read?"""
        return id(card) in self._read_ids


def lex_for_edit(netlist_text: str, *, deck: bool) -> EditCards:
    """``netlist_text`` lexed for an edit that writes every card back.

    The cards read are the ones ``lex_deck`` reads, with ``title=deck``, both
    taken by ``_read_cards``: for a deck (``deck``) the title is a comment card
    of its own and is not read; an included file (``deck=False``) begins with
    a card. In either a card after a top-level ``.END`` is kept but not read,
    as LTspice reads them (``lex_deck``).
    """
    result = lex(netlist_text, title=deck)
    read = _read_cards(result.cards, title=deck)
    return EditCards(cards=result.cards, read=read, warnings=result.warnings)


def unreadable_cards(cards: Iterable[SpiceCard]) -> list[tuple[SpiceCard, SpiceLexError]]:
    """The cards whose body cannot be split into parts, with the reason: an
    unclosed quote, brace or parenthesis, or a closer with nothing open.

    ``lex`` keeps such a card whole, and every rule that reads a card's parts
    leaves it out, so a check reports these cards to say what it did not look
    at. Comments, blank lines and the lines of a control block are text, not
    cards with parts.
    """
    found: list[tuple[SpiceCard, SpiceLexError]] = []
    for card in cards:
        if card.kind in ("comment", "blank", "control"):
            continue
        try:
            tokenize_body(card.body)
        except SpiceLexError as exc:
            found.append((card, exc))
    return found


def is_orphan_continuation(card: SpiceCard) -> bool:
    """Whether ``card`` is a ``+`` line with no card before it to continue,
    which ``lex`` keeps as a comment so the text round-trips."""
    return card.kind == "comment" and any(
        _is_continuation(line.lstrip()) for line in card.raw_lines
    )


def directive_head(card: SpiceCard) -> str:
    """The name a directive card starts with, casefolded (``.tran``,
    ``.save``), or ``""`` for an empty body.

    Read from the card's first part, or, when the card cannot be split into
    parts (``unreadable_cards``), from its text up to where that part would
    end: a directive's name is one word, readable even when a quote or
    bracket after it is left open (``.include"models.lib`` is ``.include``).
    """
    try:
        tokens = tokenize_body(card.body)
    except SpiceLexError:
        body = card.body.lstrip()
        end = next((i for i, c in enumerate(body) if c in _BARE_TERMINATORS), len(body))
        return body[:end].casefold()
    return tokens[0].text.casefold() if tokens else ""


def is_options_card(card: SpiceCard) -> bool:
    """Whether ``card`` is an options card (``.options``, ``.option`` or
    ``.opt``, in any case; ``OPTIONS_HEADS``)."""
    return card.kind == "directive" and directive_head(card) in OPTIONS_HEADS


# ---------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------


def emit(cards: Sequence[SpiceCard]) -> str:
    """Re-render ``cards`` to text.

    Clean cards (``dirty=False``) copy ``raw_lines`` verbatim — bytes,
    whitespace, line endings preserved. Dirty cards re-render from
    their typed fields; the typed-view layer is responsible for
    producing a sensible ``raw_lines`` replacement when it flips
    ``dirty=True``.

    Round-trip contract: ``emit(lex(text).cards) == text`` when no
    setters have run.
    """
    out: list[str] = []
    for card in cards:
        out.extend(card.raw_lines)
    return "".join(out)


def line_break(cards: Sequence[SpiceCard]) -> str:
    """The line break of the text ``cards`` were lexed from: the one its
    first line that has one ends with, else ``\\n``. A line an edit adds ends
    with it, so a file keeps its own line breaks."""
    for card in cards:
        for raw in card.raw_lines:
            if raw.endswith("\n"):
                return "\r\n" if raw.endswith("\r\n") else "\n"
    return "\n"


def control_blocks(cards: Sequence[SpiceCard]) -> list[list[SpiceCard]]:
    """Each ngspice ``.control`` ... ``.endc`` region among ``cards``, in order:
    its cards from the ``.control`` line to the ``.endc`` line, as ``lex``
    found the region. A region with no ``.endc`` is not one. Pass the cards
    that are read (``lex_deck``, ``EditCards.read``), so a region in a deck's
    title or after its ``.END`` is none."""
    blocks: list[list[SpiceCard]] = []
    current: list[SpiceCard] | None = None
    for card in cards:
        if card.kind != "control" or not card.raw_lines:
            current = None
            continue
        head = _line_directive_head(card.raw_lines[0].lstrip())
        if current is None:
            if head in _OPAQUE_REGIONS:
                current = [card]
            continue
        current.append(card)
        if head == _OPAQUE_REGIONS[".control"]:
            blocks.append(current)
            current = None
    return blocks


# ---------------------------------------------------------------------------
# Interop helpers for spicelib and file-based workflows
# ---------------------------------------------------------------------------


def cards_from_path(path: object) -> LexResult:
    """Read a netlist file and lex it.

    ``path`` is anything ``pathlib.Path`` accepts. Encoding detection
    (BOM + UTF-16-without-BOM heuristic) is shared with ``library_parser``
    via ``lib.encoding`` so LTspice's stock UTF-16 libraries round-trip.
    """
    from pathlib import Path

    from ltspice_mcp.lib.encoding import read_spice_text

    return lex(read_spice_text(Path(path)))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Iteration helpers
# ---------------------------------------------------------------------------


def find_matching_ends(cards: Sequence[SpiceCard], opener_idx: int) -> int | None:
    """Return the index of the ``.ENDS`` matching the ``.SUBCKT`` at ``opener_idx``.

    Walks forward at the opener's parent scope, tracking nested
    ``.SUBCKT`` / ``.ENDS`` pairs. Returns ``None`` if no matching
    closer is found before EOF.
    """
    opener = cards[opener_idx]
    parent_scope = opener.scope
    depth = 0
    for i in range(opener_idx + 1, len(cards)):
        c = cards[i]
        if c.scope != parent_scope:
            continue
        if c.kind == "subckt":
            depth += 1
        elif c.kind == "ends":
            if depth == 0:
                return i
            depth -= 1
    return None


def subckt_children(
    cards: Sequence[SpiceCard], opener_idx: int
) -> Iterator[tuple[int, SpiceCard]]:
    """Each card one level inside the ``.SUBCKT`` opened at ``opener_idx``,
    with its index; the cards inside a nested definition are left out.

    Read by span, from the opener to its ``.ENDS`` (to the end of the cards
    for one never closed), not by scope: two definitions of one name in a
    file, inline or one per library section, give their bodies the same scope
    tuple, so a scope query returns both bodies for either definition.
    """
    depth = len(cards[opener_idx].scope) + 1
    closer = find_matching_ends(cards, opener_idx)
    for i in range(opener_idx + 1, len(cards) if closer is None else closer):
        if len(cards[i].scope) == depth:
            yield i, cards[i]


#: Which of several definitions of one subcircuit name a reader keeps in
#: force: the first or the last in reading order, none because it refuses the
#: deck, or none known because what it does is not recorded.
DefinitionChoice = Literal["first", "last", "refused", "unestablished"]
#: Where the definitions of one name are: all at the top level of the deck
#: itself (``deck``), inside one subcircuit body (``nested``), or in a file
#: the deck includes, with or without one in the deck (``include``).
DefinitionPlace = Literal["deck", "nested", "include"]

_DEFINITION_PLACES: dict[DefinitionPlace, str] = {
    "deck": "at the top level of one deck",
    "nested": "inside one subcircuit",
    "include": "in a file the deck includes",
}
#: The recording that would settle a choice that is not established, by place.
_DEFINITION_RECORDINGS: dict[DefinitionPlace, str] = {
    "deck": "a recording of a deck with two top-level definitions on this build",
    "nested": "a recording of two definitions of one name inside one subcircuit",
    "include": "a recording of definitions of one name in an included file",
}
#: What LTspice 26 writes when it refuses the deck (``deck/subckt_defined_twice``).
LTSPICE_26_REFUSAL = (
    "There is more than one sub-circuit definition with this name, which is ill-formed."
)


@dataclass(frozen=True)
class DefinitionRule:
    """Which definition of a subcircuit name a reader keeps when one scope
    defines the name more than once, by where the definitions are, as
    :func:`definition_rule` derives it from the reader's
    ``simulator_build.Producer``. Readers ask it through
    :func:`settle_definitions`, never directly.

    ``reader`` names the reader for a message; ``deck``, ``nested`` and
    ``include`` are its choice in each ``DefinitionPlace``; ``most`` is the
    most definitions of one name the choices are established for (None for
    any number): beyond it, nothing is recorded.
    """

    reader: str
    deck: DefinitionChoice
    nested: DefinitionChoice
    include: DefinitionChoice
    most: int | None = None

    def choice(self, place: DefinitionPlace, count: int) -> DefinitionChoice:
        """The choice for ``count`` definitions of one name in ``place``."""
        if self.most is not None and count > self.most:
            return "unestablished"
        if place == "deck":
            return self.deck
        return self.nested if place == "nested" else self.include

    def reason(self, name: str, place: DefinitionPlace, count: int) -> str | None:
        """Why no definition of ``name`` is in force, with the fix; None when
        the reader keeps one."""
        choice = self.choice(place, count)
        fix = f"Rename or delete all but one definition of {name}."
        if choice == "refused":
            return (
                f"{self.reader} refuses a deck that defines subcircuit {name} more than "
                f'once {_DEFINITION_PLACES[place]} ("{LTSPICE_26_REFUSAL}"). {fix}'
            )
        if choice == "unestablished":
            beyond = self.most is not None and count > self.most
            needed = (
                f"a recording of {count} definitions of one name on this build"
                if beyond
                else _DEFINITION_RECORDINGS[place]
            )
            times = f"{count} times" if beyond else "more than once"
            return (
                f"Which definition of subcircuit {name} {self.reader} reads when it is "
                f"defined {times} {_DEFINITION_PLACES[place]} is not recorded "
                f"(needed: {needed}), so no definition of it was read here. {fix}"
            )
        return None


#: A rule that keeps no definition of a name given more than once in one
#: scope, for a reader of a file as written (a structural diff, a components
#: listing): it asks only which definitions share a scope and a name.
AS_WRITTEN = DefinitionRule(
    "a reading as written", "unestablished", "unestablished", "unestablished"
)


def definition_rule(producer: Producer) -> DefinitionRule:
    """The definitions ``producer`` keeps in force, from what is recorded or
    measured; the one derivation, which :func:`settle_definitions` applies.

    - ngspice keeps the first in reading order, an include read where its
      line is, and warns "redefinition of .subckt X, ignored". Measured on
      ngspice 42 in every compatibility mode, at the top level, inside a
      subcircuit, within an included file and across an include, with two
      and three definitions (``tests/test_subckt_defined_twice_per_reader.py``).
    - LTspice 26.1.1 refuses two top-level definitions in the deck itself;
      XVII runs the last of the two (recorded: ``deck/subckt_defined_twice``).
      Every LTspice 26 build is read as 26.1.1. Neither build is recorded with
      the definitions inside a subcircuit, in an included file, or with more
      than two.
    - Any other LTspice build, an LTspice whose build is not known yet,
      QSPICE and Xyce: nothing is recorded.
    """
    # Here, not at the top: simulator_build reads raws, whose parser reads
    # decks through this module.
    from ltspice_mcp.lib.simulator_build import which_ltspice

    if producer.family == "ngspice":
        return DefinitionRule("ngspice", "first", "first", "first")
    if producer.family != "ltspice":
        reader = DISPLAY.get(producer.family or "", "a simulator that is not known")
        return DefinitionRule(reader, "unestablished", "unestablished", "unestablished")
    found = which_ltspice(producer.program, producer.build)
    if found is not None and found.generation == "xvii":
        return DefinitionRule("LTspice XVII", "last", "unestablished", "unestablished", most=2)
    if found is not None and found.generation == "current" and found.major == 26:
        return DefinitionRule("LTspice 26", "refused", "unestablished", "unestablished", most=2)
    if found is None:
        reader = "an LTspice whose build is not known yet"
    elif found.generation == "iv":
        reader = "LTspice IV"
    else:
        reader = f"LTspice {found.major}" if found.major else "an LTspice of an unnumbered build"
    return DefinitionRule(reader, "unestablished", "unestablished", "unestablished")


#: A subcircuit name in the scope it is defined in: the scope's names and the
#: name, case-folded.
DefinitionKey = tuple[tuple[str, ...], str]


@dataclass(frozen=True)
class Definition:
    """One ``.SUBCKT`` definition as a reader meets it (:func:`settle_definitions`).

    ``scope`` names the subcircuits it is defined inside, outermost first
    (empty at the top level); ``file`` is the file it is read from, and
    ``in_deck`` whether that is the deck itself rather than a file it includes.
    """

    scope: tuple[str, ...]
    name: str
    file: str
    in_deck: bool

    @property
    def key(self) -> DefinitionKey:
        return (tuple(part.casefold() for part in self.scope), self.name.casefold())


@dataclass(frozen=True)
class Settled:
    """Which definition of one name in one scope is in force
    (:func:`settle_definitions`).

    ``members`` are the indexes of its definitions in the reader's list, in
    reading order; ``kept`` the one in force, None when the reader keeps none
    (``choice`` says whether it refuses the deck or nothing is recorded, and
    ``reason`` says why with the fix).
    """

    key: DefinitionKey
    name: str
    members: tuple[int, ...]
    kept: int | None
    place: DefinitionPlace
    choice: DefinitionChoice | None
    reason: str | None


def settle_definitions(found: Sequence[Definition], rule: DefinitionRule) -> list[Settled]:
    """Which definition of each subcircuit name in each scope ``rule``'s
    reader keeps in force: the one answer to that question, for a reader of
    one file (:func:`subckt_definitions`) and for one that reads a deck with
    its includes (the netlist graph, hierarchy discovery, the mismatch plan).

    ``found`` must be in reading order: the order the simulator reads the
    cards, each included file's cards where the line that includes it is.
    Definitions of one name in different scopes are different keys: a
    definition inside a subcircuit is local to it.
    """
    groups: dict[DefinitionKey, list[int]] = {}
    for index, definition in enumerate(found):
        groups.setdefault(definition.key, []).append(index)
    settled: list[Settled] = []
    for key, members in groups.items():
        name = found[members[0]].name
        if len(members) == 1:
            settled.append(Settled(key, name, tuple(members), members[0], "deck", None, None))
            continue
        if key[0]:
            place: DefinitionPlace = "nested"
        elif all(found[i].in_deck for i in members):
            place = "deck"
        else:
            place = "include"
        choice = rule.choice(place, len(members))
        kept = members[0] if choice == "first" else members[-1] if choice == "last" else None
        settled.append(
            Settled(
                key,
                name,
                tuple(members),
                kept,
                place,
                choice,
                rule.reason(name, place, len(members)),
            )
        )
    return settled


@dataclass(frozen=True)
class SubcktDefinitions:
    """The definitions a reader keeps in force in the deck's own cards
    (:func:`subckt_definitions`).

    ``in_force`` is the opener in force for each name in each scope, in card
    order. ``shadowed`` holds the cards of every definition the reader keeps
    out of force: its opener, its body, any definition nested in it, and its
    ``.ENDS``. ``unsettled`` holds, for each name defined more than once in
    one scope whose reader keeps none in force (it refuses the deck, or what
    it does is not recorded), the answer, whose ``members`` are card indexes;
    ``unsettled_cards`` their cards. A reader that takes a body by scope
    leaves both sets of cards out, since every definition of a name in one
    scope shares one scope tuple.
    """

    in_force: dict[DefinitionKey, int]
    shadowed: frozenset[int]
    unsettled: dict[DefinitionKey, Settled]
    unsettled_cards: frozenset[int]

    @property
    def aside(self) -> frozenset[int]:
        """Every card of a definition not read: shadowed or unsettled."""
        return self.shadowed | self.unsettled_cards


def _span(cards: Sequence[SpiceCard], opener: int) -> range:
    closer = find_matching_ends(cards, opener)
    return range(opener, len(cards) if closer is None else closer + 1)


def subckt_definitions(cards: Sequence[SpiceCard], rule: DefinitionRule) -> SubcktDefinitions:
    """Which ``.SUBCKT`` definition of each name in each scope of the deck's
    own cards ``rule``'s reader keeps in force (:func:`settle_definitions`).

    Scopes are settled outermost first, so a definition nested in one that is
    out of force, or unsettled, is never read.
    """
    openers = [i for i, card in enumerate(cards) if card.kind == "subckt" and card.name]
    in_force: dict[DefinitionKey, int] = {}
    shadowed: set[int] = set()
    unsettled: dict[DefinitionKey, Settled] = {}
    unsettled_cards: set[int] = set()
    for depth in sorted({len(cards[i].scope) for i in openers}):
        live = [
            i
            for i in openers
            if len(cards[i].scope) == depth and i not in shadowed and i not in unsettled_cards
        ]
        found = [Definition(cards[i].scope, cards[i].name or "", "<deck>", True) for i in live]
        for answer in settle_definitions(found, rule):
            members = tuple(live[m] for m in answer.members)
            if answer.kept is None:
                unsettled[answer.key] = Settled(
                    answer.key,
                    answer.name,
                    members,
                    None,
                    answer.place,
                    answer.choice,
                    answer.reason,
                )
                for i in members:
                    unsettled_cards.update(_span(cards, i))
                continue
            kept = live[answer.kept]
            in_force[answer.key] = kept
            for i in members:
                if i != kept:
                    shadowed.update(_span(cards, i))
    return SubcktDefinitions(
        in_force=dict(sorted(in_force.items(), key=lambda item: item[1])),
        shadowed=frozenset(shadowed),
        unsettled=dict(sorted(unsettled.items(), key=lambda item: item[1].members[0])),
        unsettled_cards=frozenset(unsettled_cards),
    )


def iter_by_kind(
    cards: Sequence[SpiceCard],
    kind: CardKind,
    scope: tuple[str, ...] | None = None,
) -> Iterator[SpiceCard]:
    """Iterate cards of ``kind``, optionally filtered to an exact scope.

    ``scope=None`` returns cards in any scope. ``scope=()`` is top level.
    """
    for card in cards:
        if card.kind != kind:
            continue
        if scope is not None and card.scope != scope:
            continue
        yield card


def iter_body(
    cards: Sequence[SpiceCard],
    scope: tuple[str, ...],
    *,
    recursive: bool = True,
) -> Iterator[SpiceCard]:
    """Iterate cards inside a given ``.SUBCKT`` scope.

    With ``recursive=True`` (default), yields every card whose scope is
    ``scope`` or a strict extension (i.e. nested subckts' bodies are
    included). With ``recursive=False``, yields only direct children
    (cards with exactly ``scope``). Boundary cards (opener and closer
    of ``scope`` itself) live at the parent scope and are never yielded.
    """
    for card in cards:
        if recursive:
            if len(card.scope) >= len(scope) and card.scope[: len(scope)] == scope:
                yield card
        else:
            if card.scope == scope:
                yield card
