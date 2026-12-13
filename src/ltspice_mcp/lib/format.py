"""Engineering notation and formatting utilities.

Provides SPICE notation parsing for values like '1k', '10Meg', '4.7u', etc.
Used throughout the analysis tools to accept human-friendly frequency and time values.
"""

import math
import re
from collections.abc import Container
from typing import Any, TypeVar

_Number = TypeVar("_Number", int, float)


def held_to_cap(
    name: str, requested: _Number, cap: _Number, unit: str = ""
) -> tuple[_Number, str | None]:
    """The value to use for an argument with a cap, and the warning when it was held.

    A cap bounds what one call costs, so a larger value is served at the cap
    and said so, not refused: the caller asked for more of the same thing.
    """
    if requested <= cap:
        return requested, None

    def spelled(value: _Number) -> str:
        # An integer is written out whole: 3000000, not 3e+06.
        return f"{value:d}" if isinstance(value, int) else f"{value:g}"

    asked, held = spelled(requested), spelled(cap)
    return cap, f"{name}={asked}{unit} is above its cap of {held}{unit}; {held}{unit} was used."


def cut_to_time_left(name: str, requested: float, left: float, unit: str = "") -> str:
    """The warning when a wait's argument was cut to the time a ``run_code``
    snippet had left before its ``timeout_s``.

    Not a cap: the call was served, and the job it waited on goes on.
    """
    return (
        f"{name}={requested:g}{unit} was cut to {left:.1f}{unit}, the time the snippet "
        "had left; the job goes on."
    )


def cap_list(payload: dict[str, Any], key: str, items: list, cap: int, rest: str) -> None:
    """Attach ``items`` under ``key``, bounded, with explicit truncation.

    The structured channel's one truncation convention: when the list exceeds
    ``cap``, the first ``cap`` entries are attached, ``{key}_truncated``
    carries the TOTAL count, and ``rest``, the call that reads the entries
    left out, goes in the payload's ``hint`` (after any hint already there). A
    capped list is a surfaced fact, never silent, and a count with no route
    leaves the caller knowing there is more and no way to read it. Callers
    guard emptiness themselves (whether an empty list is attached or omitted
    is a per-payload contract).
    """
    if len(items) > cap:
        payload[key] = items[:cap]
        payload[f"{key}_truncated"] = len(items)
        held = payload.get("hint")
        payload["hint"] = f"{held} {rest}" if held else rest
    else:
        payload[key] = items


def cap_note(shown: int, total: int, noun: str, rest: str) -> str:
    """The sentence a reply list cut at a cap says about itself.

    The same convention as :func:`cap_list`, for a list whose cut is reported
    in prose: the TRUE total, never the count shown, and ``rest``, the route to
    the entries left out. A count with no route leaves the caller knowing
    there is more and no way to read it.
    """
    return f"showing {shown} of {total} {noun}; {rest}"


#: SI prefixes for engineering-notation display, largest first, as
#: ``(scale, prefix)``. Display only: SPICE input spells mega ``Meg`` and micro
#: ``u`` (see :data:`_SCALE_FACTORS`).
SI_PREFIXES: tuple[tuple[float, str], ...] = (
    (1e12, "T"),
    (1e9, "G"),
    (1e6, "M"),
    (1e3, "k"),
    (1.0, ""),
    (1e-3, "m"),
    (1e-6, "µ"),
    (1e-9, "n"),
    (1e-12, "p"),
    (1e-15, "f"),
)


def si_prefix(magnitude: float) -> tuple[float, str]:
    """The largest SI prefix whose scale does not exceed ``magnitude``, as
    ``(scale, prefix)``; the smallest prefix for anything below it."""
    return next(
        ((scale, prefix) for scale, prefix in SI_PREFIXES if magnitude >= scale * (1 - 1e-9)),
        SI_PREFIXES[-1],
    )


# SPICE scale factors. Matching is case-insensitive to follow SPICE convention
# (LTspice, ngspice, qspice all treat suffixes as case-insensitive).
# Order matters: longer suffixes must come first so 'Meg' matches before 'm'.
# Both 'm' and 'M' mean milli per SPICE convention; mega is spelled 'Meg'.
_SCALE_FACTORS: list[tuple[str, float]] = [
    ("meg", 1e6),
    ("mil", 25.4e-6),
    ("t", 1e12),
    ("g", 1e9),
    ("k", 1e3),
    ("m", 1e-3),
    ("u", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
    ("f", 1e-15),
]

# A number: ASCII digits only, as both LTspice builds read one (a digit of
# another script stops either build, recorded: deck/number_grid_nonascii_*).
# The exponent is possessive, so '1e3%' is the number 1e3 followed by '%',
# never the number 1 followed by the letters 'e3%'.
_MANTISSA = r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?+"
_PLAIN_NUMBER_RE = re.compile(_MANTISSA)
# A number followed by a tail that starts with a letter, of any script: both
# builds read a letter that is no scale as a unit, so '10Ω' is 10 (recorded:
# deck/ohm_utf8, deck/ohm_utf16le_bom, deck/number_grid_utf16le), as is a
# Greek letter a cp1253 deck stores as a byte cp1252 reads as 'ì'
# (deck/ohm_cp1253, deck/number_grid_cp1253). The micro sign (µ, U+00B5) is
# how LTspice's exporter spells 'u' in a netlist, and the Greek mu (μ, U+03BC)
# is what a keyboard produces; both are folded to 'u' before the suffix table
# is read.
_LETTER = r"[^\W\d_]"
_NUM_TAIL_RE = re.compile(rf"^({_MANTISSA})({_LETTER}.*)$")
# The numbers whose digits after a suffix both builds read alike (recorded:
# deck/number_grid_mantissa_digits, deck/number_grid_signed): a whole number,
# unsigned or with '+', takes them as its fraction ('1k5', '+1k5' 1500); a
# number with a point and digits on one side of it only drops them ('1.k5'
# 1000, '.5k5' 500). For any other number the builds differ ('1.5k5' is 1500
# on XVII and 2000 on LTspice 26; '-1k5' -1500 and -500; '1e3k5' 1.5e6 and
# 1000500), so such a value is refused.
_WHOLE_RE = re.compile(r"\+?[0-9]+")
_POINT_ONE_SIDE_RE = re.compile(r"[0-9]+\.|\.[0-9]+")
# A number followed by letters only, for the plain reading.
_LETTER_TAIL_RE = re.compile(rf"^({_MANTISSA})({_LETTER}+)$")
# A number with at most a scale suffix and nothing after it.
_SCALED_NUMBER_RE = re.compile(
    rf"{_MANTISSA}(?:{'|'.join(suffix for suffix, _ in _SCALE_FACTORS)})?", re.IGNORECASE
)
#: The micro sign (U+00B5) and the Greek mu (U+03BC).
MICRO_SIGNS = frozenset("µμ")
_MICRO_SIGNS = str.maketrans(dict.fromkeys(MICRO_SIGNS, "u"))


def is_scaled_number(text: str) -> bool:
    """``text`` is a SPICE number with at most a scale suffix (``8``, ``2.5k``,
    ``1meg``) and nothing after it.

    Stricter than ``parse_plain_value``, which also reads a unit after the
    suffix (``1uF``) and so would take a name such as ``2NPN`` for a number.
    """
    return _SCALED_NUMBER_RE.fullmatch(text) is not None


def fold_micro_sign(text: str) -> str:
    """``µ`` (U+00B5) and ``μ`` (U+03BC) as the ``u`` suffix, everything else
    in ``text`` untouched. LTspice's exporter writes the former; a keyboard
    produces the latter."""
    return text.translate(_MICRO_SIGNS)


def plain_number(value: str) -> float | None:
    """The number a value written as a plain number stands for, as LTspice
    reads it (``parse_spice_value``), or None for an expression (``{Rd}``,
    ``table(...)``) or anything else that is not one. The one rule for
    whether a value is a plain number, which a Monte Carlo nominal and a
    model's numeric parameters share."""
    text = value.strip()
    if not text or "{" in text or "(" in text:
        return None
    try:
        return parse_spice_value(text)
    except ValueError:
        return None


def parse_spice_value(s: str) -> float:
    """Parse a SPICE value to a float, as LTspice reads it.

    A scale suffix follows the number, in any case: T, G, Meg, k, mil, m, u,
    n, p, f, with 'mil' 25.4e-6 and both 'm' and 'M' milli (mega is 'Meg').
    What follows is read the way LTspice 26 and XVII were recorded reading
    it (``tests/test_recorded_ltspice_decks.py``):

    - digits right after a suffix are the fraction it stands in for, and an
      'R' does the same with no scale: '1k5' is 1500, '4R7' is 4.7, '2M2' is
      2.2e-3;
    - any other letters end the number, and the rest of the token is skipped:
      '1uF' is 1e-6, '10MegHz' 1e7, '1MHz' a millihertz, '2Hz' 2, '9V1' 9.

    A value is one token. A field of several, such as a source's ``5V AC 1``
    (its DC value and its AC magnitude), is not read by its leading number.
    A closing parenthesis or a comma at the end of the token is no part of
    the number, which ends before it: '1e3)' and '1e3,' are 1000, as '1k)'
    is. Both builds read the last argument of a source function so
    (recorded: raw/compress_1mv, where ``PWL(0 0 1u 1m)`` charges its RC to
    1 mV).

    Raises:
        ValueError: If ``s`` does not start with a number written in ASCII
            digits, the number is followed by something other than a letter
            (``8%``, ``1_000``), it is out of a double's range
            (``1e999``), its digits after a suffix are read differently by
            the LTspice builds (``1.5k5``, ``-1k5``, ``1e3k5``), or ``s``
            holds more than one token. ``inf`` and ``nan`` are no numbers:
            LTspice 26 refuses them and XVII takes 0.
    """
    s = _token(s)

    if _PLAIN_NUMBER_RE.fullmatch(s):
        return _finite(s)

    if len(s.split()) > 1:
        raise ValueError(
            f"Cannot parse '{s}' as one SPICE value: a value is one token, with its "
            "suffix written against the number (1ms, 15.9kHz)"
        )
    m = _NUM_TAIL_RE.match(s)
    if m is None:
        raise ValueError(
            f"Cannot parse '{s}' as SPICE value. Expected a number, optionally followed "
            f"by a suffix: {', '.join(suf for suf, _ in _SCALE_FACTORS)}"
        )
    # group(1) is always a valid float literal by construction of the regex.
    mantissa = m.group(1)
    tail = fold_micro_sign(m.group(2)).lower()
    # No scale suffix starts with 'r', so where it stands in the list is moot.
    suffix, multiplier = next(
        (
            (suffix, scale)
            for suffix, scale in (*_SCALE_FACTORS, ("r", 1.0))
            if tail.startswith(suffix)
        ),
        ("", 1.0),
    )
    rest = tail[len(suffix) :]
    digits = rest[: len(rest) - len(rest.lstrip("0123456789"))]
    if digits and suffix:
        if _WHOLE_RE.fullmatch(mantissa):
            return _finite(f"{mantissa}.{digits}", multiplier)
        if not _POINT_ONE_SIDE_RE.fullmatch(mantissa):
            raise ValueError(
                f"Cannot read '{s}' as one SPICE value: LTspice builds read the digits "
                f"after the suffix of '{mantissa}' differently; write the number whole "
                "(1.55k, not 1.5k5)"
            )
    return _finite(mantissa, multiplier)


def _token(s: str) -> str:
    """``s`` without its surrounding space and without one closing parenthesis
    or comma at its end, which is no part of a number: both LTspice builds read
    ``PWL(0 0 1u 1m)`` as ending in 1 mV (recorded: raw/compress_1mv). Only one
    is dropped; what LTspice makes of ``1e3))`` is not recorded."""
    s = s.strip()
    return s[:-1] if s[-1:] in (")", ",") else s


def _finite(number: str, scale: float = 1.0) -> float:
    """A number written in ASCII, times ``scale``, as a float, refusing one
    past a double's range: LTspice 26 and XVII take '1e999' as two different
    numbers (recorded: deck/number_grid_overflow)."""
    value = float(number) * scale
    if not math.isfinite(value):
        raise ValueError(
            f"Cannot read '{number}' as a SPICE value: it is no finite number, and LTspice "
            "26 takes it as 1e200 where XVII takes it as infinity"
        )
    return value


#: How far apart two numbers may be, relative to the larger, and still be one
#: value. A raw stores most samples in four bytes, which round a value by
#: less than a part in ten million, so a value read back from a run is still
#: the number its deck wrote. ``verify_circuit``'s ``rtol`` defaults to it. The
#: ``value`` recipe's ``exact_match`` asks with a wider one, and
#: ``metrics.AT_SNAP_RTOL`` says why. A ``.step`` value is not held to it: a
#: log prints a step value to six significant digits, which move it by up to
#: five parts in a million, so a step value is matched to those digits, as
#: ``step_values.STEP_VALUE_DIGITS`` says.
SAME_VALUE_RTOL = 1e-6


def same_value(a: float, b: float, rtol: float = SAME_VALUE_RTOL) -> bool:
    """Whether ``a`` and ``b`` are one value: within ``rtol`` of the larger
    magnitude, so ``1k``, ``1e3`` and ``1000.0`` are, once read as numbers.

    The one answer to that question for values a raw or a deck holds: the
    equivalence check's value comparison and the ``value`` recipe's
    ``exact_match`` ask it. A step value, which a log prints to six digits, is
    matched by ``step_values.same_step_value`` instead. An infinity is only
    itself, and NaN is no value.
    """
    if a == b:
        return True
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def parse_plain_value(s: str) -> float:
    """A value written the way every SPICE reads it, as a float.

    A number, a scale suffix if any, and letters after the suffix (``1k``,
    ``4.7uF``, ``10MegHz``). Not LTspice's further readings: digits after a
    suffix and a bare unit are refused, so a name such as ``2N2222`` or
    ``1N4148`` is not a number here. For a caller that tells a value from a
    name; ``parse_spice_value`` is the reading of a value LTspice will run.

    A closing parenthesis or a comma after it is no part of it, as for
    ``parse_spice_value``.

    Raises:
        ValueError: If ``s`` is not written that way.
    """
    s = _token(s)
    if _PLAIN_NUMBER_RE.fullmatch(s):
        return _finite(s)
    m = _LETTER_TAIL_RE.match(s)
    if m is not None:
        tail = fold_micro_sign(m.group(2)).lower()
        for suffix, scale in _SCALE_FACTORS:
            if tail.startswith(suffix):
                return _finite(m.group(1), scale)
    raise ValueError(f"Cannot read '{s}' as a number with a scale suffix")


def unique_name(
    base: str, taken: Container[str], *, fold: bool = False, max_len: int | None = None
) -> str:
    """``base``, or ``base-2``, ``base-3``…, whichever comes first not in ``taken``.

    With ``fold`` the comparison ignores case, and ``taken`` holds casefolded
    names. ``max_len`` shortens ``base`` so a suffixed name still fits.
    """
    candidate, counter = base, 2
    while (candidate.casefold() if fold else candidate) in taken:
        suffix = f"-{counter}"
        stem = base if max_len is None else base[: max_len - len(suffix)]
        candidate, counter = stem + suffix, counter + 1
    return candidate


def format_spice_value(value: float | str) -> str:
    """Render a numeric value for emission into a SPICE netlist.

    Strings pass through verbatim — callers are responsible for quoting,
    bracing, etc. Floats use ``%.10g`` so a parse → format → parse
    round-trip doesn't drift past meaningful precision.
    """
    if isinstance(value, str):
        return value
    return f"{value:.10g}"
