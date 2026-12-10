"""The token measure of a reply, and the notes that go with a caller-set budget.

A read tool may carry an optional ``budget`` in estimated tokens, which sets
the target the presenter (``lib/presenter.py``) cuts a reply to. This module
holds what the presenter and the tools share about it: how a payload is
measured (:func:`estimate_tokens`), the floor and description of the
``budget`` argument, and the observation that a cut reply is still over its
target (:func:`over_target_observation`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ltspice_mcp.lib import reply_fields

# The convention for estimating tokens from a payload: compact-JSON characters
# divided by four. Response size is measured the same way everywhere in this
# project (response characters, priced as model input), so a budget quoted here
# means the same thing as any other response-size number.
CHARS_PER_TOKEN = 4

# Floor on a caller-set budget. Below it a cut has nothing left to remove:
# the fact channels of a real analysis response (a completeness line, one
# failure record, one observation) already cost more than this, so a smaller
# number could only ever produce the floor plus the shortfall observation.
BUDGET_MIN_TOKENS = 500

# One sentence per fact a caller needs to decide whether to set this: the unit,
# that presentation is all it touches, and that omitting it is not "no budget".
# The per-tool mechanics live in guide section 'tools' — they are what a caller
# reads once, not what every session should pay for on the wire.
BUDGET_DESCRIPTION = (
    "Approximate response-token cap (compact characters / 4, minimum 500). "
    "Presentation only: facts are never cut. Omitted, the server's default "
    "applies. Ladder: guide section 'tools'."
)


def estimate_tokens(payload: Any, *, as_sent: bool = True) -> int:
    """Token estimate for ``payload`` — the serializer itself.

    Serializes exactly as the transport does (compact separators, no ASCII
    escaping beyond JSON's own), with ``default=str`` so an unserializable leaf
    is measured at its string length rather than raising mid-measure.

    The payload is measured as it is sent, without the fields that say
    nothing (``lib/reply_fields.py``), with the kept fields of the tool
    replying now. ``as_sent=False`` measures data that holds no fields, such
    as an inline waveform's samples, as it is, without walking every sample.

    One thing it cannot see: the non-finite substitution note the response
    builder appends when a payload carries NaN/Inf. That note lives on the
    tools layer, which this module sits below, and it is a fact channel that a
    budget would not cut anyway — so a degenerate result is a few tens of
    tokens heavier than measured here.
    """
    sent = reply_fields.omit_silent(payload, reply_fields.active_kept()) if as_sent else payload
    text = json.dumps(sent, separators=(",", ":"), default=str)
    return len(text) // CHARS_PER_TOKEN


# --------------------------------------------------------------------------
# Observations — a cut reply still over its target
# --------------------------------------------------------------------------

# A budget cut is a fact about how the response was presented, not about whether the data behind it can be trusted.
OBSERVATION_KIND = "presentation"


def over_target_observation(
    size: int, target: int, held: Mapping[str, tuple[int, int]], *, more: str = ""
) -> dict[str, Any]:
    """The fact that a reply the presenter cut (``lib/presenter.py``) is
    still over its target, and what it holds of each list it cut (``held``:
    by pointer, entries returned and total)."""
    cut = "; ".join(
        f"{pointer} holds {sent} of {total}" for pointer, (sent, total) in held.items()
    )
    return {
        "code": "budget_not_met",
        "kind": OBSERVATION_KIND,
        "detail": (
            f"This reply is an estimated {size} tokens, over its target of {target}: "
            "what is never cut (failures, observations, warnings, progress, the "
            "request's lint and source, and at least one entry of each list cut, "
            "with every field of it) is larger than the target."
            + (f" Cut: {cut}." if cut else "")
            + (f" {more}" if more else "")
        ),
    }


def append_hint(data: dict[str, Any], detail: str, *, key: str = "hint") -> None:
    """Append caller guidance once without displacing an existing route."""
    existing = data.get(key)
    if not isinstance(existing, str) or not existing:
        data[key] = detail
    elif detail not in existing:
        data[key] = f"{existing} {detail}"
