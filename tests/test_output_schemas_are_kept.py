"""Every declared output schema is kept, so a change to one shows in review.

A schema loosened (a ``required`` entry or ``additionalProperties: false``
removed, a type widened, an enum member added, an ``x-cut`` changed) lets a
reply hold what it could not before, and every reply still validates against
it. ``tests/fixtures/output_schemas.json`` records each schema a handler
declares (``@registry.tool`` and ``@declare_output_schema``), by the handler's
module and name, with every key that decides what a reply may hold. Only the
``description`` and ``title`` keywords are left out, since they hold prose.

A change to a schema fails here with the difference; re-record after a
deliberate one, and the recording's diff is what review reads:

    LTSPICE_MCP_RECORD_OUTPUT_SCHEMAS=1 uv run pytest tests/test_output_schemas_are_kept.py
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import Any

import pytest

import ltspice_mcp.tools  # noqa: F401  (registers every tool)
from tests.reply_check import declared_output_schemas

RECORD = Path(__file__).parent / "fixtures" / "output_schemas.json"
RECORDING = os.environ.get("LTSPICE_MCP_RECORD_OUTPUT_SCHEMAS") == "1"

#: Keywords that hold prose, not a rule of what a reply may hold.
_PROSE = frozenset({"description", "title"})

#: Keywords whose value maps names (of properties or definitions) to schemas:
#: a property named ``title`` is kept.
_NAMED_SCHEMAS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)

#: Keywords whose value is data, kept as it is.
_DATA = frozenset({"enum", "const", "default", "examples", "required", "x-cut"})


def _kept(schema: Any) -> Any:
    """``schema`` without its prose keywords."""
    if isinstance(schema, list):
        return [_kept(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    kept: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _PROSE:
            continue
        if key in _DATA:
            kept[key] = value
        elif key in _NAMED_SCHEMAS and isinstance(value, dict):
            kept[key] = {name: _kept(child) for name, child in value.items()}
        else:
            kept[key] = _kept(value)
    return kept


def _current() -> dict[str, Any]:
    schemas: dict[str, Any] = {}
    for _module, handler, schema in declared_output_schemas():
        schemas[f"{handler.__module__}.{handler.__qualname__}"] = _kept(schema)
    return dict(sorted(schemas.items()))


def _text(schemas: dict[str, Any]) -> str:
    return json.dumps(schemas, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


CURRENT = _current()

if RECORDING:
    with RECORD.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(_text(CURRENT))

RECORDED: dict[str, Any] = json.loads(RECORD.read_text(encoding="utf-8"))


@pytest.mark.parametrize("handler", sorted(CURRENT.keys() | RECORDED.keys()))
def test_each_output_schema_is_as_recorded(handler: str):
    recorded = _text({handler: RECORDED[handler]} if handler in RECORDED else {})
    current = _text({handler: CURRENT[handler]} if handler in CURRENT else {})
    difference = "".join(
        difflib.unified_diff(
            recorded.splitlines(keepends=True),
            current.splitlines(keepends=True),
            fromfile="recorded",
            tofile="current",
        )
    )
    assert not difference, (
        f"The output schema of {handler} differs from the recording. If the "
        "change is deliberate, re-record with LTSPICE_MCP_RECORD_OUTPUT_SCHEMAS=1 "
        f"and say in the pull request what a reply may now hold.\n{difference}"
    )


def test_prose_is_left_out_and_every_rule_is_kept():
    """The recording leaves out only prose: a property named ``title`` and
    every rule beside a description stay."""
    schema = {
        "type": "object",
        "title": "Reply",
        "description": "prose",
        "required": ["title"],
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "description": "prose", "minLength": 1},
            "rows": {"type": "array", "items": {"enum": ["a"]}, "x-cut": "items"},
        },
    }
    assert _kept(schema) == {
        "type": "object",
        "required": ["title"],
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "rows": {"type": "array", "items": {"enum": ["a"]}, "x-cut": "items"},
        },
    }
