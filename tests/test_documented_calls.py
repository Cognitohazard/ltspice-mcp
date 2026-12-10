"""Every example call the documentation gives is one the server accepts.

A reader copies a call from the docs or the guide as written. Each inline code
span that starts with a registered tool's name and ``(`` is parsed (keyword
arguments whose values are JSON literals, as ``lib/continuation.mcp_call``
writes them), each ``<placeholder>`` is replaced by a value of its field's
type, and the call is validated through the tool's input model: ``inspect``'s
queries one by one, as the tool validates them, and ``jobs`` through its
action's branch.

A span that elides part of the call (``...`` or ``…``, or a placeholder whose
field cannot be typed) is a short form: it is listed in ``SHORT_FORMS`` with
its file, and the file gives one full call of the same tool that validates.
A short form is validated too: every field it names must be one the tool
takes, and only what it elides may fail (an elided value, or a required
field a ``...`` among the arguments stands for). Any other span the tool
refuses, one that is not a call as written (a bare name, ``kind: "net"``)
among them, fails.

The sentences ``lib/continuation`` writes into a cut reply are held to the
same rule, so the call a reply names is one the server accepts.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import ValidationError

import ltspice_mcp.tools  # noqa: F401  (registers every tool)
from ltspice_mcp.lib.continuation import PAGE_CALL, call_to_continue, page_call
from ltspice_mcp.tools._base import registry
from ltspice_mcp.tools.inspect_tools import QUERY_MODELS, _validate_query

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "src" / "ltspice_mcp" / "assets" / "guide"

#: The files whose example calls a reader copies.
DOCUMENTS: tuple[Path, ...] = (
    ROOT / "README.md",
    ROOT / "docs" / "USAGE.md",
    ROOT / "docs" / "DESIGN.md",
    ROOT / "docs" / "design" / "mcp_surface.md",
    *sorted(GUIDE.glob("*.md")),
)

_TOOLS = {registered.definition.name: registered for registered in registry._registered}
_SPAN = re.compile(r"`(" + "|".join(map(re.escape, sorted(_TOOLS))) + r")\(([^`]*)\)`")
#: A placeholder outside a string: ``<a cut entry's next>``.
_PLACEHOLDER = re.compile(r'(?<!")<([^<>"]+)>(?!")')
_PLACEHOLDER_NAME = "__placeholder__"
#: A ``...`` that stands for arguments, between the call's commas.
_ELIDED_ARGUMENTS = re.compile(r"(?<=[(,])\s*\.\.\.\s*(?=[,)])")
_ELIDED_NAME = "__elided__"

#: Each short form, by file: a span that elides part of its call. The file
#: also gives a full call of the same tool.
SHORT_FORMS: dict[str, frozenset[str]] = {
    "docs/design/mcp_surface.md": frozenset(
        {
            'jobs(action="resume", job_id=..., resume_request_id=..., control_token=...,\ncase_ids=None, retry_failed=false, retry_cancelled=false, wait_s=0)',
            'jobs(action="runs", ..., run_fields=["native_statistics"])',
            'jobs(action="list", circuit=...)',
        }
    ),
    "src/ltspice_mcp/assets/guide/ltspice.md": frozenset(
        {
            'inspect(queries=[{"kind": "results", "job_id": ...}])',
            'inspect(queries=[{"kind": "symbol", "name": ...}])',
        }
    ),
    "src/ltspice_mcp/assets/guide/schematics.md": frozenset(
        {
            'edit_schematic(path=..., base="blank", ops=[...])',
            'inspect(queries=[{"kind": "components", "path": ...}])',
            'inspect(queries=[{"kind": "net", "path": ..., "at": ...}])',
            'inspect(queries=[{"kind": "open_in_ltspice", "path": ...}])',
            'inspect(queries=[{"kind": "symbol", "name": ..., "rotation": ...}])',
            'inspect(queries=[{"kind": "symbol", "name": ...}])',
            'jobs(action="place_beside_sheet",\njob_id=..., case_id=...)',
            'jobs(action="wait", job_id=..., wait_for="runs")',
            "plot_waveform(..., in_ltspice=true)",
            "plot_waveform(job_id=..., signals=[...], in_ltspice=true)",
        }
    ),
    "src/ltspice_mcp/assets/guide/tools.md": frozenset(
        {
            'analyze_results(sources=[{"job_id": …}], recipes=[…])',
            "edit_schematic(path=…, ops=[…])",
            'inspect(queries=[{"kind": "components", "path": ...}])',
            'inspect(queries=[{"kind": "hierarchy", "path": ..., "simulator": ...}])',
            'inspect(queries=[{"kind": "model", "mode": "search", "query": ...}])',
            'inspect(queries=[{"kind": "net", "path": ..., "at": ...}])',
            'inspect(queries=[{"kind": "results", "path": …, "view": …}])',
            'inspect(queries=[{"kind": "symbol", "name": ...}])',
            'jobs(action="cancel", job_id=...)',
            'jobs(action="place_beside_sheet", job_id=…, case_id=…)',
            'jobs(action="resume", job_id=..., resume_request_id="retry-1", control_token=...)',
            'jobs(action="resume", job_id=…, resume_request_id=…)',
            'jobs(action="status"\\|"wait"\\|"cancel"\\|"runs", job_id=…)',
            "plot_waveform(job_id=…, signals=[…], in_ltspice=true)",
            'run_experiments(circuits=[{"path": …}], variations=[…])',
            "verify_circuit(path=…, in_ltspice=true)",
        }
    ),
    "src/ltspice_mcp/assets/guide/variations.md": frozenset(
        {
            'inspect(queries=[{"kind": "hierarchy", "path": ..., "simulator": ...}])',
        }
    ),
}


class _ShortForm(Exception):
    """The span elides part of its call in a way no check can read."""


class _Elided:
    """Where a span elides a value, or holds a placeholder whose field
    cannot be typed: the value its field's validation may refuse."""


class _NotACall(Exception):
    """The span is not a call as written, and elides nothing."""


def _elides(text: str) -> bool:
    return "..." in text or "\u2026" in text


@dataclass(frozen=True)
class _Call:
    """The keyword arguments of a written call, and whether a ``...`` among
    them stands for arguments it does not name."""

    arguments: dict[str, Any]
    elides_arguments: bool = False

    @property
    def short(self) -> bool:
        return self.elides_arguments or _holds_elided(self.arguments)


def _holds_elided(value: Any) -> bool:
    if value is _Elided:
        return True
    if isinstance(value, dict):
        return any(_holds_elided(item) for item in value.values())
    if isinstance(value, list):
        return any(_holds_elided(item) for item in value)
    return False


def _keys(value: Any) -> Iterator[str]:
    """Every field name ``value`` holds, at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _elided_paths(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """The field path of each elided value in ``value``: a list's own path
    for an elided item."""
    if value is _Elided:
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _elided_paths(item, (*path, str(key)))
    elif isinstance(value, list):
        for item in value:
            yield from _elided_paths(item, path)


def _spans() -> Iterator[tuple[str, str, str, str]]:
    """``(file, span, tool, arguments)`` of every example call."""
    for path in DOCUMENTS:
        name = path.relative_to(ROOT).as_posix()
        for match in _SPAN.finditer(path.read_text(encoding="utf-8")):
            yield name, match.group(0).strip("`"), match.group(1), match.group(2)


def _literal(node: ast.expr) -> Any:
    """The JSON literal ``node`` spells, with each placeholder kept as the
    marker :func:`_typed` replaces."""
    if isinstance(node, ast.Constant):
        if node.value is Ellipsis:
            return _Elided
        return node.value
    if isinstance(node, ast.List):
        return [_literal(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        pairs = list(zip(node.keys, node.values, strict=True))
        return {
            _literal(key) if key is not None else _not_a_call(): _literal(value)
            for key, value in pairs
        }
    if isinstance(node, ast.Name):
        known = {"true": True, "false": False, "null": None, _PLACEHOLDER_NAME: _Placeholder}
        if node.id in known:
            return known[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _literal(node.operand)
        if isinstance(value, (int, float)):
            return -value
    raise _NotACall(ast.unparse(node))


class _Placeholder:
    """Where a span holds a placeholder."""


def _not_a_call() -> Any:
    raise _NotACall("a mapping spread into a dict")


def _arguments(text: str) -> _Call:
    """The keyword arguments of a call written as ``text``."""
    source = _PLACEHOLDER.sub(_PLACEHOLDER_NAME, text).replace("\u2026", "...")
    # A ``...`` among the arguments, which Python takes only before them,
    # stands for arguments the call does not name.
    source, elided = _ELIDED_ARGUMENTS.subn(f" {_ELIDED_NAME}=0", f"({source})")
    try:
        call = ast.parse(f"f{source}", mode="eval").body
    except SyntaxError as exc:
        if _elides(text):
            raise _ShortForm from exc
        raise _NotACall("not keyword arguments") from exc
    assert isinstance(call, ast.Call)
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        raise _NotACall("an argument without its name")
    return _Call(
        {
            str(keyword.arg): _literal(keyword.value)
            for keyword in call.keywords
            if keyword.arg != _ELIDED_NAME
        },
        bool(elided),
    )


_SAMPLES = {"string": "x", "integer": 1, "number": 1.0, "boolean": True, "array": [], "object": {}}


def _resolved(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """``schema`` with a ``$ref`` into ``root``'s definitions followed."""
    while "$ref" in schema:
        schema = root.get("$defs", {}).get(schema["$ref"].rpartition("/")[2], {})
    return schema


def _branch(schema: dict[str, Any], root: dict[str, Any], kind: str) -> dict[str, Any]:
    """The branch of ``schema`` that takes a JSON value of type ``kind``."""
    schema = _resolved(schema, root)
    for branch in schema.get("anyOf", ()):
        branch = _resolved(branch, root)
        if branch.get("type") == kind:
            return branch
    return schema


def _sample(schema: dict[str, Any], root: dict[str, Any]) -> Any:
    """A value of the type ``schema`` takes."""
    schema = _resolved(schema, root)
    kinds = schema.get("type")
    if isinstance(kinds, str) and kinds in _SAMPLES:
        return _SAMPLES[kinds]
    if isinstance(kinds, list):
        for kind in kinds:
            if kind in _SAMPLES:
                return _SAMPLES[kind]
    for branch in schema.get("anyOf", ()):
        if _resolved(branch, root).get("type") != "null":
            return _sample(branch, root)
    return _Elided


def _typed(value: Any, schema: dict[str, Any], root: dict[str, Any] | None = None) -> Any:
    """``value`` with each placeholder, at any depth, replaced by a value of
    its field's type in ``schema``, a JSON schema whose definitions are
    ``root``'s (``schema``'s own when not given)."""
    root = schema if root is None else root
    if isinstance(value, dict):
        fields = _branch(schema, root, "object").get("properties", {})
        return {
            key: (_sample(fields[key], root) if key in fields else item)
            if item is _Placeholder
            else (_typed(item, fields[key], root) if key in fields else item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        items = _branch(schema, root, "array").get("items", {})
        return [_typed(item, items, root) for item in value]
    return value


def _query_schema(kind: Any) -> dict[str, Any]:
    for model in QUERY_MODELS:
        if get_args(model.model_fields["kind"].annotation) == (kind,):
            return model.model_json_schema()
    return {}


def _within(names: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Whether an error at ``names`` lies at or under the field ``path``:
    ``path``'s names appear in ``names`` in order, with a union's tag or a
    list's index between them."""
    found = iter(names)
    return bool(path) and all(name in found for name in path)


def _refusals(exc: ValidationError, call: _Call, elided: set[tuple[str, ...]]) -> list[str]:
    """What ``exc`` refuses that the call does not elide."""
    refused: list[str] = []
    named = set(_keys(call.arguments))
    for error in exc.errors(include_url=False, include_input=False):
        names = tuple(part for part in error["loc"] if isinstance(part, str))
        # Arguments the call elides may be the ones a refusal that names no
        # field of the call asks for: a required field, or one of a pair.
        if call.elides_arguments and not named.intersection(names):
            continue
        if any(_within(names, path) for path in elided):
            continue
        refused.append(f"{'.'.join(map(str, error['loc']))}: {error['msg']}")
    return refused


def _validate(tool: str, call: _Call) -> list[str]:
    """What ``tool`` refuses in ``call``, as it validates a call."""
    model = _TOOLS[tool].input_model
    assert model is not None
    arguments = call.arguments
    if tool == "inspect":
        queries = arguments.get("queries")
        if isinstance(queries, list):
            arguments = {
                **arguments,
                "queries": [
                    _typed(query, _query_schema(query.get("kind")))
                    if isinstance(query, dict)
                    else query
                    for query in queries
                ],
            }
        try:
            validated = model.model_validate(arguments)
        except ValidationError as exc:
            return _refusals(exc, call, set(_elided_paths(arguments)))
        refused: list[str] = []
        for query in validated.queries:  # type: ignore[attr-defined]
            try:
                _validate_query(query)
            except ValidationError as exc:
                refused += _refusals(exc, call, set(_elided_paths(query)))
        return refused
    schema = model.model_json_schema()
    # A jobs action's fields are its branch's (``JobsInput.VARIANTS``).
    for variant in getattr(model, "VARIANTS", ()):
        if get_args(variant.model_fields["action"].annotation) == (arguments.get("action"),):
            schema = variant.model_json_schema()
    arguments = _typed(arguments, schema)
    try:
        model.model_validate(arguments)
    except ValidationError as exc:
        return _refusals(exc, call, set(_elided_paths(arguments)))
    return []


def _checked(tool: str, text: str) -> str | None:
    """``None`` when the call validates, else why it does not. A short form
    is held to what it names; one no check can read raises ``_ShortForm``."""
    try:
        call = _arguments(text)
    except _NotACall as exc:
        return f"not a call as written: {exc}"
    try:
        refused = _validate(tool, call)
    except Exception as exc:  # the refusal the server would send
        return f"{type(exc).__name__}: {str(exc)[:300]}"
    if refused:
        return "; ".join(refused)[:300]
    if call.short:
        raise _ShortForm
    return None


def test_the_spans_are_found():
    # A pattern that found nothing would pass every check below.
    found = {(name, tool) for name, _span, tool, _text in _spans()}
    assert ("src/ltspice_mcp/assets/guide/tools.md", "inspect") in found
    assert ("docs/design/mcp_surface.md", "jobs") in found


def test_every_documented_call_is_accepted_or_a_listed_short_form():
    refused: list[str] = []
    short: dict[str, set[str]] = {}
    full: set[tuple[str, str]] = set()
    for name, span, tool, text in _spans():
        try:
            why = _checked(tool, text)
        except _ShortForm:
            short.setdefault(name, set()).add(span)
            continue
        if why is None:
            full.add((name, tool))
        else:
            refused.append(f"{name}: {span}: {why}")
    assert not refused, "The server refuses these documented calls:\n" + "\n".join(refused)
    unlisted = {
        name: sorted(spans - SHORT_FORMS.get(name, frozenset()))
        for name, spans in short.items()
        if spans - SHORT_FORMS.get(name, frozenset())
    }
    assert not unlisted, f"Short forms not in SHORT_FORMS: {unlisted}"
    stale = {
        name: sorted(spans - short.get(name, set()))
        for name, spans in SHORT_FORMS.items()
        if spans - short.get(name, set())
    }
    assert not stale, f"SHORT_FORMS lists spans no file holds: {stale}"
    without_full = sorted(
        f"{name}: {span}"
        for name, spans in short.items()
        for span in spans
        if (name, span.partition("(")[0]) not in full
    )
    assert not without_full, (
        "A short form needs one full call of its tool in the same file:\n"
        + "\n".join(without_full)
    )


def _mcp_form(sentence: str) -> tuple[str, str]:
    """The tool and arguments of the MCP call a continuation sentence writes."""
    call = sentence.partition(" (Python: ")[0]
    tool, _, rest = call.partition("(")
    return tool, rest.removesuffix(")")


@pytest.mark.parametrize(
    "sentence",
    [
        page_call("cGFnZQ"),
        PAGE_CALL,
        call_to_continue("jobs", {"action": "runs", "job_id": "exp_a"}),
    ],
    ids=["page call", "page call with its placeholder", "jobs runs"],
)
def test_the_call_a_cut_reply_names_is_accepted(sentence: str):
    tool, text = _mcp_form(sentence)
    assert _checked(tool, text) is None


def test_a_refused_call_is_caught():
    # The check would pass every span if validation never ran.
    assert _checked("inspect", 'kind="guide"') is not None
    assert _checked("jobs", 'action="runs"') is not None
    # A bare name is a refused call, not a short form: it elides nothing.
    assert _checked("jobs", "status") is not None
    with pytest.raises(_ShortForm):
        _checked("jobs", 'action="status", job_id=...')


@pytest.mark.parametrize(
    "text",
    [
        'action="runs", job_id=..., cursor="c"',
        'action="runs", ..., run_fields=["native_statistics"], cursor="c"',
        'queries=[{"kind": "components", "path": ..., "cursor": "c"}]',
        'path=\u2026, ops=[\u2026], findings_cursor="c"',
    ],
    ids=["elided value", "elided arguments", "inspect query", "ellipsis character"],
)
def test_a_short_form_is_held_to_the_fields_it_names(text: str):
    # Only what a short form elides may fail: a field the tool does not take
    # is refused as in a full call.
    tool = {"action": "jobs", "queries": "inspect", "path=": "edit_schematic"}
    name = next(tool[key] for key in tool if text.startswith(key))
    why = _checked(name, text)
    assert why is not None
    assert "cursor" in why
