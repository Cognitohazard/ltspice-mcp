"""Whether a call written in text is one the server accepts.

A call is written as MCP keyword arguments whose values are JSON literals, as
``lib/continuation.mcp_call`` writes them. Each ``<placeholder>`` is replaced
by a value of its field's type, and the call is validated through the tool's
input model: ``inspect``'s queries one by one, as the tool validates them,
``jobs`` through its action's branch, and each recipe of ``analyze_results``
and of ``run_experiments``' ``analyze`` as the run validates it.

A call that elides part of itself (``...`` or ``\u2026``, or a placeholder whose
field cannot be typed) is a short form. It is validated too: every field it
names must be one the tool takes, and only what it elides may fail.

``tests/test_documented_calls.py`` holds the calls the documentation gives to
this check, and ``tests/reply_check.py`` the calls a reply names.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, get_args

from pydantic import ValidationError

import ltspice_mcp.tools  # noqa: F401  (registers every tool)
from ltspice_mcp.lib.recipes import validate_recipe
from ltspice_mcp.tools._base import registry
from ltspice_mcp.tools.inspect_tools import QUERY_MODELS, _validate_query

_TOOLS = {registered.definition.name: registered for registered in registry._registered}
#: A placeholder outside a string: ``<a cut entry's next>``.
_PLACEHOLDER = re.compile(r'(?<!")<([^<>"]+)>(?!")')
_PLACEHOLDER_NAME = "__placeholder__"
#: A ``...`` that stands for arguments, between the call's commas.
_ELIDED_ARGUMENTS = re.compile(r"(?<=[(,])\s*\.\.\.\s*(?=[,)])")
_ELIDED_NAME = "__elided__"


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
    """A value of the type ``schema`` takes: an enum's first member, or
    ``_Elided`` for a string held to a pattern, which no sample can be sure
    to match."""
    schema = _resolved(schema, root)
    if schema.get("enum"):
        return schema["enum"][0]
    if "pattern" in schema:
        return _Elided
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
        return [
            _sample(items, root) if item is _Placeholder else _typed(item, items, root)
            for item in value
        ]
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
    return _recipe_refusals(arguments)


def _holds_unknown(value: Any) -> bool:
    """Whether ``value`` holds an elided value or a placeholder no schema typed."""
    if value is _Elided or value is _Placeholder:
        return True
    if isinstance(value, dict):
        return any(_holds_unknown(item) for item in value.values())
    if isinstance(value, list):
        return any(_holds_unknown(item) for item in value)
    return False


def _recipe_refusals(arguments: dict[str, Any]) -> list[str]:
    """What the tool refuses in the recipes a call names, which its input
    model leaves to the run (``SkipValidation``): each is validated as the
    tool validates it (``recipes.validate_recipe``). A recipe that elides
    part of itself is held to nothing more."""
    analyze = arguments.get("analyze")
    lists = {
        "recipes": arguments.get("recipes"),
        "analyze.recipes": analyze.get("recipes") if isinstance(analyze, dict) else None,
    }
    refused: list[str] = []
    for where, recipes in lists.items():
        for index, recipe in enumerate(recipes if isinstance(recipes, list) else ()):
            if _holds_unknown(recipe):
                continue
            try:
                validate_recipe(recipe)
            except ValidationError as exc:
                refused += [
                    f"{where}[{index}].{'.'.join(map(str, error['loc']))}: {error['msg']}"
                    for error in exc.errors(include_url=False, include_input=False)
                ]
            except ValueError as exc:
                refused.append(f"{where}[{index}]: {exc}")
    return refused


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


#: Where a call a text names starts: a registered tool's name and ``(``, not
#: after a word character or a dot, so ``api.jobs(...)`` is not read.
_CALL_START = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(_TOOLS))) + r")\(")
_OPENS = {"(": ")", "[": "]", "{": "}"}


def _call_end(text: str, start: int) -> int | None:
    """The index of the ``)`` that closes the call whose ``(`` is at
    ``start``: brackets counted outside JSON strings and ``<placeholders>``,
    or None when the text ends first."""
    closing: list[str] = []
    index = start
    while index < len(text):
        char = text[index]
        if char == '"':
            index += 1
            while index < len(text) and text[index] != '"':
                index += 2 if text[index] == "\\" else 1
        elif char == "<" and (placeholder := _PLACEHOLDER.match(text, index)):
            index = placeholder.end() - 1
        elif char in _OPENS:
            closing.append(_OPENS[char])
        elif closing and char == closing[-1]:
            closing.pop()
            if not closing:
                return index
        index += 1
    return None


def _named(text: str) -> Iterator[tuple[int, str, str | None]]:
    """``(start, tool, arguments)`` of each span ``tool(...)`` in ``text``
    whose name is a registered tool; ``arguments`` is None when the call is
    not closed."""
    if "(" not in text:
        return
    for match in _CALL_START.finditer(text):
        end = _call_end(text, match.end() - 1)
        arguments = None if end is None else text[match.end() : end]
        yield match.start(), match.group(1), arguments


def calls_named(text: str) -> list[str]:
    """Each call ``text`` names, as written."""
    return [f"{tool}({arguments})" for _start, tool, arguments in _named(text)]


def calls_refused(text: str) -> list[str]:
    """Each call ``text`` names that the tool does not take, with why: a span
    ``tool(...)`` whose name is a registered tool. A short form passes when
    every field it names is one the tool takes."""
    refused: list[str] = []
    for start, tool, arguments in _named(text):
        if arguments is None:
            refused.append(f"{text[start:][:80]}: the call is not closed")
            continue
        try:
            why = _checked(tool, arguments)
        except _ShortForm:
            continue
        if why is not None:
            refused.append(f"{tool}({arguments}): {why}")
    return refused
