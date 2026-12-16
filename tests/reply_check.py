"""The reply check: every reply the suite produces is held to the design's rules.

A pytest plugin, registered by ``tests/conftest.py``. It holds the rules a
reply is checked against and the observers that run them.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import re
import sys
import typing
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import jsonschema
import pytest

from ltspice_mcp.errors import ENVELOPED_OPERATIONS, reply_error_code
from ltspice_mcp.tools._base import VALIDATION_WARNING_KINDS
from tests.call_check import calls_named, calls_refused

# ---------------------------------------------------------------------------
# Output-schema conformance hook
# ---------------------------------------------------------------------------

# How many frames above a response helper the hook searches for the handler.
_FRAME_WINDOW = 25


_CHECK_FINDING_KEYS = frozenset({"rule_id", "severity", "at", "subject"})
_SHEET_FINDING_KINDS = frozenset(VALIDATION_WARNING_KINDS)


def _is_check_finding(value: dict) -> bool:
    """A lint or check finding in the shared shape (``FINDING_SCHEMA``)."""
    return value.keys() >= _CHECK_FINDING_KEYS and isinstance(value["at"], dict)


def _is_sheet_finding(value: dict) -> bool:
    """A sheet finding as ``edit_schematic`` reports it (``VALIDATION_WARNINGS_SCHEMA``)."""
    return "message" in value and value.get("kind") in _SHEET_FINDING_KINDS


#: Check findings about a file as a whole, which the file alone places, with
#: the reason no line or part can.
FILE_LEVEL_RULES: dict[str, str] = {
    "path_denied": (
        "The file named by an argument was refused, so it was never read. A refused "
        "include is placed at its directive's line instead."
    ),
    "asc_export_unavailable": (
        "No LTspice here converts the sheet to a netlist, so the sheet as a whole is "
        "what a run refuses; no line of it was read."
    ),
}


def _placed(finding: dict) -> bool:
    """Whether a finding says where it is: a line, coordinates or a part reference."""
    if _is_check_finding(finding):
        at = finding["at"]
        evidence = finding.get("evidence")
        parts = (
            evidence.get("refs") or evidence.get("instances")
            if isinstance(evidence, dict)
            else None
        )
        if finding["rule_id"] in FILE_LEVEL_RULES and finding["subject"] in (
            at["file"],
            Path(at["file"]).name,
        ):
            return True
        return "line" in at or {"x", "y"} <= at.keys() or bool(parts)
    return (
        {"x", "y"} <= finding.keys()
        or bool(finding.get("points"))
        or {"from", "to"} <= finding.keys()
        or bool(finding.get("ref"))
        or bool(finding.get("refs"))
    )


def unplaced_findings(value: typing.Any, path: tuple = ()) -> Iterator[tuple[tuple, dict]]:
    """Every finding in a reply that says nowhere where it is, with its path.

    Design principle "A finding gives its place" (``docs/DESIGN.md``): a finding
    names the place, so the caller goes to it instead of searching the file.
    """
    if isinstance(value, dict):
        if (_is_check_finding(value) or _is_sheet_finding(value)) and not _placed(value):
            yield path, value
        items: typing.Iterable = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return
    for key, item in items:
        if isinstance(item, (dict, list)):
            yield from unplaced_findings(item, (*path, key))


def tool_modules() -> set[ModuleType]:
    """Every module of the ``ltspice_mcp.tools`` package."""
    import ltspice_mcp.tools as tools_pkg

    return {
        module
        for module in vars(tools_pkg).values()
        if isinstance(module, ModuleType) and module.__name__.startswith("ltspice_mcp.tools.")
    }


def declared_output_schemas() -> Iterator[tuple[ModuleType, Callable, dict]]:
    """Every handler in the tool modules that declares a ``structuredContent``
    contract (``@registry.tool`` or ``@declare_output_schema``), with its module
    and that schema. The one scan the reply checker and the schema walks use."""
    for module in tool_modules():
        for obj in vars(module).values():
            schema = getattr(obj, "__output_schema__", None)
            if schema is not None and callable(obj):
                yield module, obj, schema


#: Fields that continue a cut list from where it stopped.
CONTINUATIONS = frozenset({"next_cursor", "cursor", "next", "cut"})


def counts_what_was_left_out(name: str) -> bool:
    """Whether a field by this name counts the items a list left out:
    ``omitted``, ``*_omitted`` or ``*_truncated``. The reply checker below and
    the schema walk in ``tests/test_capped_lists_say_how_to_continue.py`` both
    read the names here, each on an integer field only."""
    return name == "omitted" or name.endswith(("_omitted", "_truncated"))


def cut_without_continuation(
    value: typing.Any, path: tuple = (), around: tuple[dict, ...] = ()
) -> Iterator[tuple]:
    """Every list a reply says it cut short that gives no way on: no cursor in
    it or around it within its reply item, and no hint, empty or absent,
    beside what says it was cut.

    A list says it was cut by a ``truncated: true`` flag, reported at the
    object that holds the flag, or by a count of what it left out above zero
    (an integer field :func:`counts_what_was_left_out` names), reported at the
    count.

    Design principle "Every check reports what's not covered" (``docs/DESIGN.md``): a list cut short says
    how to read the rest. ``tests/test_capped_lists_say_how_to_continue.py``
    holds the declared schemas to the same rule.
    """
    if isinstance(value, dict):
        cut = [
            (*path, key)
            for key, item in value.items()
            if counts_what_was_left_out(key)
            and isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0
        ]
        if value.get("truncated") is True:
            cut.insert(0, path)
        if cut and not (
            value.get("hint")
            or any(outer.get(key) for outer in (*around, value) for key in CONTINUATIONS)
        ):
            yield from cut
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                yield from cut_without_continuation(item, (*path, key), (*around, value))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                # A list's item is a reply item of its own.
                yield from cut_without_continuation(item, (*path, index), ())


#: What a hint holds when it names the page call (``continuation.page_call``).
NAMES_THE_PAGE_CALL = '{"kind": "page"'


def _sayings_within(value: typing.Any, key: str) -> Iterator[str]:
    """Every non-empty text under ``key`` in ``value``, at any depth: a
    ``hint``, or each of a ``warnings`` list."""
    if isinstance(value, dict):
        said = value.get(key)
        for text in said if isinstance(said, list) else [said]:
            if isinstance(text, str) and text:
                yield text
        items: typing.Iterable = value.values()
    elif isinstance(value, list):
        items = value
    else:
        return
    for item in items:
        yield from _sayings_within(item, key)


def _own_sayings(nodes: typing.Iterable[dict], key: str) -> Iterator[str]:
    """The non-empty texts under ``key`` of each of ``nodes`` itself."""
    for node in nodes:
        said = node.get(key)
        for text in said if isinstance(said, list) else [said]:
            if isinstance(text, str) and text:
                yield text


def cut_entries_without_a_way_on(
    value: typing.Any, path: tuple = (), around: tuple[dict, ...] = ()
) -> Iterator[tuple[tuple, str]]:
    """Every ``cut`` entry that leaves entries out after the ones it holds
    and gives no way to read them, or says where they are twice, with its
    path and what it lacks.

    An entry with a ``next`` is read on with the page call, so a hint must
    name that call. An entry without one has no page to read: it says where
    the rest is in its own ``rest`` (a series thinned to fit names the call
    that sends every point; a receipt with no job names its stored file), or
    its answer's ``stored_answer`` says why no copy was kept. A hint or a
    warning elsewhere does not stand in for either, and none repeats an
    entry's ``rest``. A hint may sit in the object that holds ``cut``,
    inside it, or around it.

    Design principle "Every check reports what's not covered" (``docs/DESIGN.md``):
    a list cut short says how to read the rest.
    """
    if isinstance(value, dict):
        cut = value.get("cut")
        if isinstance(cut, dict):
            # Around it, an object's own texts; inside it, every text.
            hints = [*_own_sayings(around, "hint"), *_sayings_within(value, "hint")]
            said = [*hints, *_own_sayings(around, "warnings"), *_sayings_within(value, "warnings")]
            not_kept = isinstance(value.get("stored_answer"), dict) and bool(
                value["stored_answer"].get("not_kept")
            )
            for pointer, entry in cut.items():
                if not isinstance(entry, dict):
                    continue
                rest = entry.get("rest")
                if isinstance(rest, str) and any(rest in text for text in said):
                    yield (*path, "cut", pointer), "its rest is said again in a hint or a warning"
                if entry.get("offset", 0) + entry.get("returned", 0) >= entry.get("total", 0):
                    continue
                if entry.get("next"):
                    if not any(NAMES_THE_PAGE_CALL in text for text in hints):
                        yield (*path, "cut", pointer), "no hint names the page call"
                elif not (rest or not_kept):
                    yield (
                        (*path, "cut", pointer),
                        "it has no next, no rest and no stored_answer.not_kept",
                    )
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                yield from cut_entries_without_a_way_on(item, (*path, key), (*around, value))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                yield from cut_entries_without_a_way_on(item, (*path, index), around)


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

#: The violations the running test's replies broke, each as its message. A
#: violation raises where the reply is built, and is also kept here, so a test
#: whose product code caught the raise still fails at its teardown.
_violations: list[str] = []


def _violation(message: str) -> typing.NoReturn:
    """Keep ``message`` for the running test and raise it."""
    _violations.append(message)
    raise AssertionError(message)


def take_violations() -> list[str]:
    """The violations the running test kept so far, which it then no longer
    fails for: what a test that breaks a reply on purpose reads."""
    taken = list(_violations)
    _violations.clear()
    return taken


@contextlib.contextmanager
def refused_reply(match: str) -> Iterator[None]:
    """Expect the block to raise a violation matching ``match``, and take it."""
    with pytest.raises(AssertionError, match=match):
        yield
    take_violations()


#: Whether the running test hands the server or the API a stand-in payload
#: on purpose (``@pytest.mark.reply_stand_in``): the exits do not check it.
_stand_in = False

#: How many replies each point checked, by ``(door, tool)``.
counted: collections.Counter[tuple[str, str]] = collections.Counter()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "reply_stand_in(what): the test hands the server or the Python API a stand-in "
        "payload on purpose, so the MCP and API exits do not check its replies; "
        "the reply each handler builds is still checked.",
    )


@pytest.fixture(autouse=True)
def _replies_held_to_the_rules(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail the test whose replies broke a rule, also when product code caught
    the raise (``server._invoke`` turns any exception into an
    ``internal_error`` result)."""
    global _stand_in
    if _violations:
        # Kept outside any test (a fixture of wider scope): the first test
        # after it fails, naming them, rather than losing them.
        left = take_violations()
        pytest.fail(
            "A reply built before this test broke the reply rules:\n" + "\n".join(left),
            pytrace=False,
        )
    # Only a decorator on the test function itself, the form
    # tests/test_test_hygiene.py holds to its list.
    _stand_in = any(
        mark.name == "reply_stand_in" for mark in getattr(request.function, "pytestmark", ())
    )
    yield
    _stand_in = False
    if _violations:
        broken = take_violations()
        pytest.fail(
            "A reply broke the reply rules, and the raise was caught on its way:\n"
            + "\n".join(broken),
            pytrace=False,
        )


def _dotted(path: tuple) -> str:
    return ".".join(str(part) for part in path) or "<root>"


@functools.cache
def _contracts() -> dict:
    """Code object -> (handler name, compiled validator), for every handler
    that declares an output schema.

    The contract belongs to the handler, not to its registration: both
    @registry.tool and @declare_output_schema stamp __output_schema__ on the
    module-visible handler, so ONE scan over the tool modules finds every
    contract, registered tool or internal adapter alike, and a delegated
    emission validates against the ADAPTER's contract instead of falling
    through to the delegating tool's outer envelope. Keyed by code object
    (the frame that emits; __wrapped__ unwraps the registry's validation
    wrapper), so two same-named handlers in different modules cannot share a
    validator.
    """
    contracts: dict = {}
    for _, handler, schema in declared_output_schemas():
        code = getattr(handler, "__wrapped__", handler).__code__
        if code not in contracts:
            contracts[code] = (handler.__name__, jsonschema.Draft202012Validator(schema))
    return contracts


@functools.cache
def _tool_of_code() -> dict:
    """The registered tools, by the code object of the handler each wraps."""
    from ltspice_mcp.tools._base import registry

    return {
        getattr(rt.handler, "__wrapped__", rt.handler).__code__: rt.definition.name
        for rt in registry._registered
    }


def _replying_tool(frame) -> str | None:
    """The outermost registered tool on the stack: the one whose reply this is."""
    tool_of_code = _tool_of_code()
    tool = None
    while frame is not None:
        tool = tool_of_code.get(frame.f_code, tool)
        frame = frame.f_back
    return tool


def _stacked_contract(frame) -> tuple[str, typing.Any] | None:
    """The nearest declared contract within ``_FRAME_WINDOW`` frames up."""
    contracts = _contracts()
    for _ in range(_FRAME_WINDOW):
        if frame is None:
            return None
        contract = contracts.get(frame.f_code)
        if contract is not None:
            return contract
        frame = frame.f_back
    return None


#: What ``tools/_base.sanitize_payload`` says in a reply's warnings when it
#: wrote a null for a number that is not finite.
_NONFINITE_NOTE = "were replaced with null; the underlying samples are not finite."


def _at(value: typing.Any, path: tuple) -> typing.Any:
    for part in path:
        value = value[part]
    return value


def _hold_to_reply_rule(tool: str | None, sc) -> None:
    """No field that says nothing, unless the tool keeps it (``ALWAYS_PRESENT``)
    or it is a null written for a number that is not finite, which
    ``sanitize_payload`` says in ``warnings``: read from the reply itself, so
    every point reads it alike."""
    from ltspice_mcp.lib.reply_fields import silent_fields
    from ltspice_mcp.tools._base import ALL_KEPT, ALWAYS_PRESENT

    kept = ALL_KEPT if tool is None else ALWAYS_PRESENT[tool]
    silent = list(silent_fields(sc, kept))
    if silent and any(_NONFINITE_NOTE in text for text in _sayings_within(sc, "warnings")):
        silent = [at for at in silent if _at(sc, at) is not None]
    if silent:
        named = ", ".join(_dotted(at) for at in silent[:5])
        _violation(
            f"{tool or 'a reply'}: structuredContent carries fields that say nothing "
            f"({named}{' and more' if len(silent) > 5 else ''}). Leave them out, or "
            "keep one on the tool's ALWAYS_PRESENT list with the reason."
        )


def _hold_hint_to_a_step(tool: str | None, sc) -> None:
    """A ``hint`` says a step: a reply with none to say leaves it out rather
    than sending the empty string."""
    if isinstance(sc, dict) and sc.get("hint") == "":
        _violation(
            f"{tool or 'a reply'}: structuredContent carries an empty hint. Leave "
            "the hint out when there is no step to say."
        )


def _hold_findings_to_a_place(tool: str | None, sc) -> None:
    unplaced = next(unplaced_findings(sc), None)
    if unplaced is not None:
        path, finding = unplaced
        _violation(
            f"{tool or 'a reply'}: the finding at {_dotted(path)} says nowhere "
            f"where it is ({finding}). Give it a line, coordinates or a part reference."
        )


def _hold_cut_lists_to_a_way_on(tool: str | None, sc) -> None:
    stranded = next(cut_without_continuation(sc), None)
    if stranded is not None:
        _violation(
            f"{tool or 'a reply'}: {_dotted(stranded)} says a list was cut "
            "short and the reply gives no way to read the rest: a cut entry or a cursor "
            "in its reply item, or a hint beside the flag or the count."
        )
    found = next(cut_entries_without_a_way_on(sc), None)
    if found is not None:
        where, why = found
        _violation(
            f"{tool or 'a reply'}: the cut entry {_dotted(where)}: {why}. An entry that "
            "leaves entries out needs its next, with a hint that names the page call; or "
            "its rest, said nowhere else; or a stored_answer saying why no copy was kept."
        )


_page_validators: dict = {}  # tool -> compiled validator of its pages


def _hold_pages_to_their_tools(sc) -> None:
    """A page the page call read sits under its entry's ``reply``, in the
    output schema of the tool whose reply it is: held to that schema."""
    from ltspice_mcp.tools import _base as base_mod

    results = sc.get("results") if isinstance(sc, dict) else None
    for entry in results if isinstance(results, list) else ():
        if not (isinstance(entry, dict) and entry.get("kind") == "page" and "reply" in entry):
            continue
        tool = entry["tool"]
        validator = _page_validators.get(tool)
        if validator is None:
            validator = _page_validators[tool] = jsonschema.Draft202012Validator(
                base_mod.page_schema_of(tool)
            )
        errors = list(validator.iter_errors(entry["reply"]))
        if errors:
            _violation(
                f"{tool}: a page under inspect results[{entry.get('index')}].reply "
                "violates its output schema: " + "; ".join(e.message[:300] for e in errors[:3])
            )


def _hold_to_contract(contract: tuple[str, typing.Any] | None, sc) -> None:
    if contract is None:
        return
    name, validator = contract
    errors = list(validator.iter_errors(sc))
    if errors:
        _violation(
            f"{name}: structuredContent violates its declared output_schema: "
            + "; ".join(e.message for e in errors[:3])
        )


#: The fields of a ``run_code`` reply that hold what the snippet produced:
#: its text is the snippet's, not the server's. So is the error a module of
#: the user's raised (``modules_not_reread[].error``).
_SNIPPET_TEXT = frozenset(
    {("stdout",), ("stderr",), ("result",), ("error", "message"), ("error", "traceback_tail")}
)


def _strings(value: typing.Any, path: tuple = ()) -> Iterator[tuple[tuple, str]]:
    """Every string in ``value``, with its path."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, (*path, key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _strings(item, (*path, index))


def hold_calls_to_their_tools(tool: str | None, texts: typing.Iterable[tuple[tuple, str]]) -> None:
    """Every call a text names is one its tool takes."""
    for path, text in texts:
        if tool == "run_code" and (
            path in _SNIPPET_TEXT
            or (path[:1] == ("modules_not_reread",) and path[-1:] == ("error",))
        ):
            continue
        refused = calls_refused(text)
        if refused:
            _violation(
                f"{tool or 'a reply'}: the text at {_dotted(path)} names a call its tool "
                "does not take: " + "; ".join(refused)
            )


def carried_codes(value: typing.Any, path: tuple = ()) -> Iterator[tuple[tuple, str, list[str]]]:
    """Every code a reply carries, with its path and its record's own texts.

    A code is carried by an error (``error.code``, or ``code`` beside a raised
    failure's ``error`` text), by an item of ``failures`` or ``observations``,
    and by a finding (its ``rule_id``, or a sheet finding's ``kind``). Its
    texts are the strings of the record that holds it; a raised failure's
    ``hint`` is its error family's (``errors.error_hint``), so it is not one.
    """
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from carried_codes(item, (*path, index))
        return
    if not isinstance(value, dict):
        return
    if isinstance(value.get("error"), str) and isinstance(value.get("code"), str):
        yield path, value["code"], [value["error"]]
        return
    error = value.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        yield (*path, "error"), error["code"], [text for _, text in _strings(error)]
    for key in ("failures", "observations"):
        items = value.get(key)
        if isinstance(items, list):
            for index, item in enumerate(items):
                if isinstance(item, dict) and isinstance(item.get("code"), str):
                    texts = [text for _, text in _strings(item)]
                    yield (*path, key, index), item["code"], texts
    if _is_check_finding(value):
        yield path, value["rule_id"], [text for _, text in _strings(value)]
        return
    if _is_sheet_finding(value):
        yield path, value["kind"], [text for _, text in _strings(value)]
        return
    for key, item in value.items():
        if key not in ("failures", "observations", "error"):
            yield from carried_codes(item, (*path, key))


#: Codes tests write into a stored record to weigh a reply or to count its
#: notes; no source of the package writes them.
_STAND_IN_CODE = re.compile(r"note_\d+|text-\d{6}-padding-to-weigh-something")

_TICKED = re.compile(r"`([^`]+)`")


@functools.cache
def _arguments_of(tool: str | None) -> frozenset[str]:
    """Every argument ``tool`` takes, by name, at any depth of its input: a
    recipe's fields too, which its schema leaves to ``lib/recipes``."""
    from ltspice_mcp.lib.recipes import RECIPE_MODELS
    from ltspice_mcp.tools import get_tools

    registered = get_tools()[1].get(tool) if tool is not None else None
    if registered is None:
        return frozenset()
    names = _keys_named(registered.definition.input_schema, "properties")
    if "recipes" in names:
        names = names.union(*(model.model_fields for model in RECIPE_MODELS))
    return frozenset(names)


def _keys_named(value: typing.Any, under: str | None = None) -> set[str]:
    """The keys of every mapping in ``value``, or, with ``under``, the keys
    of every mapping held under that key."""
    names: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if under is None:
                names.add(key)
            elif key == under and isinstance(item, dict):
                names.update(item)
            names |= _keys_named(item, under)
    elif isinstance(value, list):
        for item in value:
            names |= _keys_named(item, under)
    return names


@functools.cache
def _arguments_of_the_api() -> frozenset[str]:
    """Every argument an operation of the Python API takes, by name."""
    from ltspice_mcp.api._reference import op_names

    return frozenset().union(*(_arguments_of(operation) for operation in op_names()))


def names_a_way(
    texts: typing.Iterable[str],
    tool: str | None,
    reply: typing.Any,
    arguments: frozenset[str] | None = None,
) -> bool:
    """Whether a text writes a call its tool takes, or names in backticks an
    argument (of ``tool``, or ``arguments`` when given) or a field of the
    same ``reply``."""
    names = (_arguments_of(tool) if arguments is None else arguments) | _keys_named(reply)
    for text in texts:
        if calls_named(text) and not calls_refused(text):
            return True
        for ticked in _TICKED.findall(text):
            if any(part in names for part in re.split(r"[.\[\]=\s]+", ticked) if part):
                return True
    return False


def _hold_codes_to_their_way_on(tool: str | None, reply: typing.Any) -> None:
    """Every code a reply carries is in ``pointers.WAY_ON``, and a code whose
    own text names its way does: ``tests/test_pointers_ways_on.py`` lists
    those that wait for their remedy."""
    from ltspice_mcp.lib.lint_rules import lint_rule_of
    from ltspice_mcp.lib.pointers import WAY_ON, Way, way_on
    from tests.test_pointers_ways_on import WAITS_FOR_REMEDY

    for path, code, texts in carried_codes(reply):
        if _STAND_IN_CODE.fullmatch(code):
            continue
        found = way_on(code)
        if found is None:
            _violation(
                f"{tool or 'a reply'}: {_dotted(path)} carries code {code!r}, which "
                "pointers.WAY_ON does not classify."
            )
        key = code if code in WAY_ON else lint_rule_of(code)
        # A run_code error's code is the one of the Python API call that raised
        # inside the snippet: its way on names an argument of that call.
        arguments = _arguments_of_the_api() if tool == "run_code" and path == ("error",) else None
        if (
            found[0] is Way.OWN_MESSAGE
            and key not in WAITS_FOR_REMEDY
            and not names_a_way(texts, tool, reply, arguments)
        ):
            _violation(
                f"{tool or 'a reply'}: {_dotted(path)} carries code {code!r}, whose "
                "text should name its way on (a call, or in backticks an argument "
                "of the tool or a field of the reply), and does not."
            )


def check_reply(
    tool: str | None,
    reply: typing.Any,
    *,
    contract: tuple[str, typing.Any] | None = None,
) -> None:
    """Hold one reply to the reply rules, raising at the first violation and
    keeping it for the running test.

    ``tool`` is the tool whose reply it is (None when no registered tool is on
    the stack), and ``contract`` the output schema it is held to, as
    ``(name, validator)``.
    """
    _hold_to_reply_rule(tool, reply)
    _hold_findings_to_a_place(tool, reply)
    _hold_cut_lists_to_a_way_on(tool, reply)
    # After the cut lists: a cut list whose hint is empty is refused for the
    # missing way on, the more specific fault.
    _hold_hint_to_a_step(tool, reply)
    _hold_pages_to_their_tools(reply)
    hold_calls_to_their_tools(tool, _strings(reply))
    _hold_codes_to_their_way_on(tool, reply)
    _hold_to_contract(contract, reply)


# ---------------------------------------------------------------------------
# Every reply a handler builds
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _enforce_output_schema_conformance():
    """Validate every structuredContent emitted during the suite against the
    emitting tool's declared output_schema.

    Motivating bug: check_job's batch branch emitted ``"error": null``
    against a schema typing error as a non-nullable string — every
    schema-validating MCP client (including the official python SDK) raised
    on every batch-job poll, and no test caught it because handler tests
    read structuredContent as a plain dict. This hook turns every existing
    handler test into a conformance test: the emitting handler is identified
    by walking the call stack for the nearest frame of a handler that declares
    an output schema (``@registry.tool`` or ``@declare_output_schema``), and
    that schema is enforced at the moment of emission.

    The walk looks at most ``_FRAME_WINDOW`` frames above the response
    helper. An emission with no schema-declaring frame inside that window is
    not validated and not reported: a response built outside any declared
    handler, or one nested deeper than the window, passes unchecked.

    The same hook holds every emission to the reply-field rule
    (``lib/reply_fields.py``): a reply that carries an empty list, an empty
    object, a null, a false flag or an implied sub-answer fails, unless the
    field is on the replying tool's ``ALWAYS_PRESENT`` list or the null stands
    for a number that is not finite (``sanitize_payload`` writes those and says
    so in ``warnings``). The replying tool is found on the call stack, apart
    from the one the reply builder was told, so a reply built under the wrong
    tool's list fails too. That keeps every new field under the rule.
    """
    from ltspice_mcp.tools import _base as base_mod

    original_format = base_mod.format_response

    def checked_format_response(data):
        result = original_format(data)
        sc = result.structured_content
        if sc is not None:
            # 0=this wrapper, 1=its caller.
            frame = sys._getframe(1)
            tool = _replying_tool(frame)
            counted["emission", tool or "unattributed"] += 1
            check_reply(
                tool,
                sc,
                contract=_stacked_contract(frame),
            )
        return result

    # Handlers bind these helpers at import time (``from _base import
    # format_response``), so patch the binding in every tool module, not just
    # the defining module. The module set is the same package-derived set the
    # contract scan used — deriving it from REGISTERED handlers would silently
    # drop a module whose handlers declare a contract with
    # @declare_output_schema but register no tool, or that only builds
    # responses for a handler elsewhere, leaving its emissions unvalidated.
    #
    # Known limitation: only a binding literally named format_response is
    # patched — an aliased import (``from _base import format_response as
    # fr``) or a module-local wrapper would escape the check.
    # tests/test_conformance_hook_armed.py proves the patch chain is live for
    # the canonical binding; it cannot prove no alias exists. Keep the
    # canonical name when adding tool modules.
    import ltspice_mcp.tools as tools_pkg

    name = "format_response"
    patched = [
        mod
        for mod in tool_modules() | {base_mod, tools_pkg}
        if getattr(mod, name, None) is original_format
    ]
    for mod in patched:
        setattr(mod, name, checked_format_response)
    yield
    for mod in patched:
        setattr(mod, name, original_format)


# ---------------------------------------------------------------------------
# What the Python API returns or raises
# ---------------------------------------------------------------------------


@functools.cache
def registered_contract(tool: str) -> tuple[str, typing.Any]:
    """The registered output schema of ``tool``, compiled."""
    from ltspice_mcp.tools import get_tools

    schema = get_tools()[1][tool].definition.output_schema
    assert schema is not None, f"{tool} declares no output schema"
    return tool, jsonschema.Draft202012Validator(schema)


def hold_refusal_to_its_code(tool: str, refused: bool, code: str | None, *, door: str) -> None:
    """A reply of the six operations is a refusal (``isError`` at the tool
    call, a raised ``ApiCallError`` in the Python API) when, and only when, it
    carries an error code: the call-level code of the reply
    (``errors.reply_error_code``), or the code of the raised exception."""
    if tool not in ENVELOPED_OPERATIONS:
        return
    if refused != (code is not None):
        _violation(
            f"{tool} ({door}): "
            + (
                "refused with no error code"
                if refused
                else f"answered with the error code {code!r}"
            )
        )


def _check_api_reply(tool: str, reply: typing.Any, *, door: str = "api") -> None:
    """Hold one result or error payload of the Python API to the rules, as
    the plain JSON a script reads (a ``SentResult`` answers a field it left
    out with a value, which would be read as there). A result that is not a
    mapping is held to the operation's schema alone, which refuses it where
    the schema declares an object."""
    if _stand_in:
        return
    counted[door, tool] += 1
    if not isinstance(reply, dict):
        _hold_to_contract(registered_contract(tool), reply)
        return
    # A refusal the server raised is the shape a tool call sends for it.
    raised = isinstance(reply.get("error"), str)
    check_reply(
        tool,
        copy.deepcopy(reply),
        contract=_tool_error_contract() if raised else registered_contract(tool),
    )


@pytest.fixture(scope="session", autouse=True)
def _check_the_api_exit() -> Iterator[None]:
    """Check every result a catalogued operation returns (a ``raw_page=True``
    page among them), every ``ApiCallError`` payload it raises, and the
    result ``wait`` returns, which it sets ``timed_out`` on after its jobs
    result was built."""
    from ltspice_mcp.api._exceptions import ApiCallError
    from ltspice_mcp.api._methods import ApiMethodsMixin, _CataloguedMethod

    original_run = _CataloguedMethod._run
    original_wait = ApiMethodsMixin.wait

    @functools.wraps(original_run)
    def checked_run(self, as_sent, args, kwargs):
        try:
            result = original_run(self, as_sent, args, kwargs)
        except ApiCallError as exc:
            _check_api_reply(self.__name__, exc.payload)
            if not _stand_in:
                hold_refusal_to_its_code(self.__name__, True, exc.code, door="api")
                said = [str(exc), *getattr(exc, "__notes__", ())]
                hold_calls_to_their_tools(
                    self.__name__,
                    (
                        (("message",) if i == 0 else ("notes", i - 1), text)
                        for i, text in enumerate(said)
                    ),
                )
            raise
        _check_api_reply(self.__name__, result)
        if not _stand_in:
            hold_refusal_to_its_code(self.__name__, False, reply_error_code(result), door="api")
        return result

    @functools.wraps(original_wait)
    def checked_wait(self, *args, **kwargs):
        result = original_wait(self, *args, **kwargs)
        _check_api_reply("jobs", result, door="api.wait")
        return result

    _CataloguedMethod._run = checked_run
    ApiMethodsMixin.wait = checked_wait  # type: ignore[method-assign]
    yield
    _CataloguedMethod._run = original_run
    ApiMethodsMixin.wait = original_wait  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# What an MCP call answers
# ---------------------------------------------------------------------------


@functools.cache
def _tool_error_contract() -> tuple[str, typing.Any]:
    from ltspice_mcp.server import TOOL_ERROR_SCHEMA

    return "a failure the server raised", jsonschema.Draft202012Validator(TOOL_ERROR_SCHEMA)


def canonical_tool(name: str) -> str:
    """The registered name of the tool served under ``name``."""
    from ltspice_mcp.tools import get_tools

    return get_tools()[1][name].definition.name


def _hold_text_to_the_data(tool: str, result: typing.Any) -> None:
    """The last content block is the reply's one text block, and its text is
    ``structuredContent`` serialized as ``server._with_serialized_text``
    writes it."""
    from mcp import types
    from pydantic_core import to_json

    texts = [index for index, block in enumerate(result.content) if block.type == "text"]
    if texts != [len(result.content) - 1]:
        _violation(
            f"{tool}: the reply's text block is not its one last content block "
            f"(text blocks at {texts} of {len(result.content)})."
        )
    block = result.content[-1]
    assert isinstance(block, types.TextContent)
    if block.text != to_json(result.structured_content, fallback=str).decode():
        _violation(f"{tool}: the reply's text block is not its structuredContent serialized.")


def check_mcp_reply(name: str, result: typing.Any, *, door: str) -> None:
    """Hold one ``CallToolResult`` of the tool served as ``name`` to the rules:
    a failure the server raised to ``TOOL_ERROR_SCHEMA``, any other reply to
    the tool's registered output schema, and its text block to its data."""
    tool = canonical_tool(name)
    counted[door, tool] += 1
    sc = result.structured_content
    if sc is None:
        _violation(f"{tool}: the reply carries no structuredContent, and the tool declares one.")
    raised = bool(result.is_error) and isinstance(sc.get("error"), str)
    check_reply(
        tool,
        sc,
        contract=_tool_error_contract() if raised else registered_contract(tool),
    )
    _hold_text_to_the_data(tool, result)
    hold_refusal_to_its_code(tool, bool(result.is_error), reply_error_code(sc), door=door)


@pytest.fixture(scope="session", autouse=True)
def _check_the_mcp_exit() -> Iterator[None]:
    """Check every result ``server.call_tool`` answers, after the guide
    reminder and the text block are added: a success, an enveloped failure,
    or a failure the server raised and turned into a result."""
    from ltspice_mcp import server

    original = server._answer_tool_call

    @functools.wraps(original)
    async def checked(ctx, params):
        result = await original(ctx, params)
        if not _stand_in:
            check_mcp_reply(params.name, result, door="mcp")
        return result

    server._answer_tool_call = checked
    yield
    server._answer_tool_call = original
