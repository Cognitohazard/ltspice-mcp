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
from pathlib import Path

import pytest

from ltspice_mcp.errors import ERROR_HINTS
from ltspice_mcp.lib.continuation import PAGE_CALL, call_to_continue, page_call
from ltspice_mcp.server import _ARGUMENT_HINT, GUIDE_REMINDER
from ltspice_mcp.tools import ADVERTISED_ORDER
from tests._source_scan import modules
from tests.call_check import _TOOLS, _checked, _ShortForm, calls_named, calls_refused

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

_SPAN = re.compile(r"`(" + "|".join(map(re.escape, sorted(_TOOLS))) + r")\(([^`]*)\)`")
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


def _spans() -> Iterator[tuple[str, str, str, str]]:
    """``(file, span, tool, arguments)`` of every example call."""
    for path in DOCUMENTS:
        name = path.relative_to(ROOT).as_posix()
        for match in _SPAN.finditer(path.read_text(encoding="utf-8")):
            yield name, match.group(0).strip("`"), match.group(1), match.group(2)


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


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        ("Read it with jobs(status) first.", ["jobs(status)"]),
        ("In Python: api.jobs(status).", []),
        ('Then inspect(queries=[{"kind": "symbol", "name": ...}]).', []),
        (PAGE_CALL, []),
        ('jobs(action="status", id="exp_1") reads it.', ['jobs(action="status", id="exp_1")']),
        (
            'Then jobs(action="wait", job_id="exp_1", timeout_s=30).',
            ['jobs(action="wait", job_id="exp_1", timeout_s=30)'],
        ),
        ('Then jobs(action="wait", job_id="exp_1", wait_s=30).', []),
    ],
    ids=[
        "shorthand",
        "python form",
        "short form",
        "page call",
        "a field jobs does not take",
        "a wait bounded by its old name",
        "a wait bounded by wait_s",
    ],
)
def test_the_calls_a_text_names_are_held_to_what_the_tool_takes(text: str, refused: list[str]):
    assert [why.partition("): ")[0] + ")" for why in calls_refused(text)] == refused


def test_a_placeholder_in_a_field_held_to_a_pattern_stands_for_its_value():
    """``simulator`` takes a selector held to a pattern, which no sample
    string matches: its placeholder is a value the call elides."""
    text = 'inspect(queries=[{"kind": "hierarchy", "path": <path>, "simulator": <simulator>}])'
    assert calls_refused(text) == []


def test_a_placeholder_in_a_list_stands_for_a_value_of_its_items():
    """A point given as two placeholders is two coordinates, not two
    strings."""
    text = 'inspect(queries=[{"kind": "net", "path": <sheet>, "at": [<x>, <y>]}])'
    assert calls_refused(text) == []


def _recovery_hints() -> Iterator[tuple[str, str]]:
    """Each recovery hint a failure can carry, by where it is kept: each
    entry of ``errors.ERROR_HINTS``, the argument hint as each tool's refusal
    gives it, and the read-the-guide reminder."""
    for error_type, hint in ERROR_HINTS.items():
        yield f"ERROR_HINTS[{error_type.__name__}]", hint
    for tool in _TOOLS:
        yield f"_ARGUMENT_HINT for {tool}", _ARGUMENT_HINT.format(tool=tool)
    yield "GUIDE_REMINDER", GUIDE_REMINDER


@pytest.mark.parametrize(("where", "hint"), list(_recovery_hints()), ids=lambda value: value)
def test_each_recovery_hint_names_calls_the_tools_take(where: str, hint: str):
    # Checked once each here, whether or not a test raises its failure.
    assert calls_refused(hint) == []


def test_the_recovery_hints_checked_are_every_one_a_failure_can_carry():
    """The test above checks every recovery hint, and the hints name calls:
    an empty or shrunken set would leave it passing, or skipped, while
    checking nothing."""
    checked = dict(_recovery_hints())
    assert ERROR_HINTS, "errors.ERROR_HINTS holds no hint"
    expected = {
        *(f"ERROR_HINTS[{error_type.__name__}]" for error_type in ERROR_HINTS),
        *(f"_ARGUMENT_HINT for {tool}" for tool in ADVERTISED_ORDER),
        "GUIDE_REMINDER",
    }
    assert len(ADVERTISED_ORDER) == 8
    assert expected <= checked.keys(), f"not checked: {sorted(expected - checked.keys())}"
    named = [call for hint in checked.values() for call in calls_named(hint)]
    assert named, "no recovery hint names a call, so none was held to its tool"
    assert any(
        calls_named(hint) for where, hint in checked.items() if where.startswith("ERROR_HINTS")
    ), "no hint of errors.ERROR_HINTS names a call"


#: A call written in prose, a field and its value with no call around them:
#: ``action:"status"`` or ``job_id:...``. A hint names a call in the form the
#: tool takes (``lib/continuation.mcp_call``).
_PROSE_CALL = re.compile(r'\b[a-z_]+:(?:"|\.\.\.)')


def _docstrings(tree: ast.AST) -> set[int]:
    """The ids of the docstring constants in ``tree``."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _prose_calls() -> Iterator[str]:
    for name, tree in modules().items():
        docstrings = _docstrings(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and _PROSE_CALL.search(node.value)
            ):
                yield f"src/ltspice_mcp/{name}:{node.lineno}: {node.value[:100]!r}"


def test_no_text_writes_a_call_in_prose():
    found = list(_prose_calls())
    assert not found, "Write these calls with lib/continuation.mcp_call:\n" + "\n".join(found)
