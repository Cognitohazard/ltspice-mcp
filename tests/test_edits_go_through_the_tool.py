"""Every edit the suite makes to a sheet goes through ``edit_schematic``.

``tests/sheet_edit_record.py`` holds each ``edit_schematic`` call the suite
makes to a record, so a change to how an edit is applied shows as a call that
answers differently. An op applied past the tool, by ``apply_op_inplace`` or
``run_op_batch``, is an edit the record never sees. The uses of either name
left in the suite are listed here with why each stays; the list may only
shrink.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests._source_scan import parsed, scopes

TESTS = Path(__file__).resolve().parent

#: The functions that apply an op to an editor.
_APPLIERS = frozenset({"apply_op_inplace", "run_op_batch"})

#: Each scope of the suite that names an applier, with why it stays.
ALLOWED: dict[str, str] = {
    "_asc_ops.py:run_ops": (
        "wraps the tool's own run_op_batch for the length of one edit_schematic call, to "
        "hand back the runner's entries and editor, which the reply pages away; it "
        "applies nothing itself"
    ),
    "_proposal_record.py:Driver._refusal": (
        "puts several hundred label and move proposals to each sheet of the suite and "
        "takes each back in memory; through the tool each would be a file write and an "
        "entry of the record"
    ),
    "test_edit_schematic.py:test_blank_build_parity_with_the_shared_op_runner": (
        "the runner applied past the tool is the control the tool's sheet is compared with"
    ),
    "test_post_op_warnings.py:TestAbortedTransaction"
    ".test_uncaught_exception_invalidates_the_cache_and_preserves_the_file": (
        "injects a failure into the applier the tool calls; the edit goes through the tool"
    ),
}


def _uses() -> set[str]:
    """Each ``file:scope`` of the suite whose own body names an applier, by
    itself or by an alias an import gives it."""
    found: set[str] = set()
    for path in sorted(TESTS.rglob("*.py")):
        tree = parsed(path)
        names = set(_APPLIERS)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names |= {
                    alias.asname
                    for alias in node.names
                    if alias.name in _APPLIERS and alias.asname
                }
        for scope, nodes in scopes(tree):
            if any(_named(node) & names for node in nodes):
                found.add(f"{path.relative_to(TESTS).as_posix()}:{scope}")
    return found


#: Calls that reach an attribute by a name given as text.
_BY_TEXT = frozenset({"getattr", "setattr", "delattr", "hasattr"})


def _named(node: ast.AST) -> set[str]:
    """The names ``node`` reaches: a name or attribute, or the text naming an
    attribute in ``getattr``/``setattr`` (``monkeypatch.setattr`` included,
    with a dotted target)."""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.Call):
        func = node.func
        called = (
            func.id
            if isinstance(func, ast.Name)
            else func.attr
            if isinstance(func, ast.Attribute)
            else ""
        )
        if called in _BY_TEXT:
            return {
                arg.value.rsplit(".", 1)[-1]
                for arg in node.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            }
    return set()


def test_the_scan_sees_an_applier_reached_by_text():
    for source in (
        'getattr(module, "run_op_batch")',
        'monkeypatch.setattr(module, "apply_op_inplace", fake)',
        'monkeypatch.setattr("ltspice_mcp.lib.schematic_ops.apply_op_inplace", fake)',
        "module.run_op_batch",
        "run_op_batch",
    ):
        nodes = ast.walk(ast.parse(source))
        assert any(_named(node) & _APPLIERS for node in nodes), source


def test_an_op_is_applied_past_the_tool_only_where_the_list_says_why():
    uses = _uses()
    assert uses - ALLOWED.keys() == set(), (
        "apply the ops through edit_schematic (tests/_asc_ops.py), so the sheet edit "
        "record holds the call"
    )
    assert ALLOWED.keys() - uses == set(), "no longer names an applier: take it off the list"
