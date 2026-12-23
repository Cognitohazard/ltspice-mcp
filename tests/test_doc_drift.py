"""Drift tests that keep docs + error messages honest about tool names.

Two classes of rot we guard against here:

1. The tool count listed in README.md / CLAUDE.md falls out of sync
   with the actual registry when someone adds or removes a tool.
2. Tool names hardcoded in docs and error strings ("Use foo to …") drift
   when a tool is removed or renamed, leaving users chasing ghosts.

These tests are cheap and run on every CI pass.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import ClassVar

import pytest

import ltspice_mcp.tools  # noqa: F401  (imports trigger every registration)
from ltspice_mcp.tools._base import registry
from tests.conftest import DEAD_TOOL_NAMES, registered_tool_names, removed_tool_names

ROOT = Path(__file__).resolve().parents[1]


# The docs that state this server's tool count, and the counts each may state
# that are NOT about this server, with the reason. Any other "N tools" in these
# files is a stale count.
_DOC_COUNT_FILES: dict[str, dict[int, str]] = {
    "README.md": {},
    "CLAUDE.md": {},
    "docs/DESIGN.md": {},
    # The alias packages' PyPI pages, published from these files on each release.
    "packaging/aliases/circuit-mcp/README.md": {},
    "packaging/aliases/ngspice-mcp/README.md": {},
}

_TOOL_COUNT = re.compile(r"\b(\d+)\s+(?:registered\s+)?tools\b")


class TestToolCountInDocs:
    @pytest.mark.parametrize("rel", sorted(_DOC_COUNT_FILES))
    def test_doc_count_matches_registry(self, rel: str) -> None:
        n = len(registry.get_tools()[0])
        text = (ROOT / rel).read_text(encoding="utf-8")
        counts = [int(match.group(1)) for match in _TOOL_COUNT.finditer(text)]
        assert n in counts, f"{rel} never states the registered tool count ({n} tools)"
        stale = sorted({count for count in counts if count != n} - set(_DOC_COUNT_FILES[rel]))
        assert not stale, (
            f"{rel} states a tool count of {stale}, but {n} tools are registered — "
            "update every place the count appears"
        )


DOC_PATHS = (
    "README.md",
    # The guide's core and every topic section, found rather than listed, so a
    # section added later is gated without an edit here.
    *sorted(
        str(path.relative_to(ROOT).as_posix())
        for path in (ROOT / "src" / "ltspice_mcp" / "assets" / "guide").glob("*.md")
    ),
    "docs/DESIGN.md",
    *sorted(
        str(path.relative_to(ROOT).as_posix()) for path in (ROOT / "skills").glob("*/SKILL.md")
    ),
)

# The removed tool names with no live meaning (see conftest.removed_tool_names):
# docs may not reference these in backticked tool position.
REMOVED_TOOL_NAMES = tuple(sorted(removed_tool_names()))


class TestStaleToolNamesInDocs:
    def test_no_prefixed_tool_names_in_docs(self) -> None:
        """Tools were renamed from `ltspice_<name>` to bare `<name>`; no doc
        may still use the prefixed form of any registered tool."""
        registered = registered_tool_names()
        failures: list[str] = []
        for rel in DOC_PATHS:
            text = (ROOT / rel).read_text(encoding="utf-8")
            stale = sorted(f"ltspice_{name}" for name in registered if f"ltspice_{name}" in text)
            if stale:
                failures.append(f"  {rel}: {stale}")
        assert not failures, (
            "Docs reference tools by their old ltspice_-prefixed names:\n"
            + "\n".join(failures)
            + "\nUse the bare registered names instead."
        )

    def test_no_removed_tool_references_in_docs(self) -> None:
        """No doc may reference a removed tool as a tool.

        Only backticked forms — `name` or `name(...)` — count as tool
        references; the bare words ("measurements" in prose) are fine.
        The old `ltspice_`-prefixed form counts too — the prefix check
        above only covers currently-registered names, so a removed tool's
        prefixed form would otherwise slip through both guards. Dead names
        that survive as live-surface vocabulary (edit_schematic ops,
        analyze_results metrics — see conftest.removed_tool_names) are exempt
        by derivation, never by hand.
        """
        failures: list[str] = []
        for rel in DOC_PATHS:
            text = (ROOT / rel).read_text(encoding="utf-8")
            stale = sorted(
                name
                for name in REMOVED_TOOL_NAMES
                if re.search(rf"`(?:ltspice_)?{name}[`(]", text)
            )
            if stale:
                failures.append(f"  {rel}: {stale}")
        assert not failures, (
            "Docs reference tools that no longer exist:\n"
            + "\n".join(failures)
            + "\nPoint at the absorbing surface instead (run_experiments, "
            "jobs, analyze_results recipes, inspect kinds, edit_schematic "
            "ops, verify_circuit)."
        )

    def test_dead_name_list_is_history_not_surface(self) -> None:
        """A registered tool name in the dead list means the list rotted (or a
        tool was resurrected without pruning it) — either way the gate would
        forbid documenting a live tool."""
        overlap = sorted(set(DEAD_TOOL_NAMES) & registered_tool_names())
        assert not overlap, f"dead-name list contains registered tools: {overlap}"


class TestGuideCoreToolCoverage:
    def test_the_guide_core_names_every_registered_tool(self) -> None:
        # Derived from the registry, not hand-copied: adding a tool fails here
        # until the core's tool map names it (or this pin is deliberately
        # revisited). The core is what every session reads first.
        tool_defs, _ = registry.get_tools()
        names = sorted(t.name for t in tool_defs)
        assert names, "consolidated profile registered no tools"
        text = (ROOT / "src/ltspice_mcp/assets/guide/core.md").read_text(encoding="utf-8")
        missing = [name for name in names if name not in text]
        assert not missing, f"the guide core never mentions {missing}"


def _ltspice_refs_in_strings(py_path: Path) -> set[str]:
    """Extract `ltspice_*` tokens that appear INSIDE string literals.

    Regexing the raw source would also match variable / parameter names
    (``ltspice_cls``, ``ltspice_lib_paths``), which aren't tool
    references. Parsing via AST restricts the scan to string values
    only — that's where tool-name rot actually hurts users.
    """
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return set()
    pat = re.compile(r"\bltspice_[a-z][a-z_]+\b")
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.update(pat.findall(node.value))
    return found


def _non_docstring_strings(py_path: Path) -> list[str]:
    """Every string literal in the file except module/class/function docstrings.

    Docstrings are developer text — they legitimately name a helper after the
    tool it once backed (":func:`handle_find_crossing`") and no client ever
    reads them. Error messages, ``Field`` descriptions, warnings and
    observation details are what a caller sees, and those are exactly the
    string constants that are NOT a docstring.
    """
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


class TestRemovedToolNamesInClientReachingStrings:
    """Strings the CLIENT reads must not point at removed tools.

    A resource note that says "Use check_job(job_id)" survives tool removal
    silently — nothing imports the dead name, so only a client following the
    advice finds out, as an "Unknown tool" error. Scoped to the modules whose
    strings actually reach the wire (resources, server, prompts) plus the
    advertised tool descriptions; a src-wide scan would drown in adapters'
    own docstrings and ordinary English ("parameter", "recent"). Call-shaped
    references only (``name(``): that is how guidance names a tool, while
    prose reuse of a word like "recent" is legitimate.

    The sibling scan below covers the OTHER live source of client-visible
    prose: the error messages, warnings and observations raised in ``lib/``
    and in the analysis adapters. Those never look like a call — they say
    "use check_job (status + completion summary)" — so they need the wider,
    word-shaped match, restricted to non-docstring strings.
    """

    # Every module whose strings a caller can read back: ``lib/`` raises the
    # errors and builds the warnings/observations the tools relay verbatim,
    # ``tools/`` holds the tools' own prose and the analysis adapters every
    # ``analyze_results`` recipe reaches, and the client modules carry the
    # handshake instructions, prompts and resources.
    _PROSE_MODULES: ClassVar[tuple[str, ...]] = tuple(
        sorted(
            {
                *(f"lib/{p.name}" for p in (ROOT / "src" / "ltspice_mcp" / "lib").glob("*.py")),
                *(
                    f"tools/{p.name}"
                    for p in (ROOT / "src" / "ltspice_mcp" / "tools").glob("*.py")
                ),
                "resources.py",
                "server.py",
                "prompts.py",
            }
        )
    )

    # Removed tool names that are also ordinary English, so a word-shaped
    # match over prose cannot tell a tool reference from a sentence. "recent"
    # is a common word with no call syntax anywhere in the scanned tree;
    # keeping them in would make the gate unusable rather than strict. Dead
    # names that survive as live surface vocabulary (the ``signal_stats``
    # recipe, the ``wire_pins`` op) are already subtracted upstream by
    # REMOVED_TOOL_NAMES — those are exempt by derivation, not by this list.
    _ENGLISH_HOMONYMS: ClassVar[frozenset[str]] = frozenset({"recent"})

    def test_exemptions_are_subsets_of_what_they_exempt(self) -> None:
        assert set(REMOVED_TOOL_NAMES) >= self._ENGLISH_HOMONYMS

    def test_no_removed_tool_names_in_prose_strings(self) -> None:
        names = sorted(set(REMOVED_TOOL_NAMES) - self._ENGLISH_HOMONYMS)
        pat = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
        failures: list[str] = []
        for rel in self._PROSE_MODULES:
            py_file = ROOT / "src" / "ltspice_mcp" / rel
            hits: set[str] = set()
            for text in _non_docstring_strings(py_file):
                hits.update(m.group(1) for m in pat.finditer(text))
            if hits:
                failures.append(f"  src/ltspice_mcp/{rel}: {sorted(hits)}")
        assert not failures, (
            "Error messages, warnings or observations name removed tools:\n"
            + "\n".join(failures)
            + "\nName the live surface instead (an analyze_results recipe, "
            "an inspect kind, a jobs action, run_experiments, verify_circuit)."
        )

    def test_no_removed_tool_names_in_advertised_descriptions(self) -> None:
        # The subtracted list, same as the doc gate: a description may say
        # "the signal_stats recipe" (live vocabulary) but not "use bode_metrics"
        # (a dead tool with no live meaning).
        pat = re.compile(r"\b(" + "|".join(map(re.escape, REMOVED_TOOL_NAMES)) + r")\b")
        failures: list[str] = []
        for reg in registry._registered:
            hits = sorted({m.group(1) for m in pat.finditer(reg.definition.description or "")})
            if hits:
                failures.append(f"  {reg.definition.name}: {hits}")
        assert not failures, "Advertised tool descriptions name removed tools:\n" + "\n".join(
            failures
        )


class TestRetiredToolPrefixInSourceStrings:
    """Tools were once registered as ``ltspice_<name>``; none is now.

    So an ``ltspice_<word>`` token inside a string literal anywhere in the
    package names a tool that no longer exists (in an error message, a
    description, or guidance), unless it is one of the non-tool tokens below.
    Only string literals are read, through the AST: identifiers such as
    ``ltspice_cls`` are not tool references.
    """

    # Tokens that look like ltspice_* but aren't tools:
    #   ltspice_mcp   — package name, appears in module paths and log
    #                   prefixes
    #   ltspice_event — log-record extra key used by observability
    #   ltspice_ini   — configured startup file for controlled LTspice runs
    #   ltspice_bridge — the module the capability table names as implementing
    #                   the open-window capability
    #   ltspice_recorded — the recorded-fixtures directory the capability
    #                   table's evidence references point into
    #   ltspice_library_of, ltspice_search_path_of — functions of
    #                   lib/simulator.py, named in docstrings
    _NON_TOOL_TOKENS: ClassVar[set[str]] = {
        "ltspice_mcp",
        "ltspice_event",
        "ltspice_ini",
        "ltspice_bridge",
        "ltspice_recorded",
        "ltspice_library_of",
        "ltspice_search_path_of",
    }

    def test_no_tool_is_registered_under_the_prefix(self) -> None:
        """The premise of the ban below: a tool registered as
        ``ltspice_<name>`` again would make the ban forbid naming it."""
        prefixed = sorted(name for name in registered_tool_names() if name.startswith("ltspice_"))
        assert not prefixed, f"tools registered under the retired prefix: {prefixed}"

    def test_no_string_literal_uses_the_retired_prefix(self) -> None:
        failures: list[str] = []
        for py_file in sorted((ROOT / "src" / "ltspice_mcp").rglob("*.py")):
            refs = _ltspice_refs_in_strings(py_file) - self._NON_TOOL_TOKENS
            if refs:
                failures.append(f"  {py_file.relative_to(ROOT)}: {sorted(refs)}")
        assert not failures, (
            f"{len(failures)} file(s) name a tool with the retired ltspice_ prefix "
            "in a string literal:\n" + "\n".join(failures) + "\nName the registered "
            f"tool instead: {sorted(registered_tool_names())}"
        )
