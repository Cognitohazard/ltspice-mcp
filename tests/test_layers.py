"""The package's layers, held to the imports between them.

The MCP tools (``tools/``) and the Python API (``api/``) are two surfaces over
one core (``lib/``), so one question gets one answer from each surface. That
holds only while the core depends on neither surface and each surface reaches
the other only where a list here says so. The rules:

- A module under ``lib/`` imports no module under ``tools/`` or ``api/``.
  ``tools/_base`` imports half of ``lib``, so a ``lib`` module reaching back up
  also closes an import cycle that resolves only when a tool module happens to
  be imported first.
- A module under ``api/`` imports a module under ``tools/`` only at a place
  :data:`API_IMPORTS_OF_TOOLS` holds, and a module under ``tools/`` imports a
  module under ``api/`` only at a place :data:`TOOL_IMPORTS_OF_API` holds. Each
  list may only shrink: a new import fails, and an import that is gone fails
  until its entry is removed.

Every form of import is read: ``import x``, ``from x import y``, a relative
import, an import inside a function or under ``if TYPE_CHECKING:`` (a type-only
import is still a dependency on the other layer), and ``importlib.import_module``
or ``__import__`` called with a literal name. A call whose name is computed
cannot be read; each such call is pinned in :data:`UNREAD_IMPORTS` with what it
loads, so a new one is a decision someone wrote down.

Paths are compared in one form, ``api/_methods.py``, and source is read as UTF-8
(``tests/_source_scan.py``), so the lists hold on every platform.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import pytest

from tests._source_scan import PACKAGE, modules

#: The layers this test holds apart, by the folder under the package.
LAYERS = frozenset({"api", "lib", "tools"})

#: Where an import is: at module level, inside a function, or under
#: ``if TYPE_CHECKING:``.
MODULE, FUNCTION, TYPE_ONLY = "module level", "inside a function", "type-checking only"

_TOOLS = "ltspice_mcp.tools"
_SIX_TOOLS = ("analyze", "experiments", "inspect_tools", "jobs", "schematic_edit", "verify")

#: Each import of a tool module from the Python API, as (file, imported module,
#: where). Only removals are allowed.
API_IMPORTS_OF_TOOLS: tuple[tuple[str, str, str], ...] = (
    # The detached owner's pre-submission failure, shaped as run_experiments
    # and jobs(action="resume") shape theirs.
    ("api/_detach.py", f"{_TOOLS}.experiments", FUNCTION),
    ("api/_detach.py", f"{_TOOLS}.jobs", FUNCTION),
    # The reference listing reads each operation's input model and handler.
    *(("api/_reference.py", f"{_TOOLS}.{name}", FUNCTION) for name in _SIX_TOOLS),
    # The methods call the tool handlers; at run time each module is loaded
    # through a deferred proxy (see UNREAD_IMPORTS), typed through these.
    *(("api/_methods.py", f"{_TOOLS}.{name}", TYPE_ONLY) for name in _SIX_TOOLS),
    ("api/_methods.py", f"{_TOOLS}.reference_index", FUNCTION),
    # The reply rule and note delivery the tools apply, applied to API results.
    ("api/_methods.py", f"{_TOOLS}._base", FUNCTION),
    ("api/_methods.py", f"{_TOOLS}._base", FUNCTION),
    ("api/_methods.py", f"{_TOOLS}._base", FUNCTION),
    # The tool registry, for a tool's output schema.
    ("api/_result.py", _TOOLS, FUNCTION),
    ("api/_result.py", f"{_TOOLS}._base", FUNCTION),
    # The public input models re-exported as the API's types.
    *(("api/types.py", f"{_TOOLS}.{name}", MODULE) for name in _SIX_TOOLS),
)

#: Each import of a Python API module from a tool module, as (file, imported
#: module, where). Only removals are allowed.
TOOL_IMPORTS_OF_API: tuple[tuple[str, str, str], ...] = ()

#: Each import under the three layers whose module name is computed, as (file,
#: the call), with what it loads. These are not checked.
UNREAD_IMPORTS: tuple[tuple[str, str], ...] = (
    # The names the package exports lazily: modules under api/ and lib/.
    ("api/__init__.py", "import_module(module_name)"),
    # The deferred proxies of the six tool modules API_IMPORTS_OF_TOOLS
    # lists as type-checking only in the same file.
    ("api/_methods.py", "import_module(self._dotted)"),
    # The parser worker module, named by the process that starts the parser.
    ("lib/parser_bootstrap.py", "importlib.import_module(module)"),
    # The runner class for a kind of run: lib/experiment_runner.py.
    ("lib/runner_manager.py", "importlib.import_module(module_path)"),
)


@dataclass(frozen=True)
class Import:
    """One module one statement imports."""

    file: str
    line: int
    target: str
    where: str


def _is_module(dotted: str) -> bool:
    """Whether ``dotted`` names a module or package of this package."""
    parts = dotted.split(".")
    if parts[0] != "ltspice_mcp":
        return False
    base = PACKAGE.joinpath(*parts[1:])
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _package_of(file: str) -> list[str]:
    """The dotted parts of the package ``file`` belongs to."""
    parts = ["ltspice_mcp", *file.removesuffix(".py").split("/")]
    return parts[:-1]


def _from_targets(file: str, node: ast.ImportFrom) -> list[str]:
    """The modules a ``from ... import`` statement imports: each name that is a
    module of the package, else the module it is taken from."""
    if node.level:
        package = _package_of(file)
        base = package[: len(package) - node.level + 1]
        module = ".".join([*base, *([node.module] if node.module else [])])
    else:
        module = node.module or ""
    targets: list[str] = []
    for alias in node.names:
        target = f"{module}.{alias.name}"
        target = target if _is_module(target) else module
        if target not in targets:
            targets.append(target)
    return targets


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _is_import_call(node: ast.Call) -> bool:
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name in {"import_module", "__import__"}


def scan(file: str, tree: ast.Module) -> tuple[list[Import], list[tuple[str, int, str]]]:
    """Every import ``tree`` makes, and each import call whose module name is
    computed, as (file, line, the call)."""
    read: list[Import] = []
    unread: list[tuple[str, int, str]] = []

    def visit(node: ast.AST, in_function: bool, type_only: bool) -> None:
        where = TYPE_ONLY if type_only else FUNCTION if in_function else MODULE
        if isinstance(node, ast.Import):
            read.extend(Import(file, node.lineno, alias.name, where) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            read.extend(Import(file, node.lineno, t, where) for t in _from_targets(file, node))
        elif isinstance(node, ast.Call) and _is_import_call(node) and node.args:
            name = node.args[0]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                read.append(Import(file, node.lineno, name.value, where))
            else:
                unread.append((file, node.lineno, ast.unparse(node)))
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.body:
                visit(child, in_function, True)
            for child in node.orelse:
                visit(child, in_function, type_only)
            return
        inner = in_function or isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        )
        for child in ast.iter_child_nodes(node):
            visit(child, inner, type_only)

    visit(tree, False, False)
    return read, unread


def _layer(target: str) -> str | None:
    parts = target.split(".")
    if parts[0] == "ltspice_mcp" and len(parts) > 1 and parts[1] in LAYERS:
        return parts[1]
    return None


def _pinned_failures(
    found: list[Import], pinned: tuple[tuple[str, str, str], ...], what: str
) -> Iterator[str]:
    """A failure for each import beyond ``pinned`` and each entry of ``pinned``
    no import matches."""
    allowed = Counter(pinned)
    for imp in found:
        key = (imp.file, imp.target, imp.where)
        if allowed[key]:
            allowed[key] -= 1
        else:
            yield (
                f"{imp.file}:{imp.line} imports {imp.target} ({imp.where}): {what} "
                "Move what it needs into lib/ and import it from there."
            )
    for (file, target, where), left in allowed.items():
        for _ in range(left):
            yield (
                f"{file} no longer imports {target} ({where}): remove the entry from "
                "the list in tests/test_layers.py."
            )


def layer_failures(trees: Mapping[str, ast.Module]) -> list[str]:
    """Each import that breaks a rule of this module's docstring, and each
    entry of its lists that no import matches."""
    lib_up: list[Import] = []
    api_to_tools: list[Import] = []
    tools_to_api: list[Import] = []
    unread: list[tuple[str, int, str]] = []
    for file, tree in trees.items():
        layer = file.split("/", 1)[0]
        if layer not in LAYERS:
            continue
        read, not_read = scan(file, tree)
        unread.extend(not_read)
        for imp in read:
            target = _layer(imp.target)
            if layer == "lib" and target in {"tools", "api"}:
                lib_up.append(imp)
            elif layer == "api" and target == "tools":
                api_to_tools.append(imp)
            elif layer == "tools" and target == "api":
                tools_to_api.append(imp)
    failures = [
        f"{imp.file}:{imp.line} imports {imp.target}: a module under lib/ imports "
        "nothing under tools/ or api/. Move what it needs into lib/."
        for imp in lib_up
    ]
    failures += _pinned_failures(
        api_to_tools,
        API_IMPORTS_OF_TOOLS,
        "the Python API imports a tool module only where API_IMPORTS_OF_TOOLS says.",
    )
    failures += _pinned_failures(
        tools_to_api,
        TOOL_IMPORTS_OF_API,
        "a tool module imports a Python API module only where TOOL_IMPORTS_OF_API says.",
    )
    allowed = Counter(UNREAD_IMPORTS)
    for file, line, call in unread:
        if allowed[(file, call)]:
            allowed[(file, call)] -= 1
        else:
            failures.append(
                f"{file}:{line} imports a module whose name is computed ({call}), which "
                "this test cannot check: import it by name, or add it to UNREAD_IMPORTS "
                "with what it loads."
            )
    failures += [
        f"{file} no longer has the import call {call}: remove the entry from "
        "UNREAD_IMPORTS in tests/test_layers.py."
        for (file, call), left in allowed.items()
        for _ in range(left)
    ]
    return failures


def test_the_layers_import_only_what_the_lists_hold():
    failures = layer_failures(modules())
    assert not failures, "\n".join(failures)


def _with(file: str, source: str) -> dict[str, ast.Module]:
    """The package's modules with ``file`` added or replaced by ``source``."""
    trees = modules()
    trees[file] = ast.parse(source)
    return trees


@pytest.mark.parametrize(
    ("file", "source", "line", "expected"),
    [
        # An absolute import of a tool module inside a function.
        (
            "api/_probe.py",
            "def f():\n    from ltspice_mcp.tools import jobs\n",
            2,
            f"api/_probe.py:2 imports ltspice_mcp.tools.jobs ({FUNCTION})",
        ),
        # The same import under TYPE_CHECKING.
        (
            "api/_probe.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            "    from ltspice_mcp.tools import jobs\n",
            3,
            f"api/_probe.py:3 imports ltspice_mcp.tools.jobs ({TYPE_ONLY})",
        ),
        # A relative import of a name from a tool module, at module level.
        (
            "api/_probe.py",
            "from ..tools._base import as_sent\n",
            1,
            f"api/_probe.py:1 imports ltspice_mcp.tools._base ({MODULE})",
        ),
        # A plain import statement.
        (
            "api/_probe.py",
            "import ltspice_mcp.tools.verify\n",
            1,
            f"api/_probe.py:1 imports ltspice_mcp.tools.verify ({MODULE})",
        ),
        # importlib with a literal name.
        (
            "api/_probe.py",
            "import importlib\nimportlib.import_module('ltspice_mcp.tools.jobs')\n",
            2,
            f"api/_probe.py:2 imports ltspice_mcp.tools.jobs ({MODULE})",
        ),
        # A tool module importing the API package by a relative import.
        (
            "tools/_probe.py",
            "from .. import api\n",
            1,
            f"tools/_probe.py:1 imports ltspice_mcp.api ({MODULE})",
        ),
        # A lib module importing the API package.
        (
            "lib/_probe.py",
            "from ltspice_mcp import api\n",
            1,
            "lib/_probe.py:1 imports ltspice_mcp.api: a module under lib/",
        ),
        # A lib module importing a tool module by a relative import.
        (
            "lib/_probe.py",
            "def f():\n    from ..tools import jobs\n",
            2,
            "lib/_probe.py:2 imports ltspice_mcp.tools.jobs: a module under lib/",
        ),
        # An import whose name is computed.
        (
            "api/_probe.py",
            "from importlib import import_module\nname = 'x'\nimport_module(name)\n",
            3,
            "api/_probe.py:3 imports a module whose name is computed (import_module(name))",
        ),
    ],
)
def test_a_new_import_across_the_layers_fails_with_its_place(file, source, line, expected):
    """Guards the scan: each form of import, in each direction, is read and
    reported with its file and line, and the message says what to do."""
    failures = layer_failures(_with(file, source))
    assert len(failures) == 1, failures
    assert failures[0].startswith(expected), failures[0]
    assert f"{file}:{line} " in failures[0]


def test_an_import_that_is_gone_fails_until_its_entry_is_removed():
    """Guards the shrinking: a pinned import that is gone fails, and the
    message says to remove its entry."""
    trees = modules()
    trees["api/_result.py"] = ast.parse("")
    failures = layer_failures(trees)
    assert sorted(failures) == sorted(
        f"api/_result.py no longer imports {target} ({FUNCTION}): remove the entry "
        "from the list in tests/test_layers.py."
        for target in (_TOOLS, f"{_TOOLS}._base")
    )


def test_an_import_inside_a_layer_or_from_outside_the_package_passes():
    """Guards against a scan that reads every import as crossing a layer:
    ``tools/`` importing ``tools/`` and ``api/`` importing ``lib/`` or a
    third-party package are not failures."""
    source = (
        "import json\nfrom ltspice_mcp.lib import format\nfrom . import _probe2\n"
        "from spicelib import AscEditor\n"
    )
    assert layer_failures(_with("api/_probe.py", source)) == []
    assert layer_failures(_with("tools/_probe.py", "from ._base import registry\n")) == []
