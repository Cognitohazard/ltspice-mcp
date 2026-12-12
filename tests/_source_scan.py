"""The package's source, parsed once per process, for the tests that hold a
rule to the one place that owns it."""

from __future__ import annotations

import ast
import functools
from pathlib import Path

#: The package's own source folder.
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "ltspice_mcp"


@functools.cache
def parsed(path: Path) -> ast.Module:
    """The module at ``path``, parsed; each file is read once per process."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def modules() -> dict[str, ast.Module]:
    """Every module of the package, parsed, by its path under the package
    (``lib/sheet.py``)."""
    return {
        path.relative_to(PACKAGE).as_posix(): parsed(path)
        for path in sorted(PACKAGE.rglob("*.py"))
    }


def own_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of ``scope``'s body, not those of a function or class defined
    in it, which is a scope of its own."""
    own: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        own.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return own


def scopes(tree: ast.AST, prefix: str = "") -> list[tuple[str, list[ast.AST]]]:
    """Each scope of ``tree`` with the nodes of its own body: a module's top
    level as ``<module>``, then every class body and every function, ``async
    def`` included, qualified by the ones around it (``Ops.outer.inner``)."""
    found: list[tuple[str, list[ast.AST]]] = []
    if isinstance(tree, ast.Module):
        found.append(("<module>", own_nodes(tree)))
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{node.name}"
            found.append((name, own_nodes(node)))
            found.extend(scopes(node, f"{name}."))
        else:
            found.extend(scopes(node, prefix))
    return found


def _table_keys(tree: ast.Module) -> set[int]:
    """The ids of the key nodes of the families ``FAMILIES`` names in
    ``lib/pointers.py``: the table of ways on, which names every code a reply
    can carry to classify it."""
    assigned: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            assigned[node.target.id] = node.value
    families = assigned.get("FAMILIES")
    assert isinstance(families, ast.Dict), "lib/pointers.py has no FAMILIES table"
    keys: set[int] = set()
    for family in families.values:
        table = assigned.get(family.id) if isinstance(family, ast.Name) else None
        assert isinstance(table, ast.Dict), f"FAMILIES names no dict: {ast.dump(family)}"
        keys.update(id(key) for key in table.keys if key is not None)
    return keys


def string_literals() -> list[tuple[str, ast.Constant]]:
    """Every string literal of the package, by module path, except the keys of
    the table of ways on (``lib/pointers.py``): it names each code to classify
    it and builds none, so a test that finds the one place a code is written
    reads past it."""
    found: list[tuple[str, ast.Constant]] = []
    for path, tree in modules().items():
        skip = _table_keys(tree) if path == "lib/pointers.py" else set()
        found.extend(
            (path, node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skip
        )
    return found
