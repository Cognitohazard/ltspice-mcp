"""The one writer of the sentences that tell a caller how to read the rest.

A reply cut short, and a refusal of a continuation that cannot go on, name the
call that reads the rest. :func:`call_to_continue` writes that call the same
way for every tool: the MCP call with its arguments as JSON, and beside it the
same call through the Python API, where a paging argument needs
``raw_page=True`` (:func:`is_paging_argument`). A value the writer does not
know, such as the cursor a caller's own previous page returned, is an
:class:`Unfilled` placeholder.

Every such sentence is written here, so a caller meets one form in every tool;
``tests/test_reply_cuts.py`` refuses one written by hand elsewhere.
"""

from __future__ import annotations

import json
import keyword
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The name the Python form calls the API by, as ``run_code`` binds it.
_API = "api."


def is_paging_argument(name: str) -> bool:
    """Whether an argument by this name pages a reply (``cursor``, an
    ``edit_schematic`` ``view_cursors``): the Python API takes one only with
    ``raw_page=True``, since it reads every page itself."""
    return name == "cursor" or name.endswith(("_cursor", "_cursors"))


@dataclass(frozen=True)
class Unfilled:
    """A value the caller fills in, written ``<name>``."""

    name: str


def _pages(arguments: Any) -> bool:
    """Whether ``arguments`` names a paging argument at any depth."""
    if isinstance(arguments, Mapping):
        return any(
            is_paging_argument(str(key)) or _pages(value) for key, value in arguments.items()
        )
    if isinstance(arguments, (list, tuple)):
        return any(_pages(value) for value in arguments)
    return False


def _mcp_value(value: Any) -> str:
    if isinstance(value, Unfilled):
        return f"<{value.name}>"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{json.dumps(str(k))}: {_mcp_value(v)}" for k, v in value.items())
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_mcp_value(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _python_value(value: Any) -> str:
    if isinstance(value, Unfilled):
        return f"<{value.name}>"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{json.dumps(str(k))}: {_python_value(v)}" for k, v in value.items())
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_python_value(v) for v in value) + "]"
    if value is None or isinstance(value, bool):
        return repr(value)
    return json.dumps(value, ensure_ascii=False)


def _mcp_arguments(arguments: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={_mcp_value(v)}" for k, v in arguments.items())


def mcp_call(tool: str, arguments: Mapping[str, Any] | Unfilled) -> str:
    """The MCP call: ``tool(name=value, ...)``, each value as JSON, or
    ``tool(<what>)`` for arguments the caller fills in whole."""
    if isinstance(arguments, Unfilled):
        return f"{tool}({_mcp_value(arguments)})"
    return f"{tool}({_mcp_arguments(arguments)})"


def call_again_with(tool: str, changed: Mapping[str, Any]) -> str:
    """The caller's own call again with ``changed`` set:
    ``tool(..., name=value)``, where ``...`` is every argument it sent."""
    return f"{tool}(..., {_mcp_arguments(changed)})"


def inspect_call(kind: str, **fields: Any) -> str:
    """The MCP call of one ``inspect`` query, for a referral several messages make."""
    return mcp_call("inspect", {"queries": [{"kind": kind, **fields}]})


def cancel_call(job_id: str | Unfilled, control_token: str | Unfilled) -> str:
    """The call that cancels a job, as the ``jobs`` tool takes it."""
    return mcp_call(
        "jobs", {"action": "cancel", "job_id": job_id, "control_token": control_token}
    )


def python_call(tool: str, arguments: Mapping[str, Any] | Unfilled) -> str:
    """The same call through the Python API, which takes a paging argument
    only with ``raw_page=True``. An argument whose name is a Python keyword
    (``continue``) goes in a ``**`` mapping."""
    if isinstance(arguments, Unfilled):
        return f"{_API}{tool}({_python_value(arguments)})"
    plain = [
        f"{k}={_python_value(v)}"
        for k, v in arguments.items()
        if k.isidentifier() and not keyword.iskeyword(k)
    ]
    spelled = {k: v for k, v in arguments.items() if not k.isidentifier() or keyword.iskeyword(k)}
    parts = [*plain, "raw_page=True"] if _pages(arguments) else plain
    if spelled:
        parts.append("**" + _python_value(spelled))
    return f"{_API}{tool}(" + ", ".join(parts) + ")"


def call_to_continue(tool: str, arguments: Mapping[str, Any] | Unfilled) -> str:
    """The call that reads the rest, written one way: the MCP call, then its
    Python form in parentheses."""
    return f"{mcp_call(tool, arguments)} (Python: {python_call(tool, arguments)})"


def page_call(cursor: str | Unfilled) -> str:
    """The call that reads a page of any cut reply: ``inspect`` with one
    ``page`` query holding a cut entry's ``next``, in its MCP and Python
    forms (:func:`call_to_continue`)."""
    return call_to_continue("inspect", {"queries": [{"kind": "page", "cursor": cursor}]})


#: The page call as a cut reply names it: the cursor stays in the cut entry,
#: so the reply holds it once.
PAGE_CALL = page_call(Unfilled("the cut entry's next"))
