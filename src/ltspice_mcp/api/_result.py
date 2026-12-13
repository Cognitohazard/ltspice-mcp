"""The result of a catalogued operation: the sent reply, read with its schema.

A reply leaves out every field that says nothing (``lib/reply_fields.py``), and
the Python API returns the reply's shape. :class:`SentResult` is that dict, as
sent, plus one answer: reading a field the operation's output schema declares,
and the reply left out, gives the value the rule left out
(``reply_fields.left_out_value``, which answers that question): an empty list
for an array, an empty object for an object, ``False`` for a flag, the implied
value of an implied sub-answer, ``None`` for anything else, a field whose
schema names no type among them. A key the schema does not declare, and a
field the tool keeps (``ALWAYS_PRESENT``), whose absence means something else,
raise ``KeyError`` as a plain dict's do, so a misspelt name still fails.

Everything else is the dict as sent: ``in``, ``len``, iteration, equality,
``repr`` and ``json.dumps`` see only the fields the reply carried, so ``in``
still tells whether a field was sent. ``dict(result)``, ``result.copy()`` and
``copy.copy`` give a plain dict at the top level; ``copy.deepcopy`` and pickle
give plain dicts throughout.

Nested objects and the rows of a list answer the same way, each by its own part
of the schema. A result answers only the fields of its own form. A form is one
branch of a ``oneOf`` or ``anyOf``; a value is not of a branch when it carries a
property whose value that branch excludes by ``const`` or ``enum`` (compared
exactly, type included), so a ``jobs`` result is of its ``action``'s branch
alone. A field only the other forms declare raises ``KeyError`` naming the form
the value is and that form's fields; ``.get`` gives ``None`` or the caller's
default. ``allOf`` branches are always kept, and where every branch of one list
is excluded, or the value carries no discriminating property, the value answers
by every branch. Among the parts kept, a field declared by several with
different kinds of value answers ``None``. A field kept as data (``Kept.data``)
is handed back as it is, since the rule left nothing out of it.

``_CataloguedMethod._run`` (``api/_methods.py``) is the one place a result is
wrapped; ``pyproject.toml`` bans the names everywhere else.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ltspice_mcp.lib.reply_fields import Kept, left_out_value

_FORMS = ("oneOf", "anyOf")
_NO_DEFAULT: Any = object()
_UNREAD: Any = object()


def _same(a: Any, b: Any) -> bool:
    """JSON equality: ``True`` is not ``1``, and ``1`` is ``1.0``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    return type(a) is type(b) and a == b


def _contradicted(part: Mapping[str, Any], value: Mapping[str, Any]) -> bool:
    """Whether ``value`` carries a property whose ``const`` or ``enum`` ``part``
    excludes."""
    properties = part.get("properties")
    if not isinstance(properties, Mapping):
        return False
    for key, sub in properties.items():
        if key not in value or not isinstance(sub, Mapping):
            continue
        if "const" in sub and not _same(sub["const"], value[key]):
            return True
        allowed = sub.get("enum")
        if isinstance(allowed, list) and not any(_same(a, value[key]) for a in allowed):
            return True
    return False


def _expanded(
    parts: Iterable[Mapping[str, Any]],
    value: Mapping[str, Any] | None = None,
    forms: list[Mapping[str, Any]] | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """``parts`` and every branch inside them, breadth first, leaving out the
    ``oneOf``/``anyOf`` branches ``value`` is not of (unless it is of none of a
    list's). The kept form branches are appended to ``forms``."""
    out: list[Mapping[str, Any]] = []
    pending = list(parts)
    while pending:
        part = pending.pop(0)
        out.append(part)
        for keyword in (*_FORMS, "allOf"):
            branches = [b for b in part.get(keyword, ()) if isinstance(b, Mapping)]
            if keyword in _FORMS:
                if value is not None:
                    kept = [b for b in branches if not _contradicted(b, value)]
                    branches = kept or branches
                if forms is not None:
                    forms.extend(branches)
            pending.extend(branches)
    return tuple(out)


class _Shape:
    """What one value of a result is declared as: the schema parts it answers by,
    and the replying tool's kept fields."""

    __slots__ = (
        "_extra",
        "_fields",
        "_forked",
        "_items",
        "_narrowed",
        "_parts",
        "_roots",
        "form",
        "kept",
        "whole",
    )

    def __init__(
        self,
        parts: Iterable[Mapping[str, Any]],
        kept: Mapping[str, Kept],
        *,
        narrowed: tuple[tuple[Mapping[str, Any], ...], str] | None = None,
        whole: _Shape | None = None,
    ) -> None:
        self._roots = tuple(parts)
        self._parts, self.form = narrowed or (_expanded(self._roots), "")
        self._forked = any(keyword in part for part in self._parts for keyword in _FORMS)
        self.kept = kept
        # The shape of every form, where this one is narrowed to some of them.
        self.whole = whole
        self._narrowed: dict[tuple[int, ...], _Shape] = {}
        self._fields: dict[str, _Shape] | None = None
        self._extra: Any = _UNREAD
        self._items: Any = _UNREAD

    def of_value(self, value: Mapping[str, Any]) -> _Shape:
        """This shape narrowed to the forms ``value`` is of."""
        if not self._forked:
            return self
        forms: list[Mapping[str, Any]] = []
        parts = _expanded(self._roots, value, forms)
        if len(parts) == len(self._parts):
            return self
        key = tuple(map(id, parts))
        shape = self._narrowed.get(key)
        if shape is None:
            # Named by the consts the value carries, else by the enums.
            named: dict[str, dict[str, Any]] = {"const": {}, "enum": {}}
            for branch in forms:
                for name, sub in branch.get("properties", {}).items():
                    if name in value and isinstance(sub, Mapping):
                        for keyword in named:
                            if keyword in sub:
                                named[keyword][name] = value[name]
            form = ", ".join(
                f"{name}={said!r}" for name, said in (named["const"] or named["enum"]).items()
            )
            shape = self._narrowed[key] = _Shape(
                self._roots, self.kept, narrowed=(parts, form), whole=self
            )
        return shape

    def field(self, name: str) -> _Shape | None:
        """The shape of a declared field, or None where no part declares it."""
        return self.declared().get(name)

    def declared(self) -> dict[str, _Shape]:
        """Each field the parts declare, in declared order, with its shape."""
        if self._fields is None:
            grouped: dict[str, list[Mapping[str, Any]]] = {}
            for part in self._parts:
                properties = part.get("properties")
                if isinstance(properties, Mapping):
                    for key, sub in properties.items():
                        if isinstance(sub, Mapping):
                            grouped.setdefault(key, []).append(sub)
            self._fields = {key: _Shape(subs, self.kept) for key, subs in grouped.items()}
        return self._fields

    def value_of(self, name: str) -> _Shape | None:
        """The shape of a present value: its declared field, else the map's values."""
        declared = self.field(name)
        if declared is not None:
            return declared
        if self._extra is _UNREAD:
            extra = [
                part["additionalProperties"]
                for part in self._parts
                if isinstance(part.get("additionalProperties"), Mapping)
            ]
            self._extra = _Shape(extra, self.kept) if extra else None
        return self._extra

    def items(self) -> _Shape | None:
        """The shape of a list's rows, or None where no part declares one."""
        if self._items is _UNREAD:
            rows = [
                part["items"] for part in self._parts if isinstance(part.get("items"), Mapping)
            ]
            self._items = _Shape(rows, self.kept) if rows else None
        return self._items

    def kinds(self) -> set[str]:
        """The JSON Schema types the parts declare."""
        kinds: set[str] = set()
        for part in self._parts:
            declared = part.get("type")
            if isinstance(declared, str):
                kinds.add(declared)
            elif isinstance(declared, list):
                kinds.update(kind for kind in declared if isinstance(kind, str))
        return kinds

    def shaped(self, value: Any) -> Any:
        """``value`` with each object in it answering by its part of the schema."""
        if isinstance(value, dict):
            return SentResult(value, self)
        if isinstance(value, list):
            rows = self.items()
            if rows is not None:
                return [rows.shaped(item) for item in value]
        return value


class SentResult(dict[str, Any]):
    """A sent reply that answers a declared field it left out with the value
    the reply rule left out."""

    __slots__ = ("_shape",)

    def __init__(self, value: Mapping[str, Any], shape: _Shape) -> None:
        super().__init__()
        shape = shape.of_value(value)
        self._shape = shape
        for key, item in value.items():
            rule = shape.kept.get(key) if isinstance(key, str) else None
            inner = None if rule is not None and rule.data else shape.value_of(key)
            dict.__setitem__(self, key, item if inner is None else inner.shaped(item))

    def _absent(self, key: Any) -> Any:
        shape = self._shape
        field = shape.field(key) if isinstance(key, str) else None
        if field is None:
            if shape.whole is not None and shape.whole.field(key) is not None:
                form = f"the form with {shape.form}" if shape.form else "a form"
                raise KeyError(
                    f"{key!r} belongs to another form of this result. This one is "
                    f"{form}; its fields are {', '.join(shape.declared())}."
                )
            raise KeyError(key)
        value = left_out_value(key, field.kinds(), self, self._shape.kept)
        return SentResult(value, field) if isinstance(value, dict) else value

    def __missing__(self, key: Any) -> Any:
        return self._absent(key)

    def get(self, key: Any, default: Any = _NO_DEFAULT) -> Any:  # type: ignore[override]
        if key in self:
            return dict.__getitem__(self, key)
        if default is not _NO_DEFAULT:
            return default
        try:
            return self._absent(key)
        except KeyError:
            return None

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickled and deep-copied as the plain dict it holds: the schema it
        # reads by stays with the operation that sent it.
        return (dict, (dict(self),))


_SHAPES: dict[str, _Shape] = {}


def output_schema(tool: str) -> dict[str, Any]:
    """The output schema ``tool`` declares, as it registered: what
    ``sent_result`` answers by and what ``reference`` lists as the result."""
    from ltspice_mcp.tools import get_tools

    schema = get_tools()[1][tool].definition.output_schema
    if schema is None:
        raise LookupError(f"{tool!r} declares no output schema")
    return schema


def sent_result(value: Any, tool: str) -> Any:
    """``value``, a reply ``tool`` sent, answering by ``tool``'s output schema.

    Anything but a dict is returned as it is."""
    if not isinstance(value, dict):
        return value
    shape = _SHAPES.get(tool)
    if shape is None:
        from ltspice_mcp.tools._base import ALWAYS_PRESENT

        shape = _SHAPES[tool] = _Shape([output_schema(tool)], ALWAYS_PRESENT[tool])
    return SentResult(value, shape)
