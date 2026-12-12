"""A Python API result answers a field it left out with that field's empty value.

A reply leaves out every field that says nothing (``lib/reply_fields.py``), and
the Python API's results keep that shape. Reading such a field answers the
empty value of its declared type, so a script need not guard every read; a key
the operation never declares still raises, and the result serialises exactly
as the sent dict does.
"""

from __future__ import annotations

import asyncio
import copy
import json
import pickle
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.api._methods import ApiMethodsMixin, _CataloguedMethod
from ltspice_mcp.api._result import SentResult, _Shape, sent_result
from ltspice_mcp.lib.reply_fields import omit_silent
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import get_tools
from ltspice_mcp.tools._base import ALWAYS_PRESENT, as_sent
from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
from tests.conftest import LIVENESS_S, SyncApi, fake_simulator

pytestmark = pytest.mark.asyncio


def _rc_deck(work_dir: Path) -> Path:
    deck = work_dir / "rc.cir"
    deck.write_text(
        "* rc\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n", encoding="utf-8"
    )
    return deck


async def _verify(state: SessionState, work_dir: Path) -> dict[str, Any]:
    args = {"path": str(_rc_deck(work_dir)), "checks": ["syntax", "quality"]}
    return await asyncio.to_thread(lambda: SyncApi(state).verify_circuit(**args))


async def test_a_left_out_list_reads_as_empty(state_no_sim: SessionState, work_dir: Path):
    result = await _verify(state_no_sim, work_dir)
    assert "failures" not in result
    assert result["failures"] == []
    assert result.get("failures") == []
    # A caller's own default is still the caller's.
    assert result.get("failures", "none") == "none"
    assert "failures" not in result, "reading a left-out field must not add it"


async def test_a_misspelt_key_still_raises(state_no_sim: SessionState, work_dir: Path):
    result = await _verify(state_no_sim, work_dir)
    with pytest.raises(KeyError):
        result["failurez"]
    assert result.get("failurez") is None


async def test_the_result_serialises_as_the_sent_dict(state_no_sim: SessionState, work_dir: Path):
    result = await _verify(state_no_sim, work_dir)
    plain = json.loads(json.dumps(result))
    assert json.dumps(result) == json.dumps(plain)
    assert json.dumps(result, sort_keys=True) == json.dumps(plain, sort_keys=True)
    assert repr(result) == repr(plain)
    assert result == plain
    assert list(result) == list(plain)
    assert len(result) == len(plain)
    assert type(dict(result)) is dict
    assert type(result.copy()) is dict


def _run_args(work_dir: Path, request_id: str) -> dict[str, Any]:
    deck = work_dir / "op.cir"
    deck.write_text("* deck\nV1 in 0 1\nR1 in 0 1k\n.op\n.end\n", encoding="utf-8")
    return {
        "request_id": request_id,
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
    }


async def test_a_run_row_answers_its_left_out_assignments(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A run with no sweep has no assignments; every route that hands a run
    row to a script answers the left-out field the same way."""
    fake_simulator(monkeypatch)
    arguments = _run_args(work_dir, "absent-assignments")
    # The run itself goes on this test's loop, which outlives it; each API
    # call below runs on a loop of its own.
    ran = await handle_run_experiments(
        RunExperimentsInput.model_validate(arguments), state_with_sim
    )
    assert ran.structured_content is not None
    assert ran.structured_content["status"] == "completed", ran.structured_content
    api = SyncApi(state_with_sim)
    # The same request again replays the finished job's receipt.
    receipt = await asyncio.to_thread(lambda: api.run_experiments(**arguments))
    job_id = receipt["job_id"]
    status = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id))
    waited = await asyncio.to_thread(lambda: api.wait(job_id, wait_s=LIVENESS_S))
    raw = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id, raw_page=True))
    for result in (receipt, status, waited, raw):
        rows = result["runs"]["items"]
        assert rows
        for row in rows:
            assert "assignments" not in row
            assert row["assignments"] == {}
            assert row.get("assignments") == {}
            with pytest.raises(KeyError):
                row["assignmentz"]


async def test_an_error_payload_answers_its_left_out_fields(state_no_sim: SessionState):
    with pytest.raises(ApiCallError) as caught:
        await asyncio.to_thread(
            lambda: SyncApi(state_no_sim).jobs(action="status", job_id="no-such-job")
        )
    payload = caught.value.payload
    assert "observations" not in payload
    assert payload["observations"] == []
    assert payload.get("observations") == []
    with pytest.raises(KeyError):
        payload["observationz"]


def _other_form(key: str, action: str) -> str:
    return re.escape(
        f"{key!r} belongs to another form of this result. This one is the form with "
        f"action={action!r}; its fields are "
    )


async def test_a_jobs_result_answers_only_its_own_actions_fields(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Through the API's own wrapping: a result, a raw page and an error payload
    each answer the fields of their action, and another action's field raises
    instead of reading as empty."""
    fake_simulator(monkeypatch)
    arguments = _run_args(work_dir, "own-form")
    ran = await handle_run_experiments(
        RunExperimentsInput.model_validate(arguments), state_with_sim
    )
    assert ran.structured_content is not None
    job_id = ran.structured_content["job_id"]
    api = SyncApi(state_with_sim)
    runs = await asyncio.to_thread(lambda: api.jobs(action="runs", job_id=job_id))
    assert runs["runs"]["items"]
    with pytest.raises(KeyError, match=_other_form("artifacts", "runs")):
        runs["artifacts"]
    status = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id))
    assert status["runs"]["items"]
    with pytest.raises(KeyError, match=_other_form("timed_out", "status")):
        status["timed_out"]
    # A test of the field that does not index it answers as before.
    assert status.get("timed_out") is None
    assert "timed_out" not in status
    raw = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id, raw_page=True))
    with pytest.raises(KeyError, match=_other_form("timed_out", "status")):
        raw["timed_out"]
    with pytest.raises(ApiCallError) as caught:
        await asyncio.to_thread(lambda: api.jobs(action="status", job_id="no-such-job"))
    payload = caught.value.payload
    assert payload["action"] == "status"
    assert payload["error"]
    waited = await asyncio.to_thread(lambda: api.wait(job_id, wait_s=LIVENESS_S))
    assert waited["timed_out"] is False
    for key in ("timed_out", "circuits"):
        with pytest.raises(KeyError, match=_other_form(key, "status")):
            payload[key]


# --- Guards over every catalogued operation -----------------------------------


def _catalogued() -> dict[str, _CataloguedMethod]:
    return {
        name: method
        for name, method in vars(ApiMethodsMixin).items()
        if isinstance(method, _CataloguedMethod)
    }


def _parts(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The schemas and every branch inside them."""
    out: list[dict[str, Any]] = []
    for schema in schemas:
        out.append(schema)
        for keyword in ("oneOf", "anyOf", "allOf"):
            out.extend(_parts(schema.get(keyword, [])))
    return out


def _declared(parts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    fields: dict[str, list[dict[str, Any]]] = {}
    for part in parts:
        for name, sub in part.get("properties", {}).items():
            fields.setdefault(name, []).append(sub)
    return fields


def _kinds(parts: list[dict[str, Any]]) -> set[str]:
    kinds: set[str] = set()
    for part in parts:
        declared = part.get("type")
        kinds.update([declared] if isinstance(declared, str) else declared or [])
    return kinds - {"null"}


def _of_kind(value: Any, kinds: set[str]) -> bool:
    """Whether ``value`` is of the one kind the schema declares, or None where
    it declares none or several."""
    kind = {frozenset({"array"}): list, frozenset({"object"}): dict, frozenset({"boolean"}): bool}
    expected = kind.get(frozenset(kinds))
    return (
        value is None
        if expected is None
        else type(value) is expected or (expected is dict and isinstance(value, dict))
    )


def _nested(path: tuple[str | None, ...]) -> Any:
    """A value holding one empty object at ``path``; None steps into a row."""
    value: Any = {}
    for step in reversed(path):
        value = [value] if step is None else {step: value}
    return value


def _at(value: Any, path: tuple[str | None, ...]) -> Any:
    for step in path:
        value = value[0] if step is None else value[step]
    return value


def _check_node(
    tool: str, path: tuple[str | None, ...], parts: list[dict[str, Any]], depth: int
) -> int:
    """Every field declared at ``path`` answers, when left out, a value of its
    declared kind that the reply rule itself leaves out, and a kept field
    raises; returns how many fields were checked."""
    kept = ALWAYS_PRESENT[tool]
    node = _at(sent_result(_nested(path), tool), path)
    assert isinstance(node, SentResult), (tool, path)
    checked = 0
    for name, subs in _declared(parts).items():
        sub_parts = _parts(subs)
        kinds = _kinds(sub_parts)
        assert name not in node
        checked += 1
        if name in kept:
            # The rule never leaves a kept field out: its absence means
            # something else, so it is not answered.
            with pytest.raises(KeyError):
                node[name]
            assert node.get(name) is None
            if kept[name].data:
                continue
        else:
            value = node[name]
            assert omit_silent({name: value}, kept) == {}, (tool, path, name, value)
            assert _of_kind(value, kinds), (tool, path, name, value)
            assert node.get(name) == value, (tool, path, name)
        if depth == 0:
            continue
        if kinds == {"object"}:
            checked += _check_node(tool, (*path, name), sub_parts, depth - 1)
        rows = _parts([s["items"] for s in sub_parts if isinstance(s.get("items"), dict)])
        if kinds == {"array"} and _declared(rows):
            checked += _check_node(tool, (*path, name, None), rows, depth - 1)
    with pytest.raises(KeyError):
        node["no such field"]
    return checked


@pytest.mark.parametrize("tool", sorted(_catalogued()))
async def test_every_declared_field_answers_its_empty_value(tool: str):
    """At the top level, in nested objects and in rows, by the operation's own
    output schema, so a field a schema gains later is covered with no list here."""
    schema = get_tools()[1][tool].definition.output_schema
    assert schema is not None
    checked = _check_node(tool, (), _parts([schema]), depth=4)
    assert checked > len(schema.get("properties", {}))


async def test_a_field_of_the_results_own_form_answers():
    """``jobs`` declares its fields per action, in branches: ``timed_out`` is the
    ``wait`` form's, so a wait result answers it left out. Guards the narrowing
    against keeping the wrong branch, which would make this raise."""
    schema = get_tools()[1]["jobs"].definition.output_schema
    assert schema is not None
    assert "timed_out" not in schema["properties"]
    result = sent_result({"action": "wait"}, "jobs")
    assert result["timed_out"] is False
    assert result.get("timed_out") is False


_RUNS_FIELDS = (
    "action, outcome, observations, warnings, failures, hint, error, cut, runs, job_id, "
    "request_id, status, simulator, simulator_notes, dialect, progress, runs_not_shown"
)


@pytest.mark.parametrize(
    ("tool", "value", "path", "key", "message"),
    [
        pytest.param(
            "jobs",
            {"action": "runs"},
            (),
            "artifacts",
            "'artifacts' belongs to another form of this result. This one is the form "
            f"with action='runs'; its fields are {_RUNS_FIELDS}.",
            id="another-actions-field",
        ),
        pytest.param(
            "jobs",
            {"action": "runs"},
            (),
            "resumed",
            "'resumed' belongs to another form of this result. This one is the form "
            f"with action='runs'; its fields are {_RUNS_FIELDS}.",
            id="another-actions-kept-field",
        ),
        pytest.param(
            "edit_schematic",
            {"views": {"preexisting": {"items": [{"kind": "label_only_pin", "ref": "R1"}]}}},
            ("views", "preexisting", "items", 0),
            "message",
            "'message' belongs to another form of this result. This one is the form "
            "with kind='label_only_pin'; its fields are kind, ref, pin, net, x, y.",
            id="a-nested-rows-other-form",
        ),
    ],
)
async def test_a_field_of_another_form_raises_naming_the_form(
    tool: str, value: dict[str, Any], path: tuple[Any, ...], key: str, message: str
):
    """A field only another form declares is not this result's to answer: an
    empty value there would be an answer to a question the result cannot
    answer."""
    node: Any = sent_result(value, tool)
    for step in path:
        node = node[step]
    with pytest.raises(KeyError) as caught:
        node[key]
    assert type(caught.value) is KeyError
    assert caught.value.args[0] == message, caught.value.args
    assert node.get(key) is None
    assert node.get(key, "mine") == "mine"
    assert key not in node


@pytest.mark.parametrize(
    "value", [{}, {"action": "no-such-action"}], ids=["no-action", "an-action-no-form-has"]
)
async def test_a_value_of_no_one_form_answers_by_every_form(value: dict[str, Any]):
    """A value that carries no ``action``, or one every branch excludes, is of no
    one form, so it answers by them all. Guards against reading a missing
    discriminator as excluding a branch, and against narrowing to no branch."""
    result = sent_result(value, "jobs")
    assert result["timed_out"] is False
    assert result["artifacts"] == []
    with pytest.raises(KeyError) as caught:
        result["timed_outt"]
    assert caught.value.args == ("timed_outt",)


async def test_a_discriminator_matches_with_its_type():
    """JSON equality compares the type: ``1`` is not the form whose ``ok`` is
    ``true``, so a value carrying it is of no one form and answers by both."""
    schema = {
        "type": "object",
        "oneOf": [
            {"properties": {"ok": {"const": True}, "data": {"type": "object"}}},
            {"properties": {"ok": {"const": False}, "error": {"type": "object"}}},
        ],
    }
    assert SentResult({"ok": 1}, _Shape([schema], {}))["error"] == {}
    with pytest.raises(
        KeyError, match=re.escape("the form with ok=True; its fields are ok, data.")
    ):
        SentResult({"ok": True}, _Shape([schema], {}))["error"]


_TWO_LISTS = {
    "type": "object",
    "allOf": [
        {
            "oneOf": [
                {"properties": {"action": {"const": "x"}, "xf": {"type": "string"}}},
                {"properties": {"action": {"const": "y"}, "yf": {"type": "string"}}},
            ]
        },
        {
            "oneOf": [
                {"properties": {"kind": {"enum": ["a", "b"]}, "af": {"type": "string"}}},
                {"properties": {"kind": {"enum": ["c"]}, "cf": {"type": "string"}}},
            ]
        },
    ],
}


@pytest.mark.parametrize(
    ("value", "key", "form"),
    [
        ({"action": "x"}, "yf", "action='x'; its fields are action, xf, kind, af, cf."),
        ({"kind": "b"}, "cf", "kind='b'; its fields are action, xf, yf, kind, af."),
    ],
    ids=["by-the-const-it-carries", "by-the-enum-it-carries"],
)
async def test_a_form_is_named_by_what_the_value_carries(
    value: dict[str, Any], key: str, form: str
):
    """A form is named by the discriminators the value carries, not by those of
    a list it was not narrowed by, and by an ``enum`` where no ``const`` names it."""
    with pytest.raises(KeyError) as caught:
        SentResult(value, _Shape([_TWO_LISTS], {}))[key]
    assert caught.value.args == (
        f"{key!r} belongs to another form of this result. This one is the form with {form}",
    )


@pytest.mark.parametrize(
    "entry",
    [
        {"index": 0, "kind": "results", "ok": True, "data": {}},
        {"index": 0, "kind": "components", "ok": False, "data": {}},
    ],
    ids=["another-query-kind", "a-failed-query"],
)
async def test_an_inspect_entry_answers_data_fields_of_every_query_kind(entry: dict[str, Any]):
    """``inspect`` declares one ``data`` object for every query kind and for a
    failed query, so its schema holds no forms to narrow by: an entry answers
    every kind's data field, as before. A schema that splits the entry into
    forms changes this answer, and this test with it."""
    result = sent_result({"results": [entry]}, "inspect")
    data = result["results"][0]["data"]
    assert data["components"] == []
    assert data["signals"] == []


def _forms_at(
    parts: list[dict[str, Any]],
) -> Iterator[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Each ``oneOf``/``anyOf`` list among ``parts``, with the parts outside it."""
    for part in parts:
        for keyword in ("oneOf", "anyOf"):
            if keyword in part:
                yield part[keyword], [p for p in parts if p not in _parts(part[keyword])]


# Form branches the schema leaves open to other properties.
_OPEN_FORMS = {("edit_schematic", ("views", "preexisting", "items", None), "label_only_pin")}


@pytest.mark.parametrize("tool", sorted(_catalogued()))
async def test_each_form_answers_its_fields_as_the_mcp_reply_carries_them(tool: str):
    """For every branch with a ``const`` discriminator, the fields a value of it
    answers without naming another form are exactly the shared fields and that
    branch's, which a closed branch is all an MCP reply of it may carry. A tool
    with no such branch today checks nothing; its case covers a form it gains."""
    schema = get_tools()[1][tool].definition.output_schema
    assert schema is not None
    checked = 0
    for path, parts in _object_nodes(_parts([schema]), ()):
        everything = set(_declared(parts))
        for branches, shared in _forms_at(parts):
            for branch in branches:
                consts = {
                    name: sub["const"]
                    for name, sub in branch.get("properties", {}).items()
                    if "const" in sub
                }
                if not consts:
                    continue
                # A discriminator the reply rule would drop would leave the
                # value of every form.
                for name, const in consts.items():
                    assert const not in ([], {}, False, None, "") or name in ALWAYS_PRESENT[tool]
                own = set(_declared(shared + _parts([branch])))
                label = "/".join(map(str, consts.values()))
                if (tool, path, label) not in _OPEN_FORMS:
                    assert branch.get("additionalProperties") is False, (tool, path, label)
                value = _nested(path)
                _at(value, path).update(consts)
                node = _at(sent_result(value, tool), path)
                for name in sorted(everything):
                    try:
                        node[name]
                    except KeyError as error:
                        other = str(error.args[0]).startswith(f"{name!r} belongs to another form")
                    else:
                        other = False
                    assert other is (name not in own), (tool, path, label, name)
                checked += 1
    if tool in {"jobs", "edit_schematic"}:
        assert checked, f"{tool} declares no forms"


async def test_an_implied_sub_answer_reads_as_the_answer_that_implies_it():
    """A sub-answer is left out when the overall answer beside it implies it
    (``IMPLIED``): an equivalent comparison is structurally equivalent too."""
    schema = get_tools()[1]["verify_circuit"].definition.output_schema
    assert schema is not None
    paths = [
        path
        for path, parts in _object_nodes(_parts([schema]), ())
        if {"equivalent", "structurally_equivalent"} <= set(_declared(parts))
    ]
    assert paths, "verify_circuit no longer declares a comparison"
    for path in paths:
        value = _nested(path)
        _at(value, path)["equivalent"] = True
        node = _at(sent_result(value, "verify_circuit"), path)
        assert node["structurally_equivalent"] is True
        assert node["directives_equivalent"] is True
        _at(value, path)["equivalent"] = False
        node = _at(sent_result(value, "verify_circuit"), path)
        # Kept beside any other verdict, so its absence there is not answered.
        with pytest.raises(KeyError):
            node["structurally_equivalent"]
        # The rule leaves the sub-answer out only beside ``equivalent: true``
        # itself, not beside a value equal to it.
        _at(value, path)["equivalent"] = 1
        node = _at(sent_result(value, "verify_circuit"), path)
        with pytest.raises(KeyError):
            node["structurally_equivalent"]


async def test_an_implied_sub_answer_is_answered_only_where_it_is_declared():
    schema = get_tools()[1]["run_experiments"].definition.output_schema
    assert schema is not None
    assert "structurally_equivalent" not in schema["properties"]
    with pytest.raises(KeyError):
        sent_result({"equivalent": True}, "run_experiments")["structurally_equivalent"]


async def test_a_kept_field_left_out_is_not_answered():
    """``export.diff_vs_prior`` is kept: empty says nothing changed, absent says
    there was no previous export. An absent one must not read as "nothing
    changed"."""
    assert "diff_vs_prior" in ALWAYS_PRESENT["verify_circuit"]
    export = sent_result({"export": {"path": "x.net"}}, "verify_circuit")["export"]
    with pytest.raises(KeyError):
        export["diff_vs_prior"]
    assert export.get("diff_vs_prior") is None
    assert export.get("diff_vs_prior", "no prior") == "no prior"


async def test_pickle_and_deepcopy_give_plain_dicts():
    result = sent_result({"runs": {"items": [{"case_id": "a"}]}}, "run_experiments")
    for copied in (copy.deepcopy(result), pickle.loads(pickle.dumps(result, protocol=0))):
        assert copied == result
        assert type(copied) is dict
        assert type(copied["runs"]) is dict
        assert type(copied["runs"]["items"][0]) is dict
    assert type(copy.copy(result)) is dict


def _object_nodes(
    parts: list[dict[str, Any]], path: tuple[str | None, ...], depth: int = 4
) -> Iterator[tuple[tuple[str | None, ...], list[dict[str, Any]]]]:
    yield path, parts
    if depth == 0:
        return
    for name, subs in _declared(parts).items():
        sub_parts = _parts(subs)
        kinds = _kinds(sub_parts)
        if kinds == {"object"}:
            yield from _object_nodes(sub_parts, (*path, name), depth - 1)
        rows = _parts([s["items"] for s in sub_parts if isinstance(s.get("items"), dict)])
        if kinds == {"array"} and _declared(rows):
            yield from _object_nodes(rows, (*path, name, None), depth - 1)


def _returning(name: str, value: Any) -> _CataloguedMethod:
    def operation(*_args: Any, **_kwargs: Any) -> Any:
        if isinstance(value, BaseException):
            raise value
        return value

    operation.__name__ = name
    return _CataloguedMethod(operation)


@pytest.mark.parametrize("tool", sorted(_catalogued()))
@pytest.mark.parametrize("raw_page", [False, True])
@pytest.mark.reply_stand_in("each operation, with a result and an error payload of one field")
async def test_no_catalogued_result_leaves_run_as_a_plain_dict(tool: str, raw_page: bool):
    """Every catalogued operation is a registered tool with an output schema,
    and ``_run`` hands back its result and its error payload wrapped."""
    assert tool in get_tools()[1]
    kwargs = {"raw_page": True} if raw_page else {}
    result = _returning(tool, {"outcome": "ok"})._run(as_sent, (), kwargs)
    assert type(result) is SentResult
    error = ApiCallError("refused", payload={"outcome": "error"})
    with pytest.raises(ApiCallError) as caught:
        _returning(tool, error)._run(as_sent, (), kwargs)
    assert type(caught.value.payload) is SentResult


async def test_the_catalogued_operations_are_the_six_tools():
    assert set(_catalogued()) == {
        "run_experiments",
        "jobs",
        "analyze_results",
        "inspect",
        "edit_schematic",
        "verify_circuit",
    }
