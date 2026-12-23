"""Which rule an id names (``rule_ids.rules_named``), asked the same by
``run_experiments``' ``suppress``, the lint, a run's circuit checks,
``verify_circuit`` and ``inspect(kind="reference")``.

``verify_circuit`` writes a lint rule's id with ``_`` where a run writes
``-``, and reports two lint rules' facts under ids of its own. An id copied
from either reply drops the rule; any other text is refused before the run,
unless a recorded job already answers the request.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import shutil
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiValidationError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import lint_rules, sheet_findings
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import experiments
from ltspice_mcp.tools.reference_index import search_branches
from tests._source_scan import modules, scopes
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatch,
    dispatched,
    fake_simulator,
    needs_controlled_startup,
    terminal_experiment,
)
from tests.test_resume_surface import _fail_second_case
from tests.test_resume_surface import _state as recovery_state
from tests.test_rule_remedies import DECK_CHECK_RULES

#: A deck ``temp-as-param`` blocks: ``.param temp`` sets no temperature.
TEMP_AS_PARAM = "* t\n.param temp=50\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n"
#: One parameter twice on an instance card, and a node with one connection.
TWICE_AND_LOOSE = (
    "* t\nV1 a 0 1\nR1 a 0 1k\nX1 a loose part k=1 k=2\n"
    ".subckt part p q\nR1 p q 1k\n.ends part\n.op\n.end\n"
)


def _session(config: ServerConfig) -> SessionState:
    return SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )


@pytest.fixture
def state(config: ServerConfig, monkeypatch: pytest.MonkeyPatch) -> SessionState:
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "kiltpsa")
    return _session(config)


def _request(deck: Path, *suppress: str, request_id: str = "ids") -> dict[str, Any]:
    return {
        "request_id": request_id,
        "circuits": [{"path": str(deck)}],
        "execution": {"wait_s": LIVENESS_S},
        "suppress": list(suppress),
    }


def _deck(folder: Path, text: str) -> Path:
    path = folder / "d.cir"
    path.write_text(text, encoding="utf-8")
    return path


def _reported(receipt: dict[str, Any]) -> set[str]:
    """Every rule a run's reply gives a finding of."""
    return {
        finding["rule_id"]
        for found in (*receipt.get("lint", []), receipt.get("circuit_checks", {}))
        for finding in found.get("findings", [])
    }


async def test_the_id_verify_circuit_gives_drops_the_rule_a_run_blocks_on(
    config: ServerConfig, state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The id is copied from the check's own finding, and passed to the tool
    and to the Python API."""
    submitted = fake_simulator(monkeypatch)
    deck = _deck(work_dir, TEMP_AS_PARAM)
    verified = await dispatched(state, "verify_circuit", path=str(deck), checks=["preflight"])
    (reported,) = {f["rule_id"] for f in verified["findings"] if f["severity"] == "error"}
    assert reported == "temp_as_param"

    refused = await terminal_experiment(state, _request(deck))
    assert "temp-as-param" in _reported(refused)
    assert submitted == []

    receipt = await terminal_experiment(state, _request(deck, reported, request_id="tool"))
    assert len(submitted) == 1
    # A session of its own, since a session's runs belong to one event loop,
    # and no wait, since each call SyncApi makes runs a loop of its own.
    of_api = await asyncio.to_thread(
        lambda: SyncApi(_session(config)).run_experiments(
            **_request(deck, reported, request_id="api"), wait=False
        )
    )
    for answer in (receipt, of_api):
        # A blocked circuit is a failure of the reply (``lint_blocked``).
        assert "failures" not in answer
        assert "temp-as-param" not in _reported(answer)


@pytest.mark.parametrize(
    ("given", "dropped"),
    [
        # A fact verify_circuit reports under an id of its own.
        ("duplicate_parameter", "duplicate-param"),
        ("duplicate-param", "duplicate-param"),
        ("dangling_node", "dangling_node"),
    ],
)
async def test_an_id_drops_the_one_rule_it_names(
    given: str,
    dropped: str,
    state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_simulator(monkeypatch)
    deck = _deck(work_dir, TWICE_AND_LOOSE)
    whole = _reported(await terminal_experiment(state, _request(deck)))
    assert whole >= {"duplicate-param", "dangling_node"}

    less = _reported(await terminal_experiment(state, _request(deck, given, request_id="less")))

    assert less == whole - {dropped}


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ("temp_as_parm", "'temp_as_parm' names no rule. Did you mean 'temp-as-param'?"),
        # Texts no reply reports a rule by, though the words are a rule's.
        ("Temp-As-Param", "'Temp-As-Param' names no rule. Did you mean 'temp-as-param'?"),
        ("temp as param", "'temp as param' names no rule. Did you mean 'temp-as-param'?"),
        ("dangling-node", "'dangling-node' names no rule. Did you mean 'dangling_node'"),
        # None is close, so none is offered.
        ("nonsense", "'nonsense' names no rule. An entry is"),
        # A refusal of staging, which no suppression lets past.
        ("include_unstaged", "'include_unstaged' names no rule."),
    ],
)
async def test_an_id_of_no_rule_is_refused_before_the_run(
    given: str,
    said: str,
    state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    submitted = fake_simulator(monkeypatch)
    deck = _deck(work_dir, TEMP_AS_PARAM)
    request = _request(deck, "temp-as-param", given)

    result = await dispatch(state, "run_experiments", request)
    with pytest.raises(ApiValidationError, match="names no rule") as of_api:
        await asyncio.to_thread(lambda: SyncApi(state).run_experiments(**request))

    assert result.is_error
    data = result.structured_content
    assert data is not None and data["code"] == "invalid_arguments"
    assert said in data["error"]
    assert said in str(of_api.value)
    # The good id beside it is not what is refused.
    assert "'temp-as-param' names" not in data["error"]
    assert submitted == []


RULE_IDS = [*lint_rules.RULES_BY_ID, *sheet_findings.RULES, *DECK_CHECK_RULES]


async def test_suppress_and_the_reference_take_every_id_of_every_rule(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Each rule by the id a run and by the id ``verify_circuit`` writes: one
    request takes them all, and the reference finds that rule by each."""
    submitted = fake_simulator(monkeypatch)
    wrong, every = [], set()
    for rule_id in RULE_IDS:
        spellings = {rule_id, rule_id.replace("-", "_")}
        if rule_id in lint_rules.REPORTED_ELSEWHERE_AS:
            spellings.add(lint_rules.REPORTED_ELSEWHERE_AS[rule_id])
        every |= spellings
        for spelling in spellings:
            found = [e.name for e in search_branches(spelling, limit=5)[0] if e.family == "rule"]
            if rule_id not in found:
                wrong.append((rule_id, spelling, found))
    assert not wrong

    receipt = await terminal_experiment(
        state, _request(_deck(work_dir, TEMP_AS_PARAM), *sorted(every))
    )
    assert _reported(receipt) == set()
    assert len(submitted) == 1


@pytest.mark.parametrize("given", ["include_unstaged", "temp-as-parm", "nonsense"])
def test_the_reference_gives_no_rule_for_an_id_suppress_refuses(given: str):
    assert [e.name for e in search_branches(given, limit=5)[0] if e.family == "rule"] == []


def test_the_reference_takes_a_rule_s_id_as_words_where_suppress_does_not():
    """The two differ on purpose: a reference query is words, and an entry of
    ``suppress`` is an id copied from a reply."""
    found = [e.name for e in search_branches("Temp as param", limit=5)[0] if e.family == "rule"]
    assert found == ["temp-as-param"]


def _as_an_earlier_version_took_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """An earlier version recorded a job whatever ``suppress`` held."""
    monkeypatch.setattr(experiments, "rules_named", lambda code: frozenset({code}))


async def test_a_recorded_request_with_an_id_of_no_rule_is_replayed(
    config: ServerConfig, state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The refusal is for a new job. The request that made a recorded one still
    finds it, through the tool and the Python API, in a later session."""
    submitted = fake_simulator(monkeypatch)
    request = _request(_deck(work_dir, TWICE_AND_LOOSE), "nonsense")
    with monkeypatch.context() as earlier:
        _as_an_earlier_version_took_it(earlier)
        recorded = await terminal_experiment(state, request)

    replay = await dispatch(_session(config), "run_experiments", request)
    of_api = await asyncio.to_thread(lambda: SyncApi(_session(config)).run_experiments(**request))
    read = await dispatched(_session(config), "jobs", action="status", job_id=recorded["job_id"])

    assert not replay.is_error and replay.structured_content is not None
    for answer in (replay.structured_content, of_api):
        assert answer["replayed"] is True
        assert answer["job_id"] == recorded["job_id"]
    assert read["job_id"] == recorded["job_id"]
    assert read["status"] == "completed"
    # The same id on another request is no recorded work.
    new = await dispatch(_session(config), "run_experiments", {**request, "request_id": "new"})
    assert new.is_error
    assert len(submitted) == 1


@needs_controlled_startup
@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
async def test_a_recorded_recoverable_job_with_an_id_of_no_rule_is_resumed(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Its failed case is run again by a session that refuses the id anew."""
    submissions = _fail_second_case(monkeypatch)
    deck = _deck(work_dir, "* t\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n")
    request = {
        **_request(deck, "nonsense"),
        "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
        "execution": {"recoverable": True, "wait_s": LIVENESS_S},
    }
    first = recovery_state(work_dir)
    with monkeypatch.context() as earlier:
        _as_an_earlier_version_took_it(earlier)
        parent = await terminal_experiment(first, request)
    assert parent["status"] == "completed_with_failures"
    await first.settled()

    later = recovery_state(work_dir)
    replay = await dispatched(later, "run_experiments", **request)
    assert (replay["replayed"], replay["job_id"]) == (True, parent["job_id"])
    resumed = await dispatched(
        later,
        "jobs",
        action="resume",
        job_id=parent["job_id"],
        resume_request_id="again",
        control_token=replay["control_token"],
        retry_failed=True,
        wait_s=LIVENESS_S,
    )

    assert resumed["status"] == "completed", resumed
    assert len(submissions) == 3


def test_only_the_owner_of_rule_ids_rewrites_their_separators():
    """An id read back by swapping ``-`` and ``_`` is a second reader of its
    spellings. The two in ``lint_rules`` are the writer and
    ``lint_rule_of``, whose callers Ruff holds to the ones that need the one
    rule whose remedy a finding gets; the others rewrite no id."""
    swaps = {
        f"{module}:{scope}"
        for module, tree in modules().items()
        for scope, nodes in scopes(tree)
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"replace", "translate", "maketrans"}
        and [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
        in (["-", "_"], ["_", "-"])
    }
    assert swaps == {
        "lib/lint_rules.py:finding_rule_id",
        "lib/lint_rules.py:lint_rule_of",
        "lib/raw_decode.py:_prepared_plot",
        "lib/plot_html.py:_theme_variables",
        "lib/plot_svg.py:_Canvas.text",
    }
