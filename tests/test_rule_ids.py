"""Which rule an id names (``rule_ids.rules_named``), asked the same by
``run_experiments``' ``suppress``, the lint, a run's circuit checks,
``verify_circuit`` and ``inspect(kind="reference")``.

``verify_circuit`` writes a lint rule's id with ``_`` where a run writes
``-``, and reports two lint rules' facts under ids of its own. An id copied
from either reply drops the rule; an id of no rule is refused before the run.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiValidationError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import lint_rules, sheet_findings
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import RunExperimentsInput
from ltspice_mcp.tools.reference_index import search_branches
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatch,
    dispatched,
    fake_simulator,
    terminal_experiment,
)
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
        # A circuit check, in the spelling a lint rule has.
        ("dangling-node", "dangling_node"),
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


def _takes(rule_id: str) -> bool:
    request = {"request_id": "x", "circuits": [{"path": "d.cir"}], "suppress": [rule_id]}
    try:
        RunExperimentsInput.model_validate(request)
    except ValidationError:
        return False
    return True


def test_suppress_and_the_reference_take_every_id_of_every_rule():
    """Each rule by the id a run and by the id ``verify_circuit`` writes: the
    request takes it, and the reference's first answer is that rule."""
    wrong = []
    for rule_id in RULE_IDS:
        spellings = {rule_id, rule_id.replace("-", "_")}
        if rule_id in lint_rules.REPORTED_ELSEWHERE_AS:
            spellings.add(lint_rules.REPORTED_ELSEWHERE_AS[rule_id])
        for spelling in spellings:
            found = [e.name for e in search_branches(spelling, limit=5)[0] if e.family == "rule"]
            if not _takes(spelling) or rule_id not in found:
                wrong.append((rule_id, spelling, found))
    assert not wrong


@pytest.mark.parametrize("given", ["include_unstaged", "temp-as-parm", "preflight"])
def test_suppress_and_the_reference_agree_on_an_id_of_no_rule(given: str):
    assert not _takes(given)
    assert [e.name for e in search_branches(given, limit=5)[0] if e.family == "rule"] == []
