"""A recoverable request whose case failed before its inputs could be saved.

The whole request is refused with ``recovery_input_unavailable``, which gives
the way on: the same request without the option reports each case's own cause.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_resume
from ltspice_mcp.lib.pointers import Way, way_on
from ltspice_mcp.state import SessionState
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatch,
    fake_simulator,
    terminal_experiment,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin", reason="recoverable runs are refused on macOS for another reason"
)

WAY_ON = (
    "To see each case's own cause, submit the same request without `execution.recoverable` "
    "(and without `execution.simulator_seed`, which needs it). That runs the other cases now "
    "and uses the request_id, so submit the repaired recoverable request under a new "
    "`request_id`."
)


async def test_the_refusal_says_how_to_see_each_case_s_cause_and_that_works(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    submitted = fake_simulator(monkeypatch)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )
    good = work_dir / "good.cir"
    good.write_text("* good\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n", encoding="utf-8")
    bad = work_dir / "bad.cir"
    bad.write_text("* bad\n.include gone.inc\nV1 a 0 1\n.op\n.end\n", encoding="utf-8")
    execution: dict[str, Any] = {
        "wait_s": LIVENESS_S,
        "simulator": "ngspice",
        "recoverable": True,
        "simulator_seed": 17,
    }
    request: dict[str, Any] = {
        "request_id": "recoverable",
        "circuits": [{"path": str(good)}, {"path": str(bad)}],
        "execution": execution,
    }

    result = await dispatch(state, "run_experiments", request)
    with pytest.raises(ApiCallError, match="see each case's own cause") as of_api:
        await asyncio.to_thread(lambda: SyncApi(state).run_experiments(**request))

    assert result.is_error
    data = result.structured_content
    assert data is not None
    refusal = data["error"]
    assert refusal["code"] == of_api.value.code == "recovery_input_unavailable"
    assert WAY_ON in refusal["message"]
    assert WAY_ON in str(of_api.value)
    # One bad case refuses the good one with it.
    assert submitted == []

    # What the text says to do: the same request, less the options. It keeps
    # its id, which nothing was recorded under.
    options = {name: execution.pop(name) for name in ("recoverable", "simulator_seed")}
    receipt = await terminal_experiment(state, request)

    (failure,) = receipt["failures"]
    assert failure["code"] == "include_unstaged"
    assert "gone.inc" in failure["message"]
    # The other case ran, as the text says.
    assert len(submitted) == 1

    # The cause repaired, the recoverable request again: that run holds the
    # id, and a new one is taken.
    (work_dir / "gone.inc").write_text("R1 a 0 1k\n", encoding="utf-8")
    execution.update(options)
    again = await dispatch(state, "run_experiments", request)
    assert again.structured_content is not None
    assert again.structured_content["error"]["code"] == "idempotency_conflict"
    repaired = await dispatch(
        state,
        "run_experiments",
        {**request, "request_id": "repaired", "execution": {**execution, "wait_s": 0}},
    )
    assert not repaired.is_error, repaired.structured_content
    assert repaired.structured_content is not None
    assert repaired.structured_content["completeness"]["expanded"] == 2


async def test_a_native_sample_that_cannot_be_prepared_is_refused_with_the_same_way_on(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The other place that refuses for a case's own failure. The PDK such a
    sample needs is not on every machine, so what its preparation leaves of a
    case it could not prepare is written here (``prepare_native_cases``)."""
    fake_simulator(monkeypatch)

    def fails(job: Any, _working_dir: Path, _simulator: type) -> None:
        job.cases[0].status = "failed"

    monkeypatch.setattr(experiment_resume, "prepare_native_cases", fails)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )
    deck = work_dir / "d.cir"
    deck.write_text("* d\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n", encoding="utf-8")

    result = await dispatch(
        state,
        "run_experiments",
        {
            "request_id": "native",
            "circuits": [{"path": str(deck)}],
            "execution": {"recoverable": True, "simulator": "ngspice"},
        },
    )

    assert result.structured_content is not None
    refusal = result.structured_content["error"]
    assert refusal["code"] == "recovery_input_unavailable"
    assert refusal["message"].startswith("Native preparation failed before admission. Nothing was")
    assert WAY_ON in refusal["message"]


def test_the_pointer_table_gives_the_refusal_its_way_on():
    way = way_on("recovery_input_unavailable")
    assert way is not None
    assert way[0] is Way.OWN_MESSAGE
    assert "without recoverable" in way[1]
    assert "new request_id" in way[1]
