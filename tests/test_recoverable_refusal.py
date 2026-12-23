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
    "(and without `execution.simulator_seed`, which needs it)."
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
    del execution["recoverable"], execution["simulator_seed"]
    receipt = await terminal_experiment(state, request)

    (failure,) = receipt["failures"]
    assert failure["code"] == "include_unstaged"
    assert "gone.inc" in failure["message"]
    assert len(submitted) == 1
