"""What the installed ngspice does with a ``.step`` card.

ngspice has no ``.step``. The lint rule ``step-ngspice``, the guide, the
capability table and the documents say what the builds measured here do with
the card and name those builds. CI runs this on Linux and on Windows, whose
ngspice builds differ. A build that is not in :data:`MEASURED` is one the text
says is not checked, and nothing is asserted of it.
"""

from __future__ import annotations

import dataclasses
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import capabilities, guide
from ltspice_mcp.lib.lint_rules import RULES_BY_ID
from ltspice_mcp.state import SessionState
from tests.conftest import LIVENESS_S, terminal_experiment

ROOT = Path(__file__).resolve().parents[1]

#: The builds measured, and the line of the log each one stops on.
MEASURED = {
    "ngspice-42": "unimplemented dot command '.step'",
    "ngspice-45": "unimplemented dot command '.step'",
    "ngspice-47": "unimplemented dot command '.step'",
}

DECK = "* step\n.param r=1k\nV1 a 0 1\nR1 a 0 {r}\n.step param r 1k 3k 1k\n.op\n.end\n"


def _installed() -> str:
    out = subprocess.run(
        ["ngspice", "-v"], capture_output=True, text=True, timeout=60, check=False
    ).stdout
    match = re.search(r"ngspice-\d+", out)
    assert match is not None, out
    return match.group(0)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@pytest.mark.parametrize("mode", ["kiltpsa", "hsa"])
async def test_a_run_of_a_deck_with_a_step_card_fails_with_no_results(
    mode: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    build = _installed()
    print(f"ngspice that ran: {build}")
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", mode)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice"), available={"ngspice": NGspiceSimulator}
    )
    deck = work_dir / "step.cir"
    deck.write_text(DECK, encoding="utf-8")

    receipt = await terminal_experiment(
        state,
        {
            "request_id": f"step-{mode}",
            "circuits": [{"path": str(deck)}],
            "execution": {"wait_s": LIVENESS_S},
        },
    )

    print(f"the run: {receipt['status']}, {receipt['progress']}, {receipt.get('failures')}")
    # The rule is a warning: it does not stop the run.
    (found,) = (f for f in receipt["lint"][0]["findings"] if f["rule_id"] == "step-ngspice")
    assert found["severity"] == "warning"
    assert "skipped" not in receipt["progress"]
    if build not in MEASURED:
        pytest.skip(f"{build} is not one of the builds the text speaks for")
    assert receipt["status"] == "completed_with_failures"
    assert "produced" not in receipt["progress"]
    (failure,) = receipt["failures"]
    assert MEASURED[build] in failure["message"]


def _said() -> dict[str, str]:
    """What each place that speaks of the card says of it."""
    ngspice = capabilities.entry("ngspice", "native_sweeps")
    assert ngspice is not None and ngspice.reason is not None
    surface = (ROOT / "docs" / "design" / "mcp_surface.md").read_text(encoding="utf-8")
    design = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    (row,) = (line for line in surface.splitlines() if line.startswith("| `step-ngspice` |"))
    (line,) = (line for line in design.splitlines() if "`.step` card" in line)
    body = guide.read("ngspice")
    start = body.index("on a `.step` line")
    return {
        "the rule": RULES_BY_ID["step-ngspice"].remedy or "",
        "the capability table": ngspice.reason,
        "the rule table": row,
        "the design principles": line,
        "the guide": " ".join(body[start - 60 : start + 220].split()),
    }


def test_every_place_names_the_builds_measured_and_no_other():
    for place, text in _said().items():
        assert set(re.findall(r"ngspice-\d+", text)) == MEASURED.keys(), place
        assert "other builds are not checked" in text, place
        assert "stop" in text and "ignore" not in text, place
