"""verify_circuit(in_ltspice=True): the checked file opened in the user's LTspice.

After an assistant builds or changes a sheet, the person has to find it and
open it to look. Asked to, the server opens it in the LTspice window that is
already running and puts it in front, and starts LTspice when none is (the
stand-in for that start is ``FakeStart``). These go through the real handler
against the stand-in bridge (``tests/fake_ltspice_bridge.py``, replayed
against a recording of LTspice 26.1.1 in ``test_ltspice_bridge.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.lib import ltspice_window
from ltspice_mcp.lib.ltspice_window import OpenWindows
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import verify
from ltspice_mcp.tools._base import difference_in_full
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit
from tests._ltspice_window import (
    PID,
    STARTED_PID,
    FakeStart,
    LeavingBridges,
    a_window,
    as_ltspice_reads,
    follow_open_window_referral,
    left_out_of,
    lost_of,
    put_windows,
    read_world,
    recorded_open,
    sha256_ltspice_shows,
)


def window_of(world: Path) -> dict[str, Any]:
    return read_world(world)["windows"][0]


def one_window(state: SessionState, world: Path, designs: dict[str, str] | None = None) -> None:
    put_windows(state, world, [a_window(designs)])


async def check(state: SessionState, path: Path, **arguments: Any) -> dict[str, Any]:
    result = await handle_verify_circuit(
        VerifyCircuitInput(path=str(path), checks=["layout"], **arguments), state
    )
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(verify._OUTPUT_SCHEMA).validate(data)
    return data


async def test_the_sheet_is_opened_in_the_window_and_put_in_front(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    one_window(asc_state, world)

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": True,
        "path": str(asc_file),
        "pid": PID,
        "version": "26.1.1",
    }
    window = window_of(world)
    assert list(window["designs"]) == [str(asc_file)]
    assert window["active"] == str(asc_file)
    assert data["hint"].endswith("In front in LTspice.")
    # The checks are made all the same.
    assert data["checks_run"] == ["layout"]


async def test_the_check_is_answered_while_its_bridge_is_still_leaving(
    asc_state: SessionState, asc_file: Path, tmp_path: Path, leaving_bridges: LeavingBridges
):
    put_windows(asc_state, tmp_path / "world.json", [a_window()], lingers=leaving_bridges.port)

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"]["shown"] is True
    assert leaving_bridges.let_go() == [True]


async def test_a_sheet_the_window_already_has_is_put_in_front_as_it_holds_it(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    other = str(asc_file.with_name("other.asc"))
    one_window(
        asc_state, world, {str(asc_file): as_ltspice_reads(asc_file), other: "Version 4.1\n"}
    )
    assert window_of(world).get("active") is None  # the other sheet is the one in front

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": True,
        "path": str(asc_file),
        "pid": PID,
        "version": "26.1.1",
        "already_open": True,
    }
    assert window_of(world)["active"] == str(asc_file)
    assert data["hint"].endswith("In front in LTspice.")


async def test_a_sheet_ltspice_wrote_its_own_way_is_the_sheet_that_was_checked(
    asc_state: SessionState, work_dir: Path, tmp_path: Path
):
    """LTspice cut the wires of this sheet at the pins of a symbol beside it as
    it opened it, so it is compared with that symbol at hand. The wires LTspice
    left out are named, because someone may have deleted one in the window."""
    sheet, held = recorded_open("wires_and_pins", work_dir)
    one_window(asc_state, tmp_path / "world.json", {str(sheet): held})

    data = await check(asc_state, sheet, in_ltspice=True)
    shown = data["ltspice"]

    assert (shown["shown"], shown["already_open"]) == (True, True)
    assert "differs_from_file" not in shown, shown
    # The file's own lines, in the file's own words, and what they are beside them.
    assert shown["not_in_window"] == left_out_of("wires_and_pins")
    assert "In front in LTspice. not_in_window lists what the file has" in data["hint"]
    assert "x1=608, y1=96, x2=608, y2=192 for WIRE 608 0 608 288" in data["hint"]


async def test_a_window_showing_another_sheet_than_the_file_is_said_to(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """LTspice does not read a file again, so the person may be looking at
    something else than was checked."""
    held = as_ltspice_reads(asc_file).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    world = tmp_path / "world.json"
    one_window(asc_state, world, {str(asc_file): held})

    data = await check(asc_state, asc_file, in_ltspice=True)

    shown = data["ltspice"]
    assert (shown["shown"], shown["already_open"], shown["differs_from_file"]) == (
        True,
        True,
        True,
    )
    assert "only in the window: SYMBOL res 128 112 R90" in shown["difference"]
    assert "shows a different one from the file that was checked" in data["hint"]
    assert window_of(world)["designs"][str(asc_file)] == held
    # The difference is named in part; the hint names the call that reads all of it.
    assert difference_in_full() in data["hint"]
    queries: Any = [{"kind": "open_in_ltspice", "path": shown["path"], "pid": shown["pid"]}]
    read = await handle_inspect(InspectInput(queries=queries), asc_state)
    assert read.structured_content is not None
    (whole,) = read.structured_content["results"]
    (in_window,) = whole["data"]["only_in_window"]
    (in_file,) = whole["data"]["only_in_file"]
    assert "SYMATTR Value 5k" in in_window and "SYMATTR Value 1k" in in_file


async def test_the_call_the_hint_names_for_a_window_showing_another_sheet_is_taken(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """The hint sends the caller to edit_schematic's open_window once the user
    chooses. Sent as the hint writes it, with the sha256 from where it says,
    the call opens the file in the window. The hint named no expected_sha256,
    and the call it named was refused for want of one."""
    held = as_ltspice_reads(asc_file).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    world = tmp_path / "world.json"
    one_window(asc_state, world, {str(asc_file): held})

    data = await check(asc_state, asc_file, in_ltspice=True)
    assert data["ltspice"]["differs_from_file"] is True
    sha256 = await sha256_ltspice_shows(asc_state, asc_file)
    settled = await follow_open_window_referral(
        asc_state, data["hint"], asc_file, "discard", sha256=sha256
    )

    assert settled["outcome"] == "complete", settled
    assert window_of(world)["designs"][str(asc_file)] == as_ltspice_reads(asc_file)


async def test_a_netlist_is_opened_too(asc_state: SessionState, work_dir: Path, tmp_path: Path):
    deck = work_dir / "amp.cir"
    deck.write_text("* amp\nR1 in out 1k\nV1 in 0 1\n.op\n.end\n", encoding="utf-8")
    world = tmp_path / "world.json"
    one_window(asc_state, world)

    result = await handle_verify_circuit(
        VerifyCircuitInput(path=str(deck), checks=["syntax"], in_ltspice=True), asc_state
    )

    assert result.structured_content is not None
    assert result.structured_content["ltspice"] == {
        "shown": True,
        "path": str(deck),
        "pid": PID,
        "version": "26.1.1",
    }
    assert list(window_of(world)["designs"]) == [str(deck)]


async def test_with_no_window_open_ltspice_is_started_and_shows_it(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    start = FakeStart(world)
    put_windows(asc_state, world, [], start=start)

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": True,
        "path": str(asc_file),
        "pid": STARTED_PID,
        "version": "26.1.1",
        "started": True,
    }
    assert start.calls == 1
    assert window_of(world)["active"] == str(asc_file)
    assert data["hint"].endswith("LTspice was started, with it in front.")


async def test_a_window_that_is_open_is_used_and_nothing_is_started(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    start = FakeStart(world)
    put_windows(asc_state, world, [a_window()], start=start)

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"]["shown"] is True
    assert data["ltspice"]["pid"] == PID
    assert "started" not in data["ltspice"]
    assert start.calls == 0


async def test_an_ltspice_that_cannot_be_started_is_reported(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    put_windows(asc_state, world, [], start=FakeStart(world, error=OSError("access is denied")))

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": False,
        "path": str(asc_file),
        "reason": "LTspice could not be started: access is denied",
    }
    assert data["outcome"] != "failed"


async def test_an_ltspice_that_opens_no_window_is_reported(
    asc_state: SessionState, asc_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ltspice_window, "_STARTED_S", 0.3)  # timing: the wait under test
    world = tmp_path / "world.json"
    put_windows(asc_state, world, [], start=FakeStart(world, opens_window=False))

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"]["shown"] is False
    assert data["ltspice"]["reason"] == (
        "LTspice was started and did not open a window within 0.3 s"
    )


async def test_with_starting_turned_off_and_no_window_open_nothing_is_started(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    put_windows(asc_state, world, [])

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": False,
        "path": str(asc_file),
        "reason": "no LTspice window is open, and none is started for this",
    }
    assert "Not opened in LTspice: no LTspice window is open" in data["hint"]
    assert data["checks_run"] == ["layout"]
    assert data["outcome"] != "failed"


async def test_where_windows_cannot_be_reached_it_says_so(asc_state: SessionState, asc_file: Path):
    asc_state.open_windows = OpenWindows(None, unavailable="needs the server on Windows itself")

    data = await check(asc_state, asc_file, in_ltspice=True)

    assert data["ltspice"] == {
        "shown": False,
        "path": str(asc_file),
        "reason": "LTspice windows cannot be reached here: needs the server on Windows itself",
    }


async def test_without_the_argument_ltspice_is_not_asked(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    world = tmp_path / "world.json"
    one_window(asc_state, world)

    data = await check(asc_state, asc_file)

    assert "ltspice" not in data
    assert window_of(world)["designs"] == {}
    assert "LTspice" not in data["hint"]


@pytest.mark.parametrize("name", ["labels_on_one_point", "missing_symbol"])
@pytest.mark.parametrize("already_open", [False, True])
async def test_what_ltspice_left_out_of_the_sheet_is_listed(
    asc_state: SessionState, work_dir: Path, tmp_path: Path, name: str, already_open: bool
):
    """Opened just now or before, the window shows the file's sheet without some
    of it, which the reply names. The one it opened just now said nothing."""
    sheet, held = recorded_open(name, work_dir)
    world = tmp_path / "world.json"
    windows = [a_window({str(sheet): held} if already_open else None)]
    put_windows(asc_state, world, windows, unfound=["nowhere_to_be_found"])

    data = await check(asc_state, sheet, in_ltspice=True)

    shown = data["ltspice"]
    assert shown["shown"] is True
    assert "differs_from_file" not in shown, shown
    if name == "missing_symbol":
        [part] = shown["not_in_window"]
        assert part.startswith("SYMBOL nowhere_to_be_found 96 336 R0\n")
        assert "does not show X1 at (96,336), symbol 'nowhere_to_be_found'" in data["hint"]
    else:
        assert shown["not_in_window"] == lost_of(name)
        assert "does not show label 'one' at (96,96)" in data["hint"]
        assert "labels_on_one_point" in {finding["rule_id"] for finding in data["findings"]}
