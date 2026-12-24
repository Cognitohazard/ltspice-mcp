"""A run says which build it ran when the circuit's last job ran another.

The question: did the last job in this store that ran a circuit run another
build than the one a request that named none (or named only a family) now
runs? ``job_simulator.build_change`` answers it at submission, and the job
carries the answer as one ``build_differs_from_last_job`` observation, a
standing note: in full on the first reply about the job and on ``status`` and
a replay, by its code on later waits, and in full through the Python API.

The builds are the stand-in programs of ``tests/test_named_executables.py``:
their bytes are the build, and each run's log names the build of the program
that ran it.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import store
from ltspice_mcp.lib.simulator import bind_named_executable
from ltspice_mcp.state import SessionState
from tests import test_named_executables as named_executables
from tests._stand_in_pe import stand_in_windows_program
from tests.conftest import (
    LIVENESS_S,
    dispatched,
    job_done,
    needs_controlled_startup,
    patch_stub_bootstrap,
    recorded_fixture_simulator,
    stand_in_program,
    stored_record,
    terminal_experiment,
)
from tests.test_named_executables import DEFAULT_BUILD, XVII_BUILD, _payload, _state
from tests.test_simulator_build import _rebuild, _sha256

builds = named_executables.builds
deck = named_executables.deck
recording_families = named_executables.recording_families

CODE = "build_differs_from_last_job"
DOORS = ["tool", "api"]


def _request(deck: Path | list[Path], request_id: str, simulator: str | None) -> dict[str, Any]:
    decks = deck if isinstance(deck, list) else [deck]
    payload = _payload(decks[0], request_id, simulator or "ltspice")
    payload["circuits"] = [{"path": str(path)} for path in decks]
    if simulator is None:
        del payload["execution"]["simulator"]
    return payload


class _Door:
    """One way in: the server's dispatch (``server.call_tool``) on the test's
    loop, or the Python API, whose ``Api`` runs every call of the test on its
    own loop, as a script holds it."""

    def __init__(self, state: SessionState, api: Api | None = None) -> None:
        self.state = state
        self.api = api

    async def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """One run_experiments call."""
        if self.api is None:
            return await dispatched(self.state, "run_experiments", **payload)
        return await asyncio.to_thread(self.api.run_experiments, **payload)

    async def earlier(self, payload: dict[str, Any]) -> dict[str, Any]:
        """A job run to its end, its record written."""
        if self.api is None:
            receipt = await terminal_experiment(self.state, payload)
        else:
            receipt = await asyncio.to_thread(self.api.run_experiments, **payload)
        await self.record(receipt["job_id"])
        assert receipt["status"] == "completed", receipt
        return receipt

    async def record(self, job_id: str) -> dict[str, Any]:
        """The job's stored record, read on the loop the session works on."""
        reading = stored_record(self.state, job_id)
        if self.api is None:
            return await reading
        return await asyncio.to_thread(self.api._call, reading)


@pytest.fixture(params=DOORS)
def door(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Opens a door on a session: each test of a reply runs through both."""
    opened: list[Api] = []

    def open_door(state: SessionState) -> _Door:
        if request.param == "tool":
            return _Door(state)
        patch_stub_bootstrap(monkeypatch, state)
        api = Api()
        opened.append(api)
        return _Door(state, api)

    yield open_door
    for api in opened:
        api.close()


async def _earlier(state: SessionState, payload: dict[str, Any]) -> dict[str, Any]:
    return await _Door(state).earlier(payload)


async def _run(state: SessionState, payload: dict[str, Any]) -> dict[str, Any]:
    return await _Door(state).run(payload)


def _resolved(path: Path) -> str:
    return str(path.resolve())


def _copy(deck: Path, to: Path) -> None:
    to.write_text(deck.read_text())


def _notes(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in reply.get("observations", []) if item.get("code") == CODE]


def _identity(path: Path) -> dict[str, Any]:
    """The identity a job records for the program at ``path``, its digest
    taken here."""
    return {"path": str(path), "sha256": _sha256(path)}


def _described(path: Path) -> str:
    return f"{path} (sha256 {_sha256(path)[:12]})"


def _record_path(state: SessionState, job_id: str) -> Path:
    return store.Store(state.working_dir).job_record(job_id)


def _assert_identity(recorded: dict[str, Any] | None, path: Path) -> None:
    assert recorded is not None
    assert {key: recorded[key] for key in ("path", "sha256")} == _identity(path)


# ---------------------------------------------------------------------------
# The note, and when it is given
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [None, "ltspice"])
async def test_a_request_naming_no_build_after_a_job_on_another_names_both(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    door: Any,
    requested: str | None,
):
    state = _state(config, builds)
    way = door(state)
    first = await way.earlier(_request(deck, "on-xvii", "ltspice:xvii"))

    reply = await way.run(_request(deck, "plain", requested))

    (note,) = _notes(reply)
    assert note["kind"] == "provenance"
    assert note["detail"] == (
        f"This job runs 'ltspice' ({_described(builds['default'])}); the last job on "
        f"rc.cir, {first['job_id']}, ran 'ltspice:xvii' ({_described(builds['xvii'])}), "
        f"which reported {XVII_BUILD}. "
        'execution.simulator="ltspice:xvii" runs that build.'
    )
    evidence = note["evidence"]
    assert evidence["simulator"] == "ltspice"
    _assert_identity(evidence["executable"], builds["default"])
    (entry,) = evidence["circuits"]
    assert entry["circuit"] == _resolved(deck)
    assert entry["job_id"] == first["job_id"]
    assert entry["simulator"] == "ltspice:xvii"
    _assert_identity(entry["executable"], builds["xvii"])
    assert entry["reported"] == [XVII_BUILD]
    assert entry["compared"] == "executable"


@pytest.mark.asyncio
async def test_no_pointer_to_a_selector_this_session_does_not_offer(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    first = await _earlier(_state(config, builds), _request(deck, "on-xvii", "ltspice:xvii"))
    # A later session of the same store, configured without that build.
    state = _state(config, builds, {"lt24": builds["lt24"]})

    reply = await _run(state, _request(deck, "plain", None))

    (note,) = _notes(reply)
    assert note["detail"] == (
        f"This job runs 'ltspice' ({_described(builds['default'])}); the last job on "
        f"rc.cir, {first['job_id']}, ran 'ltspice:xvii' ({_described(builds['xvii'])}), "
        f"which reported {XVII_BUILD}."
    )


@pytest.mark.asyncio
async def test_many_circuits_name_three_and_no_pointer_when_their_builds_differ(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    decks = [deck.with_name(f"{name}.cir") for name in "abcd"]
    for path in decks:
        _copy(deck, path)
    state = _state(config, builds)
    on_xvii = await _earlier(state, _request(decks[:3], "on-xvii", "ltspice:xvii"))
    on_lt24 = await _earlier(state, _request(decks[3], "on-lt24", "ltspice:lt24"))

    reply = await _run(state, _request(decks, "plain", None))

    (note,) = _notes(reply)
    xvii = f"{on_xvii['job_id']}, ran 'ltspice:xvii' ({_described(builds['xvii'])}), "
    assert note["detail"] == (
        f"This job runs 'ltspice' ({_described(builds['default'])}); "
        f"the last job on a.cir, {xvii}which reported {XVII_BUILD}; "
        f"the last job on b.cir, {xvii}which reported {XVII_BUILD}; "
        f"the last job on c.cir, {xvii}which reported {XVII_BUILD}; "
        "and 1 more circuits (evidence.circuits)."
    )
    assert [entry["job_id"] for entry in note["evidence"]["circuits"]] == [
        on_xvii["job_id"],
        on_xvii["job_id"],
        on_xvii["job_id"],
        on_lt24["job_id"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("before", "requested"),
    [
        # The request chose its build by selector.
        ("ltspice", "ltspice:xvii"),
        # Two jobs on one named build: the note is not given on every run of
        # a session with named builds.
        ("ltspice:xvii", "ltspice:xvii"),
    ],
)
async def test_a_request_that_names_its_build_is_not_told(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    before: str,
    requested: str,
):
    """Guards the rule that a request naming a build by selector chose it:
    fails if the note is computed for such a request."""
    state = _state(config, builds)
    await _earlier(state, _request(deck, "before", before))

    reply = await _run(state, _request(deck, "named", requested))

    assert _notes(reply) == []


@pytest.mark.asyncio
async def test_only_the_circuits_whose_last_job_ran_another_build_are_listed(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    door: Any,
):
    state = _state(config, builds)
    way = door(state)
    first = await way.earlier(_request(deck, "on-xvii", "ltspice:xvii"))
    fresh = deck.with_name("rc2.cir")
    _copy(deck, fresh)

    reply = await way.run(_request([deck, fresh], "two", None))

    (note,) = _notes(reply)
    assert [entry["circuit"] for entry in note["evidence"]["circuits"]] == [_resolved(deck)]
    assert f"the last job on rc.cir, {first['job_id']}," in note["detail"]
    assert "rc2.cir" not in note["detail"]


@pytest.mark.asyncio
async def test_the_first_job_on_a_circuit_is_not_told(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    """Guards a circuit with no job before: fails if no last job is taken as
    a job on another build."""
    state = _state(config, builds)

    reply = await _run(state, _request(deck, "first", None))

    assert _notes(reply) == []


@pytest.mark.asyncio
async def test_the_program_behind_one_selector_changed(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    door: Any,
):
    state = _state(config, builds)
    way = door(state)
    first = await way.earlier(_request(deck, "before", None))
    old_sha = _sha256(builds["default"])
    old = f"{builds['default']} (sha256 {old_sha[:12]})"
    _rebuild(builds["default"], builds["default"].read_bytes() + b" updated")

    reply = await way.run(_request(deck, "after", None))

    (note,) = _notes(reply)
    # Both jobs ran 'ltspice': no pointer, as the selector it would name runs
    # the new program.
    assert note["detail"] == (
        f"This job runs 'ltspice' ({_described(builds['default'])}); the last job on "
        f"rc.cir, {first['job_id']}, ran 'ltspice' ({old}), which reported {DEFAULT_BUILD}."
    )
    (entry,) = note["evidence"]["circuits"]
    assert entry["simulator"] == "ltspice"
    assert entry["compared"] == "executable"
    assert entry["executable"]["sha256"] == old_sha != _sha256(builds["default"])


@pytest.mark.asyncio
async def test_two_builds_that_report_the_same_version_are_told_apart(
    config: ServerConfig,
    work_dir: Path,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    door: Any,
):
    # A second install that reports what the default does: another file.
    copy = stand_in_windows_program(
        work_dir / "programs" / "copy" / "LTspice.exe", "26.0.2.1", overlay=DEFAULT_BUILD.encode()
    )
    state = _state(config, builds, {"xvii": builds["xvii"], "copy": copy})
    way = door(state)
    first = await way.earlier(_request(deck, "on-copy", "ltspice:copy"))

    reply = await way.run(_request(deck, "plain", None))

    (note,) = _notes(reply)
    (entry,) = note["evidence"]["circuits"]
    assert entry["reported"] == [DEFAULT_BUILD]
    assert entry["compared"] == "executable"
    assert note["detail"] == (
        f"This job runs 'ltspice' ({_described(builds['default'])}); the last job on "
        f"rc.cir, {first['job_id']}, ran 'ltspice:copy' ({_described(copy)}), "
        f"which reported {DEFAULT_BUILD}. "
        'execution.simulator="ltspice:copy" runs that build.'
    )


@pytest.mark.asyncio
async def test_a_record_without_its_executable_is_compared_by_selector(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    door: Any,
):
    state = _state(config, builds)
    way = door(state)
    first = await way.earlier(_request(deck, "earlier", "ltspice:xvii"))
    data = await way.record(first["job_id"])
    data["simulator_executable"] = None
    _record_path(state, first["job_id"]).write_text(json.dumps(data))

    reply = await way.run(_request(deck, "plain", None))

    (note,) = _notes(reply)
    (entry,) = note["evidence"]["circuits"]
    assert entry["compared"] == "selector"
    assert entry.get("executable") is None
    assert (
        f"the last job on rc.cir, {first['job_id']}, ran 'ltspice:xvii' "
        f"(an unrecorded executable), which reported {XVII_BUILD}."
    ) in note["detail"]


@pytest.mark.asyncio
async def test_equal_selectors_on_a_record_without_its_executable_give_no_note(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    """Guards the comparison by selector: fails if a record without an
    executable is taken as another build."""
    state = _state(config, builds)
    first = await _earlier(state, _request(deck, "earlier", None))
    data = await stored_record(state, first["job_id"])
    data["simulator_executable"] = None
    _record_path(state, first["job_id"]).write_text(json.dumps(data))

    reply = await _run(state, _request(deck, "plain", None))

    assert _notes(reply) == []


@pytest.mark.asyncio
async def test_a_newest_entry_whose_record_is_gone_gives_way_to_the_next(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    state = _state(config, builds)
    older = await _earlier(state, _request(deck, "older", "ltspice:xvii"))
    newer = await _earlier(state, _request(deck, "newer", "ltspice:lt24"))
    _record_path(state, newer["job_id"]).unlink()

    reply = await _run(state, _request(deck, "plain", None))

    (note,) = _notes(reply)
    (entry,) = note["evidence"]["circuits"]
    assert entry["job_id"] == older["job_id"]
    assert entry["simulator"] == "ltspice:xvii"


@pytest.mark.asyncio
async def test_the_last_job_is_ordered_by_the_instant_not_the_text(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    """Two index entries written either side of a change of UTC offset: the
    later instant reads earlier as text."""
    state = _state(config, builds)
    on_xvii = await _earlier(state, _request(deck, "on-xvii", "ltspice:xvii"))
    on_default = await _earlier(state, _request(deck, "on-default", None))
    index = store.Store(state.working_dir)
    stamps = {
        # 01:30 UTC: the later instant.
        on_xvii["job_id"]: "2026-03-29T01:30:00+00:00",
        # 01:10 UTC, written after the clocks went forward.
        on_default["job_id"]: "2026-03-29T03:10:00+02:00",
    }
    for job_id, stamp in stamps.items():
        entry = index.circuit_index(deck, job_id)
        data = json.loads(entry.read_text())
        data["created_at"] = stamp
        entry.write_text(json.dumps(data))

    reply = await _run(state, _request(deck, "plain", None))

    (note,) = _notes(reply)
    (entry,) = note["evidence"]["circuits"]
    assert entry["job_id"] == on_xvii["job_id"]


# ---------------------------------------------------------------------------
# Delivery: a standing note
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_note_is_said_in_full_once_then_by_code_through_the_tool(
    config: ServerConfig, deck: Path, builds: dict[str, Path], recording_families: None
):
    state = _state(config, builds)
    await _earlier(state, _request(deck, "on-xvii", "ltspice:xvii"))
    payload = _request(deck, "plain", None)

    run = await dispatched(state, "run_experiments", **payload)
    (full,) = _notes(run)
    assert "detail" in full
    job_id = run["job_id"]

    wait = await dispatched(state, "jobs", action="wait", job_id=job_id, wait_s=LIVENESS_S)
    assert _notes(wait) == [{"code": CODE, "kind": "provenance", "said_before": 1}]

    status = await dispatched(state, "jobs", action="status", job_id=job_id)
    assert _notes(status) == [full]
    replay = await dispatched(state, "run_experiments", **payload)
    assert replay["job_id"] == job_id
    assert _notes(replay) == [full]


@pytest.mark.asyncio
async def test_the_python_api_says_the_note_in_full_on_every_reply(
    config: ServerConfig,
    deck: Path,
    builds: dict[str, Path],
    recording_families: None,
    monkeypatch: pytest.MonkeyPatch,
):
    state = _state(config, builds)
    patch_stub_bootstrap(monkeypatch, state)
    payload = _request(deck, "plain", None)
    api = Api()
    try:

        def replies() -> list[dict[str, Any]]:
            api.run_experiments(**_request(deck, "on-xvii", "ltspice:xvii"))
            run = api.run_experiments(**payload)
            job_id = run["job_id"]
            return [
                run,
                api.wait(job_id, wait_s=LIVENESS_S),
                api.jobs(action="wait", job_id=job_id, wait_s=LIVENESS_S),
                api.jobs(action="status", job_id=job_id),
                api.run_experiments(**payload),
            ]

        answers = await asyncio.to_thread(replies)
    finally:
        api.close()

    (full,) = _notes(answers[0])
    assert "detail" in full
    for reply in answers[1:]:
        assert _notes(reply) == [full]


# ---------------------------------------------------------------------------
# A recoverable submission, and a resumed attempt (ngspice)
# ---------------------------------------------------------------------------

_DIVIDER = "* divider\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"

needs_ngspice = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")


def _ngspice_state(work_dir: Path) -> SessionState:
    """The installed ngspice as the family, and a second program bound as
    ``ngspice:other``."""
    from spicelib.simulators.ngspice_simulator import NGspiceSimulator

    program = shutil.which("ngspice")
    assert program is not None
    family = NGspiceSimulator.create_from(program)
    other = stand_in_program(work_dir / "programs" / "other-ngspice", b"another ngspice build")
    return SessionState.create(
        ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ngspice"),
        available={"ngspice": family},
        named={"ngspice:other": bind_named_executable(family, "ngspice:other", other)},
    )


def _divider_payload(work_dir: Path, request_id: str, **execution: Any) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "circuits": [{"path": str(work_dir / "divider.cir")}],
        "execution": {"wait_s": LIVENESS_S, **execution},
        "lint": "off",
    }


@needs_ngspice
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_recoverable_submission_carries_the_note(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch, door: Any
):
    (work_dir / "divider.cir").write_text(_DIVIDER)
    state = _ngspice_state(work_dir)
    way = door(state)
    recorded_fixture_simulator(monkeypatch)
    first = await way.earlier(
        _divider_payload(work_dir, "on-other", simulator="ngspice:other")
    )

    reply = await way.run(_divider_payload(work_dir, "recoverable", recoverable=True))

    (note,) = _notes(reply)
    (entry,) = note["evidence"]["circuits"]
    assert entry["job_id"] == first["job_id"]
    assert entry["simulator"] == "ngspice:other"
    assert note["detail"].endswith('execution.simulator="ngspice:other" runs that build.')


@needs_ngspice
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resumed_attempt_carries_no_note(work_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """Guards resume: the attempt runs its parent's build, so it is not told
    of the circuit's last job. Fails if the note is computed at admission
    instead of for the request."""
    from tests.test_resume_surface import _fail_second_case

    (work_dir / "divider.cir").write_text(_DIVIDER)
    state = _ngspice_state(work_dir)
    _fail_second_case(monkeypatch)
    parent = await dispatched(
        state,
        "run_experiments",
        **{
            **_divider_payload(work_dir, "recoverable", recoverable=True),
            "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
        },
    )
    assert parent["status"] == "completed_with_failures", parent
    assert await job_done(state, state.all_jobs[parent["job_id"]])
    await _earlier(state, _divider_payload(work_dir, "on-other", simulator="ngspice:other"))

    child = await dispatched(
        state,
        "jobs",
        action="resume",
        job_id=parent["job_id"],
        resume_request_id="retry",
        retry_failed=True,
    )

    assert child["job_id"] != parent["job_id"]
    assert _notes(child) == []
    assert await job_done(state, state.all_jobs[child["job_id"]])
    status = await dispatched(state, "jobs", action="status", job_id=child["job_id"])
    assert _notes(status) == []
