"""Shared fixtures and helpers for ltspice-mcp tests."""

import asyncio
import contextlib
import ctypes
import dataclasses
import functools
import importlib.abc
import inspect
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import typing
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from pathlib import Path
from types import ModuleType

import psutil
import pytest
import pytest_asyncio
from spicelib import AscEditor

from ltspice_mcp.api import RawResult, _detach
from ltspice_mcp.api import _session as _api_session
from ltspice_mcp.api._methods import ApiMethodsMixin
from ltspice_mcp.api._primitives import load_raw_result
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.engine import BootstrapResult
from ltspice_mcp.lib import (
    experiment_inputs,
    hidden_desktop,
    now,
    parser_process,
    parser_service,
    raster,
)
from ltspice_mcp.lib.experiment_runner import ExperimentRunner, StagedDecks
from ltspice_mcp.lib.experiment_types import (
    Completeness,
    ExperimentCase,
    ExperimentJob,
    SourceRecord,
)
from ltspice_mcp.lib.hierarchy import SemanticProfile
from ltspice_mcp.lib.job_lifecycle import WaitFor
from ltspice_mcp.lib.runner_base import RunnerBase, RunOutcome, _raw_completion_outcome
from ltspice_mcp.lib.simulator import platform_key
from ltspice_mcp.lib.simulator_build import reported_build
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import VALIDATION_WARNING_KINDS
from tests import parser_refusal, schedule_jitter, sheet_edit_record
from tests._schematic_fixtures import SUITE_LIBRARY_DIR
from tests.schedule_jitter import (  # noqa: F401  (hooks and an autouse fixture)
    _schedule_jitter,
    pytest_addoption,
    pytest_report_header,
    pytest_runtest_makereport,
)


def pytest_configure(config: pytest.Config) -> None:
    schedule_jitter.pytest_configure(config)
    config.pluginmanager.register(sheet_edit_record, "sheet-edit-record")
    config.pluginmanager.register(parser_refusal, "parser-refusal")


_T = typing.TypeVar("_T")

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def digest_within_limits(path: Path, dialect: str | None = None) -> str | None:
    """``raw_parser.result_digest`` with the default limits and a far deadline,
    for a test whose subject is what a raw digests to, not the limits."""
    from ltspice_mcp.lib.parser_service import raw_limits
    from ltspice_mcp.lib.raw_parser import result_digest

    return result_digest(
        path, dialect, limits=raw_limits(4096), deadline=time.monotonic() + LIVENESS_S
    )


_FIXTURE_SYMBOLS = SUITE_LIBRARY_DIR
_FIXTURE_DRAFT = FIXTURES_DIR / "Draft1.asc"

# Recorded real-LTspice fixture value shared across test modules: a single
# transient run of an RC low-pass (R=1k, C=100n, 1 V step input), whose log
# (``fixtures/ltspice_tran_rc.log``) holds the one .MEAS line
# ``vfinal: V(out)=0.999876166042 at 0.0009``.
LTSPICE_TRAN_RC_VFINAL = 0.999876166042


def inject_numeric_raw(state: SessionState, path: Path, raw: typing.Any) -> None:
    """Supply in-memory arrays to numerical unit tests, outside the parser cache."""
    path.write_bytes(b"numeric test input")
    state.__dict__.setdefault("_numeric_test_inputs", {})[path] = raw


@pytest.fixture
def numeric_raw_inputs(monkeypatch: pytest.MonkeyPatch):
    """Opt-in math-test seam; unregistered artifacts still use the real parser.

    These tests exercise recipes with analytic waves, including malformed
    arrays. Parser, capture and cache guarantees have separate real-file tests.
    """
    from ltspice_mcp.lib import services

    original = services.load_raw

    async def load(source, state):
        inputs = state.__dict__.get("_numeric_test_inputs", {})
        if source.raw in inputs:
            return inputs[source.raw]
        return await original(source, state)

    monkeypatch.setattr(services, "load_raw", load)


# ---------------------------------------------------------------------------
# Reading a published schema
# ---------------------------------------------------------------------------


def schema_descriptions(node: typing.Any, path: str = "") -> dict[str, str]:
    """Every description in a schema, keyed by where it sits.

    Shared so the two modules that compare listings against each other and
    against the source key the same locations; two copies of the path
    convention would silently stop comparing the same places.
    """
    found: dict[str, str] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                found[path or "<root>"] = value
            else:
                found |= schema_descriptions(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found |= schema_descriptions(item, f"{path}[{index}]")
    return found


# ---------------------------------------------------------------------------
# The registered tool surface, shared by every test that names it
# ---------------------------------------------------------------------------

# The six ops that share the ratified response envelope. A literal on purpose:
# membership is pinned by name, never derived from schema shape, so a tool that
# lost its envelope marker fails a contract test instead of silently dropping
# out of the matrix.
ENVELOPE_TOOLS: tuple[str, ...] = (
    "run_experiments",
    "jobs",
    "analyze_results",
    "edit_schematic",
    "verify_circuit",
    "inspect",
)

# Every registered tool: the six, the plot widget (registered, but it predates
# the envelope, so it joins surface-wide checks such as the size pins and stays
# out of the envelope contract matrix), and run_code. Also a literal: this is
# the pin on what the registry holds.
REGISTERED_TOOLS: tuple[str, ...] = (*ENVELOPE_TOOLS, "plot_waveform", "run_code")

# run_code is registered always, so its contract is gated with the rest, and
# served only while [tools] run_code is true. This is what a session that turned
# it off lists and answers to.
SERVED_WITHOUT_RUN_CODE: tuple[str, ...] = tuple(
    name for name in REGISTERED_TOOLS if name != "run_code"
)

# Every tool name ever removed from the registry. Frozen history: grown, never
# shrunk by hand. Several of these names live on as something else (``thd`` and
# ``signal_stats`` are recipe metrics, ``wire_pins`` is an edit_schematic op),
# which is why the guards read removed_tool_names() rather than this tuple.
DEAD_TOOL_NAMES: tuple[str, ...] = (
    # Absorbed before 0.6 (bode_metrics modes, query_value step addressing,
    # simulation_summary, find_model, edit_directive).
    "measurements",
    "model_info",
    "add_text",
    "step_get",
    "filter_metrics",
    "roll_off",
    "gain_at",
    "find_crossing",
    "get_measurements",
    "get_simulation_summary",
    "schematic_from_netlist",
    "pulse_response",
    "disturbance_response",
    # Removed in 0.6.0, when the consolidated surface became the product.
    "create_netlist",
    "read_circuit",
    "list_components",
    "set_component_value",
    "parameter",
    "edit_directive",
    "export_netlist",
    "reset_schematic",
    "symbol_info",
    "component_info",
    "wire_pins",
    "create_schematic",
    "trace_net",
    "validate_netlist",
    "diff_circuit",
    "apply_schematic_ops",
    "signal_stats",
    "get_waveform",
    "export_waveform",
    "query_value",
    "operating_point",
    "simulation_summary",
    "edge_metrics",
    "transient_response",
    "timing_between",
    "periodic_metrics",
    "thd",
    "noise_integral",
    "measurement_stats",
    "stability_metrics",
    "bode_metrics",
    "resonance",
    "return_loss",
    "ac_structure",
    "run_simulation",
    "check_job",
    "cancel_job",
    "configure_sweep",
    "run_sweep",
    "configure_montecarlo",
    "run_montecarlo",
    "batch_results",
    "find_model",
    "load_library",
    "unload_library",
    "list_libraries",
    "server_status",
    "recent",
)


def live_surface_vocabulary() -> frozenset[str]:
    """Every enum and const string in the registered tools' input schemas.

    The live capability vocabulary: edit_schematic op kinds, recipe metrics,
    inspect kinds, jobs actions. Read off the schemas rather than listed, so a
    name that stops being live re-enters the removed-name guards on its own.
    """
    from ltspice_mcp.tools._base import registry

    vocab: set[str] = set()

    def walk(node: typing.Any) -> None:
        if isinstance(node, dict):
            enum = node.get("enum")
            if isinstance(enum, list):
                vocab.update(value for value in enum if isinstance(value, str))
            const = node.get("const")
            if isinstance(const, str):
                vocab.add(const)
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    for registered in registry._registered:
        walk(registered.definition.input_schema)
    return frozenset(vocab)


def removed_tool_names() -> frozenset[str]:
    """Removed tool names that name nothing live.

    The set every removed-name guard checks text against: a hint, prompt or
    doc that names one of these sends the caller at something no client can
    call. A dead tool name that is also live vocabulary (the ``thd`` recipe,
    the ``wire_pins`` op) is left out, because naming it is documenting the
    product.
    """
    return frozenset(DEAD_TOOL_NAMES) - live_surface_vocabulary()


def removed_tools_named_in(text: str) -> list[str]:
    """The removed tool names ``text`` mentions as whole words, sorted."""
    from tests._text import names

    return sorted(name for name in removed_tool_names() if names(text, name))


def registered_tool_names() -> frozenset[str]:
    """Every registered tool's wire name, whether or not a session serves it."""
    from ltspice_mcp.tools._base import registry

    return frozenset(registered.definition.name for registered in registry._registered)


class FakeSim:
    """Stub simulator class for tests that need a default simulator."""

    spice_exe: typing.ClassVar[list[str]] = ["/fake/path/sim.exe"]


def fake_host(monkeypatch: pytest.MonkeyPatch, platform_key: str) -> None:
    """Run as if the server ran on ``platform_key``: windows, wsl, linux or darwin."""
    from ltspice_mcp.lib import simulator as simulator_mod

    monkeypatch.setattr(simulator_mod, "platform_key", lambda: platform_key)


@pytest.fixture
def windows_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """This host is native Windows, the one place QSPICE runs."""
    fake_host(monkeypatch, "windows")


def installed_simulator(*library_dirs: Path, base: type = FakeSim) -> type:
    """A detected simulator whose own model library is ``library_dirs``.

    What an install reports is the environment; which files the server reads
    because of it is what a test using this pins. ``base`` keeps whatever else
    the test's stand-in class carries.
    """

    class InstalledSimulator(base):
        @classmethod
        def get_default_library_paths(cls) -> list[str]:
            return [str(path) for path in library_dirs]

    return InstalledSimulator


async def terminal_experiment(state, payload: dict, *, wait_timeout_s: int = 120) -> dict:
    """Submit an experiment and return its TERMINAL receipt.

    A receipt whose dwell expired is followed through the real ``jobs(wait)``
    control plane — the route a client has — rather than by polling the store.
    Shared by the live ngspice/LTspice end-to-end files.
    """
    from ltspice_mcp.tools.experiments import (
        RunExperimentsInput,
        handle_run_experiments,
    )
    from ltspice_mcp.tools.jobs import (
        JobsInput,
        handle_jobs,
    )

    result = await handle_run_experiments(RunExperimentsInput.model_validate(payload), state)
    data = result.structured_content
    assert data is not None, result.content
    if data["outcome"] == "in_progress":
        waited = await handle_jobs(
            JobsInput.model_validate(
                {"action": "wait", "job_id": data["job_id"], "timeout_s": wait_timeout_s}
            ),
            state,
        )
        data = waited.structured_content
        assert data is not None
    assert not data.get("timed_out"), f"job {data.get('job_id')} never went terminal: {data}"
    return data


def stand_in_program(path: Path, content: bytes) -> Path:
    """A file standing in for a simulator executable: its bytes are its build."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


async def submit_experiment(
    state: SessionState, payload: dict[str, typing.Any]
) -> tuple[bool, dict[str, typing.Any]]:
    """One run_experiments call: whether it answered as an error, and its reply,
    checked against the tool's declared output schema."""
    import jsonschema

    from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
    from ltspice_mcp.tools.receipts import RUN_EXPERIMENTS_OUTPUT_SCHEMA

    result = await handle_run_experiments(RunExperimentsInput.model_validate(payload), state)
    data = result.structured_content
    assert data is not None, result.content
    jsonschema.Draft202012Validator(RUN_EXPERIMENTS_OUTPUT_SCHEMA).validate(data)
    return bool(result.is_error), data


async def job_runs(
    state: SessionState, job_id: str, **extra: typing.Any
) -> list[dict[str, typing.Any]]:
    """The full run rows ``jobs(action="runs")`` returns for a job."""
    from ltspice_mcp.tools.jobs import JobsInput, handle_jobs

    result = await handle_jobs(
        JobsInput.model_validate({"action": "runs", "job_id": job_id, **extra}), state
    )
    data = result.structured_content
    assert data is not None
    return data["items"]


async def capabilities_report(state: SessionState) -> dict[str, typing.Any]:
    """The whole ``inspect(kind="capabilities")`` report."""
    from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect

    result = await handle_inspect(
        InspectInput.model_validate({"queries": [{"kind": "capabilities"}]}), state
    )
    data = result.structured_content
    assert data is not None
    (item,) = data["results"]
    assert item["ok"], item
    return item["data"]


def symlink_or_skip(link: Path, target: Path, **kwargs: typing.Any) -> None:
    """Create ``link`` -> ``target``, or skip: on Windows a symlink needs a
    privilege an ordinary account does not hold."""
    try:
        link.symlink_to(target, **kwargs)
    except OSError as exc:
        pytest.skip(f"symlinks are not available here: {exc.strerror or exc}")


def stage_recorded_fixture(work_dir: Path, name: str) -> Path:
    """Copy a recorded fixture's .raw (and .log when recorded) into work_dir.

    Returns the staged .raw path. The .log lands next to it so a handler's
    automatic ``raw_file`` -> ``.log`` derivation is exercised for real.
    """
    raw = work_dir / f"{name}.raw"
    shutil.copy(FIXTURES_DIR / f"{name}.raw", raw)
    log = FIXTURES_DIR / f"{name}.log"
    if log.exists():
        shutil.copy(log, work_dir / f"{name}.log")
    return raw


async def staged_raw_result(
    state: SessionState, work_dir: Path, name: str
) -> tuple[Path, RawResult]:
    """A staged recorded fixture and its raw as ``api.load_raw`` hands it back,
    awaited on the test's own loop."""
    path = stage_recorded_fixture(work_dir, name)
    raw = await load_raw_result(state=state, raw_path=path, job_id=None, run_index=0, case_id=None)
    return path, raw


def ngspice_binary_raw(
    rows: list[tuple[float, ...]],
    names: list[str],
    *,
    plot: str = "Transient Analysis",
    declared: int = 0,
    tail: bytes = b"",
) -> bytes:
    """An ngspice-shaped binary plot: ASCII header, every value a double.

    ``declared`` 0 with the space padding is what ngspice leaves in a plot it
    has not finished, since it patches the count in place when the plot ends.
    ``tail`` stands for a record the simulator was part way through writing.
    """
    header = (
        "Title: synthesized\n"
        "Date: Tue Sep 29 19:37:23  2026\n"
        f"Plotname: {plot}\n"
        "Flags: real\n"
        f"No. Variables: {len(names)}\n"
        f"No. Points: {declared:<8d}\n"
        "Variables:\n"
        + "".join(
            f"\t{index}\t{name}\t{'time' if name.lower() == 'time' else 'voltage'}\n"
            for index, name in enumerate(names)
        )
        + "Binary:\n"
    ).encode("ascii")
    body = b"".join(struct.pack(f"<{len(row)}d", *row) for row in rows)
    return header + body + tail


def fake_artifact_paths(output_folder: Path, run_filename: str) -> tuple[Path, Path]:
    """Where a real run's raw and log would land, given a ``run_filename``.

    spicelib copies the deck to ``output_folder / run_filename`` and derives
    both artifacts from that copy's own path, so a ``run_filename`` carrying a
    job sub-directory puts them in that sub-directory. A fake that took only
    the stem would write them one level up and quietly test a layout the
    simulator never produces.
    """
    staged = output_folder / run_filename
    staged.parent.mkdir(parents=True, exist_ok=True)
    return staged.with_suffix(".raw"), staged.with_suffix(".log")


async def submit_through_spicelib(
    tmp_path: Path, simulator: type, timeout_s: float | None = None
) -> RunOutcome:
    """One run through spicelib's real SimRunner and RunTask threads.

    ``simulator`` is a spicelib ``Simulator`` subclass whose ``run`` stands in
    for the process; everything around it — the runner, spicelib's threads and
    the server's completion callback — is the production path.
    """
    loop = asyncio.get_running_loop()
    runner = RunnerBase(loop, simulator, tmp_path, max_parallel=1)
    deck = tmp_path / "deck.cir"
    deck.write_text(".op\n.end\n")
    received: asyncio.Future[RunOutcome] = loop.create_future()
    await asyncio.to_thread(
        runner.submit_netlist, deck, "run.cir", received.set_result, timeout_s=timeout_s
    )
    return await asyncio.wait_for(received, LIVENESS_S)


def fake_simulator(
    monkeypatch: pytest.MonkeyPatch,
    submissions: list[str] | None = None,
    *,
    delay_s: float | None = 0.0,
    held: list[Callable[[], None]] | None = None,
    beside: tuple[str, ...] = (),
) -> list[str]:
    """Stand in for the simulator behind ``ExperimentRunner.submit_netlist``.

    A case is always accepted and recorded; ``delay_s`` decides when — and
    whether — it comes back:

    * ``0`` finishes it with a readable artifact pair before submit returns;
    * a positive delay finishes it that many seconds later on the loop, which
      is what makes a caller that failed to block print a receipt for a job
      still in flight;
    * ``None`` never calls back on its own. With ``held``, each such case
      appends a function that finishes it when the test chooses, callable
      from any thread.

    ``beside`` names suffixes written next to the raw (``".fra_1.raw"``), as
    a simulator writes other files; the outcome is read off the files by the
    server's own completion check. Returns the list run filenames are appended
    to, so a caller that passed none can still read what was submitted.
    """
    recorded = [] if submissions is None else submissions

    def submit(self, _netlist: Path, run_filename: str, callback, **_kwargs):
        recorded.append(run_filename)
        raw, log = fake_artifact_paths(self.output_folder, run_filename)

        def write() -> RunOutcome:
            raw.write_bytes(b"Title: mock")
            for suffix in beside:
                raw.with_name(raw.stem + suffix).write_bytes(b"Title: mock")
            log.write_text("ok")
            outcome = _raw_completion_outcome(str(raw), str(log))
            assert outcome is not None
            return outcome

        if delay_s is None:
            if held is not None:
                loop = self.loop
                held.append(lambda: loop.call_soon_threadsafe(lambda: callback(write())))
            return object()
        if delay_s > 0:
            self.loop.call_later(delay_s, lambda: callback(write()))
        else:
            self.loop.call_soon_threadsafe(callback, write())
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    return recorded


def rc_transient_deck(directory: Path) -> Path:
    """An RC step-response deck, the circuit ``recorded_fixture_simulator``'s
    default recording (``ltspice_tran_rc``) stands for: V(out) charges to 1."""
    deck = directory / "rc.cir"
    deck.write_text(
        "V1 in 0 PULSE(0 1 0 1n 1n 1m 2m)\nR1 in out 1k\nC1 out 0 100n\n.tran 1m\n.end\n",
        encoding="utf-8",
        newline="\n",
    )
    return deck


def recorded_fixture_simulator(
    monkeypatch: pytest.MonkeyPatch, fixture: str = "ltspice_tran_rc"
) -> list[str]:
    """Instant stand-in simulator behind ``ExperimentRunner.submit_netlist`` that hands back
    a recorded real-LTspice raw+log pair, so analysis stages parse genuine
    simulator artifacts rather than a mock byte string. Name a different
    *fixture* to run a job over stepped artifacts. Returns the list each
    launch's run filename is appended to."""
    return replaying_simulator(
        monkeypatch, FIXTURES_DIR / f"{fixture}.raw", FIXTURES_DIR / f"{fixture}.log"
    )


def replaying_simulator(monkeypatch: pytest.MonkeyPatch, raw: Path, log: Path) -> list[str]:
    """Instant stand-in simulator behind ``ExperimentRunner.submit_netlist``
    whose every run leaves a copy of ``raw`` and ``log``, files a simulator
    wrote (a recording under ``tests/fixtures/ltspice_recorded``, say).
    Returns the list each launch's run filename is appended to."""
    launched: list[str] = []

    def submit(self, _netlist: Path, run_filename: str, callback, **kwargs):
        launched.append(run_filename)
        raw_out, log_out = fake_artifact_paths(self.output_folder, run_filename)
        shutil.copy(raw, raw_out)
        shutil.copy(log, log_out)
        # What the real completion gives a run that produced: the build it
        # named, and no log facts, which its runner reads once it lands.
        del kwargs
        outcome = RunOutcome(
            str(raw_out),
            str(log_out),
            raw_out.stat().st_size,
            None,
            simulator_version=reported_build(log_out, raw_out),
        )
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    return launched


def resolve_local_ref(schema: dict, node: dict) -> dict:
    """Follow a local ``$ref`` (possibly allOf-wrapped) into ``schema['$defs']``.

    Input schemas keep ``$defs`` instead of inlining them; contract tests that
    assert on a nested submodel's shape resolve it the way a conformant client
    would.
    """
    while True:
        if "$ref" in node:
            node = schema["$defs"][node["$ref"].split("/")[-1]]
        elif "allOf" in node and len(node["allOf"]) == 1 and "$ref" in node["allOf"][0]:
            node = schema["$defs"][node["allOf"][0]["$ref"].split("/")[-1]]
        else:
            return node


def persist_experiment_record(
    working_dir: Path,
    circuit: Path,
    job_id: str = "exp_1",
    *,
    status: str = "completed",
    owner_pid: int = 0,
    expanded: int = 0,
) -> Path:
    """Write one experiment record for *circuit* into *working_dir*'s store.

    The record and the per-circuit index entry are what a later session finds,
    so a test about loading persisted work writes them the way the coordinator
    does rather than reaching into the registry.
    """
    from ltspice_mcp.lib import experiment_store
    from ltspice_mcp.lib.store import Store

    job = ExperimentJob(
        job_id=job_id,
        request_id=f"request-{job_id}",
        fingerprint="fingerprint",
        canonicalizer_version=1,
        control_token="control-token",
        store_path=Store(working_dir).job_record(job_id),
        cases=[],
        sources=[
            SourceRecord(
                circuit=circuit.stem,
                path=circuit.resolve(),
                sha256="a" * 64,
                staged_deck=circuit,
                simulator="ltspice",
            )
        ],
        simulator="ltspice",
        completeness=Completeness(declared=1, expanded=expanded),
        status=typing.cast(typing.Any, status),
        owner_pid=owner_pid,
        completed_at=now() if status == "completed" else None,
    )
    path = experiment_store.save_job(job)
    experiment_store.register_circuits(job, working_dir)
    return path


class SyncApi(ApiMethodsMixin):
    """Synchronous host that exercises the public mixin over a real state.

    Stands in for :class:`ltspice_mcp.api.Api` where the private loop thread
    and the process lease are not what a test is about: every call runs to
    completion on a throwaway loop, and the marshalling flags are discarded.
    """

    def __init__(self, state: SessionState) -> None:
        self._state = state
        # The mixin's detached-owner surface needs the same two attributes a
        # real Api carries: which constructor arguments an owner reproduces,
        # and where the owners this host spawned are remembered.
        self._boot = _detach.boot_spec(state.working_dir, None, {})
        self._detached_children: list[subprocess.Popen[bytes]] = []

    def _check_process_and_thread(self) -> None:
        return None

    def _call(
        self,
        coroutine: Coroutine[typing.Any, typing.Any, _T],
        *,
        cancelable: bool = False,
        cancel_on_interrupt: bool = False,
        preserve_interrupt: bool = False,
    ) -> _T:
        del cancelable, cancel_on_interrupt, preserve_interrupt
        return asyncio.run(coroutine)


def patch_stub_bootstrap(monkeypatch: pytest.MonkeyPatch, state: object) -> None:
    """Make a real ``Api()`` adopt ``state`` instead of bootstrapping its own."""

    async def bootstrap(**kwargs: object) -> BootstrapResult:
        del kwargs
        return BootstrapResult(
            state=typing.cast(SessionState, state),
            preloaded_circuits=0,
        )

    monkeypatch.setattr(_api_session, "bootstrap_library_engine", bootstrap)


#: How often a waiting test looks again. Short enough that a test that is
#: about to pass does not pay for the poll, long enough not to spin.
_POLL_INTERVAL_S = 0.01

#: How long a test waits for something it expects before calling it a hang.
#: A cap, never a claim about speed: a wait returns the moment its condition
#: holds, so a generous value costs nothing when the code is right, and a
#: slow runner (Windows, a loaded CI box, a jitter seed) cannot fail a correct
#: test. ``tests/test_test_hygiene.py`` holds the suite's waits to it.
#: Who reads the suite's LTspice decks and exports where a test does not name
#: a build: LTspice, of no known build (``hierarchy.SemanticProfile``).
LTSPICE_READER = SemanticProfile("ltspice")

LIVENESS_S = 30.0


async def job_done(
    state: SessionState,
    job: ExperimentJob,
    *,
    wait_for: WaitFor = "all",
    timeout_s: float = LIVENESS_S,
) -> bool:
    """Whether ``job``, or with ``wait_for="runs"`` its runs, finished within
    ``timeout_s``: the registry's one wait, read as a yes or no."""
    waited, timed_out = await state.job_registry.wait(job, timeout_s, wait_for=wait_for)
    # A wait nothing here can end answers at once without timing out.
    return not timed_out and not state.job_registry.wait_cannot_end(waited, wait_for)


async def coordinator_returned(state: SessionState, job: ExperimentJob) -> None:
    """Wait, up to ``LIVENESS_S``, for the coordinator running ``job`` to return."""
    task = state.job_registry.live[job.job_id].task
    assert task is not None
    await asyncio.wait_for(asyncio.shield(task), LIVENESS_S)


def header(
    plot,
    variables,
    points,
    *,
    index=0,
    dialect="ngspice",
    offset="0",
    flags=("real",),
    command=None,
    value_bytes=8,
):
    """Synthetic validated metadata for a plot of ``variables`` as
    ``(name, declared type)``; no file or dependency construction."""
    from ltspice_mcp.lib.raw_header import RawPlotHeader, RawVariable

    fields = (
        ("Title", "numeric example"),
        ("Plotname", plot),
        ("Flags", " ".join(flags)),
        ("No. Variables", str(len(variables))),
        ("No. Points", str(points)),
        ("Offset", offset),
    )
    return RawPlotHeader(
        index=index,
        header_offset=0,
        encoding="utf-8",
        text_codec="utf-8",
        fields=fields if command is None else (*fields, ("Command", command)),
        plot_name=plot,
        flags=flags,
        variable_count=len(variables),
        point_count=points,
        variables=tuple(
            RawVariable(i, name, kind, ()) for i, (name, kind) in enumerate(variables)
        ),
        dialect=dialect,
        dialect_evidence=("explicit",),
        storage="binary",
        storage_order="point-major",
        value_bytes=(value_bytes,) * len(variables),
        payload_offset=0,
        payload_end=0,
        payload_bytes=0,
        numeric_bytes=points * len(variables) * 8,
    )


def make_raw_mock(
    trace_names: list[str] | None = None,
    axis: typing.Any = None,
    waves: dict[str, typing.Any] | None = None,
    plotname: str = "Transient Analysis",
    *,
    steps: list[int] | None = None,
    step_axes: list[typing.Any] | None = None,
    dialect: str = "ltspice",
) -> typing.Any:
    """A decoded raw of one plot built from analytic waves, read as the server
    reads a parsed file: each trace typed as its simulator would type it.

    With nothing given it is a 100-point transient sine on ``V(out)``; the axis
    defaults to the ``time`` wave. ``steps`` repeats the waves once a step;
    ``step_axes`` gives each step its own axis instead, the other traces zero.
    """
    import numpy as np

    from ltspice_mcp.lib.decoded_raw import DecodedPlot, DecodedRaw
    from ltspice_mcp.lib.result_kinds import plot_analysis

    if waves is None:
        t = np.linspace(0, 1, 100)
        waves = {"time": t, "V(out)": np.sin(2 * np.pi * t)}
    names = list(trace_names if trace_names is not None else ["time", "V(out)"])
    analysis = plot_analysis(plotname, "")
    # A sampled plot's axis is its first variable, named and typed as its
    # simulator types it; a caller may name only the traces and give the axis
    # apart, as a reader asks for it apart.
    axis_type = {"transient": "time", "ac": "frequency", "noise": "frequency"}.get(analysis)
    if axis_type is not None and names[0].lower() != axis_type:
        names.insert(0, axis_type)
    if axis_type is not None or analysis == "dc":
        if axis is not None:
            waves = {**waves, names[0]: axis}
        elif names[0] not in waves:
            waves = {**waves, names[0]: waves.get("time", np.linspace(0, 1, 100))}
    points = len(np.asarray(waves.get(names[0], next(iter(waves.values())))))
    arrays = [np.asarray(waves.get(name, np.zeros(points))) for name in names]
    complex_values = any(np.iscomplexobj(wave) for wave in arrays)
    if complex_values:
        arrays = [wave.astype(complex) for wave in arrays]

    def declared(index: int, name: str) -> str:
        if index == 0 and axis_type is not None:
            return axis_type
        if name.startswith("@"):
            return "notype"  # ngspice's word for a device parameter it cannot type
        if re.match(r"i[a-z]?\(", name, re.IGNORECASE):
            return "device_current" if dialect == "ltspice" else "current"
        return "voltage"

    if step_axes is not None:
        lengths = [len(step_axis) for step_axis in step_axes]
        stacked = np.concatenate([np.asarray(step_axis) for step_axis in step_axes])
        arrays = [stacked, *(np.zeros(len(stacked), dtype=wave.dtype) for wave in arrays[1:])]
    else:
        # More than one step repeats the waves once a step, each restarting its axis.
        lengths = [points] * (len(steps) if steps else 1)
        arrays = [np.tile(wave, len(lengths)) for wave in arrays]
    count, total = len(lengths), sum(lengths)
    flags = ("complex" if complex_values else "real", *(("stepped",) if count > 1 else ()))
    plot_header = header(
        plotname,
        [(name, declared(i, name)) for i, name in enumerate(names)],
        total,
        dialect=dialect,
        flags=flags,
        command="LTspice 26" if dialect == "ltspice" else dialect,
        value_bytes=16 if complex_values else 8,
    )
    if count == 1:
        return DecodedRaw([DecodedPlot(plot_header, arrays, snapshot_id="analytic-test-input")])
    plot = DecodedPlot(
        plot_header,
        arrays,
        snapshot_id="analytic-test-input",
        steps=[{"step": float(index)} for index in range(count)],
        step_offsets=[sum(lengths[:index]) for index in range(count)],
    )
    return DecodedRaw([plot])


def check_in(ready: typing.Any, start: typing.Any, entered: typing.Any, timeout_s: float) -> None:
    """A child process's half of ``release_into_held_request_gate``.

    Reports on ``ready``, waits for ``start``, then counts itself into
    ``entered`` just before it submits. Raises ``TimeoutError`` when ``start``
    is never set.
    """
    ready.put(None)
    if not start.wait(timeout_s):
        raise TimeoutError("start was never released")
    with entered.get_lock():
        entered.value += 1


def release_into_held_request_gate(
    work_dir: Path,
    request_id: str,
    ready: typing.Any,
    start: typing.Any,
    entered: typing.Any,
    count: int,
    timeout_s: float,
) -> None:
    """Put ``count`` child processes in flight on one request at once.

    Waits for every child to report ready (``check_in``), then holds the
    request's gate while it releases them and until all have counted in. No
    submission can complete while the gate is held, so they meet there rather
    than running one after the other.
    """
    from ltspice_mcp.lib.filelock import file_lock
    from ltspice_mcp.lib.store import Store

    for _ in range(count):
        ready.get(timeout=timeout_s)
    store = Store(work_dir)
    store.ensure_root()
    with file_lock(store.request_lock(request_id)):
        start.set()
        wait_until(
            lambda: entered.value == count,
            timeout_s=timeout_s,
            what=f"all {count} processes to enter their submission",
        )


def wait_until(
    predicate: Callable[[], _T | None],
    *,
    timeout_s: float = LIVENESS_S,
    what: str = "the condition",
    interval_s: float = _POLL_INTERVAL_S,
) -> _T:
    """Block until ``predicate`` is truthy, failing the test at the deadline.

    Returns what the predicate returned, so a test can wait for a thing and
    take it in one step. The bound is there to catch a hang, never to assert a
    latency: what these tests wait on — a case admitted through a concurrency
    gate, a process leaving the process table — takes as long as the box is
    busy, so a fixed sleep before the assertion is what this replaces.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            pytest.fail(f"timed out after {timeout_s:g}s waiting for {what}")
        time.sleep(interval_s)


def written(path: Path, parse: Callable[[str], _T]) -> Callable[[], _T | None]:
    """A poll predicate for a file another process writes: its parsed content
    once it parses, else None.

    ``path.exists`` is the wrong thing to wait on: a writer that opens the file
    and then writes makes it exist, empty, before its content lands, so a test
    that waits for existence and then reads can read nothing. Waiting until the
    content parses waits for what the test is about to read.
    """

    def probe() -> _T | None:
        try:
            return parse(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Not there yet, not readable yet (Windows refuses a file another
            # process holds), or only part of it written.
            return None

    return probe


async def await_until(
    predicate: Callable[[], _T | None] | Callable[[], Awaitable[_T | None]],
    *,
    timeout_s: float = LIVENESS_S,
    what: str = "the condition",
    interval_s: float = _POLL_INTERVAL_S,
) -> _T:
    """:func:`wait_until` for a coroutine — the same bound, without blocking the
    loop. The predicate may itself be a coroutine function, for a condition
    that takes a call to read, such as asking a tool whether it is busy."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        value = predicate()
        if inspect.isawaitable(value):
            value = await value
        if value:
            return typing.cast(_T, value)
        if loop.time() >= deadline:
            pytest.fail(f"timed out after {timeout_s:g}s waiting for {what}")
        await asyncio.sleep(interval_s)


def staged_decks(
    cases: list[ExperimentCase],
    sources: list[SourceRecord],
) -> Callable[[], Awaitable[StagedDecks]]:
    """A staging pass for decks a test has already built.

    ``ExperimentRunRequest`` takes a callable because real staging copies files
    inside the request gate; a test that has its cases in hand hands them back
    from one.
    """

    async def stage() -> StagedDecks:
        return StagedDecks(cases=cases, sources=sources)

    return stage


def make_experiment_job(
    state: SessionState,
    *,
    job_id: str,
    count: int = 1,
    status: str = "completed",
    case_id: str | None = None,
    run_index: int | None = None,
    raw: Path | None = None,
    netlist: Path | None = None,
) -> ExperimentJob:
    """ExperimentJob registered on ``state``, for the Python API door tests.

    ``count`` expands that many synthetic cases (``case-0000``…), each with its
    own unwritten artifact pair. ``case_id`` / ``run_index`` name a single case
    instead, and ``raw`` points every case at one real recorded artifact pair —
    which is what the run-addressing tests resolve through. ``netlist`` is
    copied in as the job's deck, for a reader that consults what the deck
    says; without it the deck is a bare ``.tran``.
    """
    deck = state.working_dir / f"{job_id}.cir"
    if netlist is None:
        deck.write_text(".tran 1m\n.end\n", encoding="utf-8")
    else:
        deck.write_bytes(netlist.read_bytes())
    complete = status == "completed"
    cases = [
        ExperimentCase(
            case_id=case_id or f"case-{index:04d}",
            run_index=index if run_index is None else run_index,
            circuit="dut",
            circuit_path=deck,
            staged_deck=deck,
            deck_sha256="a" * 64,
            assignments={"R": index},
            status="produced" if complete else "queued",
            raw_file=raw or state.working_dir / f"case-{index}.raw",
            log_file=(raw or state.working_dir / f"case-{index}.raw").with_suffix(".log"),
        )
        for index in range(count)
    ]
    job = ExperimentJob(
        job_id=job_id,
        request_id=f"request-{job_id}",
        fingerprint="fingerprint",
        canonicalizer_version=1,
        control_token="control-token",
        store_path=state.working_dir / f"{job_id}.json",
        cases=cases,
        sources=[
            SourceRecord(
                circuit="dut",
                path=deck,
                sha256="a" * 64,
                staged_deck=deck,
                simulator="ltspice",
            )
        ],
        simulator="LTspice",  # as a run records it: the class name
        completeness=Completeness(
            declared=count,
            expanded=count,
            submitted=count if complete else 0,
            produced=count if complete else 0,
        ),
        status=typing.cast(typing.Any, status),
        completed_at=now() if complete else None,
    )
    state.add_experiment_job(job, already_persisted=True)
    return job


def copied_sheet(directory: Path, name: str = "amp") -> Path:
    """A sheet of the suite's (``Draft1.asc``) copied to ``directory`` as ``name``."""
    sheet = directory / f"{name}.asc"
    shutil.copyfile(FIXTURES_DIR / "Draft1.asc", sheet)
    return sheet


def job_that_ran(
    state: SessionState,
    sheet: Path,
    work_dir: Path,
    *,
    job_id: str = "placed",
    **job: typing.Any,
) -> Path:
    """A finished job ``job_id`` that ran ``sheet`` (or a netlist) as it is now,
    its results (a recorded LTspice run) in a folder of the job's own under
    another name. Returns the results file."""
    from ltspice_mcp.lib.deck_staging import sha256_file

    kept = work_dir / "runs" / job_id
    kept.mkdir(parents=True)
    raw = stage_recorded_fixture(kept, "ltspice_tran_rc")
    made = make_experiment_job(state, job_id=job_id, raw=raw, **job)
    for case in made.cases:
        case.circuit_path = sheet
    made.sources[0].path = sheet
    made.sources[0].sha256 = sha256_file(sheet)
    return raw


class _FakeSession:
    """Stub MCP session for a request that asked for no progress: a report
    is dropped, as the real session drops it."""

    client_capabilities = None

    async def report_progress(
        self, progress: float, total: float | None = None, message: str | None = None
    ) -> None:
        pass


def fake_request_context(state: SessionState, method: str = "tools/call"):
    """The per-request context a dispatch-level test drives a handler with.

    A real ``ServerRequestContext`` around a stub session, so the handlers run
    against a plain SessionState without a live connection.
    """
    from typing import cast

    from mcp.server.context import ServerRequestContext
    from mcp.server.session import ServerSession
    from mcp.types.version import LATEST_HANDSHAKE_VERSION

    return ServerRequestContext(
        session=cast(ServerSession, _FakeSession()),
        lifespan_context={"state": state},
        protocol_version=LATEST_HANDSHAKE_VERSION,
        method=method,
    )


def call_tool_params(name: str, arguments: dict | None = None):
    """The ``tools/call`` params a dispatch-level test hands to ``call_tool``."""
    from mcp import types

    return types.CallToolRequestParams(name=name, arguments=arguments)


async def dispatch(state: SessionState, tool: str, arguments: dict | None = None):
    """One ``tools/call`` through the server's own dispatch (``server.call_tool``),
    as a client reaches the server."""
    from ltspice_mcp.server import call_tool

    return await call_tool(fake_request_context(state), call_tool_params(tool, arguments))


async def dispatched(state: SessionState, tool: str, **arguments: typing.Any) -> dict:
    """The ``structuredContent`` of one ``tools/call`` through the server's dispatch."""
    result = await dispatch(state, tool, arguments)
    data = result.structured_content
    assert data is not None, result.content
    return data


async def inspect_whole(state: SessionState, query: dict[str, typing.Any]) -> dict:
    """One ``inspect`` query's entry through the server's dispatch, each list
    its reply cut read on to its end through the cursor the reply gave it."""

    def at(entry: dict, pointer: str) -> list:
        node: typing.Any = entry
        for part in pointer.strip("/").split("/"):
            node = node[int(part)] if isinstance(node, list) else node[part]
        return node

    (entry,) = (await dispatched(state, "inspect", queries=[query]))["results"]
    for pointer, held in (entry.get("cut") or {}).items():
        rows, cursor = at(entry, pointer), held.get("next")
        while cursor is not None:
            page = await read_page_entry(state, cursor)
            rows.extend(at(page, pointer))
            cursor = page["cut"][pointer].get("next")
    return entry


async def read_page_entry(state: SessionState, cursor: str, **arguments: typing.Any) -> dict:
    """The page a cut entry's ``next`` names, read with the page call
    (``inspect`` kind ``page``): the ``reply`` of its entry, in the output
    schema of the tool whose reply it is a page of."""
    (entry,) = (
        await dispatched(
            state, "inspect", queries=[{"kind": "page", "cursor": cursor}], **arguments
        )
    )["results"]
    assert entry["ok"], entry
    return entry["reply"]


def advertised_input_schemas() -> dict[str, dict[str, typing.Any]]:
    """Every registered tool's input schema, as ``tools/list`` advertises it."""
    from ltspice_mcp.tools._base import registry

    return {rt.definition.name: rt.definition.input_schema for rt in registry._registered}


def property_names(schema: typing.Any) -> set[str]:
    """Every property name anywhere in a JSON schema, its definitions included."""
    names: set[str] = set()
    if isinstance(schema, dict):
        if isinstance(schema.get("properties"), dict):
            names.update(schema["properties"])
        for value in schema.values():
            names |= property_names(value)
    elif isinstance(schema, list):
        for item in schema:
            names |= property_names(item)
    return names


def tool_text(result) -> str:
    """The message a tool result carries: a failed call's ``error``, or any
    other reply's one text block, which follows any image."""
    from mcp import types

    structured = result.structured_content or {}
    if result.is_error and isinstance(structured.get("error"), str):
        return structured["error"]
    (block,) = [block for block in result.content if isinstance(block, types.TextContent)]
    return block.text


def text_json(result) -> dict:
    """A reply's one text block, parsed: the server writes it as the reply's
    ``structuredContent`` serialized."""
    import json

    from mcp import types

    (block,) = [block for block in result.content if isinstance(block, types.TextContent)]
    return json.loads(block.text)


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    """Temporary working directory for tests."""
    return tmp_path


_spawned: dict[int, psutil.Process] = {}
"""Each process the running test started, by pid, identified as it started."""


@pytest.fixture(autouse=True)
def _identify_spawned_processes(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Record every process a test starts, by pid and start time, as it starts.

    ``process_running`` reads this record: a pid alone does not name a process
    on Windows, which hands a freed pid to the next process quickly, and with
    parallel test workers starting processes all the time a reaped worker's pid
    can name a stranger a moment later.
    """
    spawn = subprocess.Popen.__init__

    def identified(self: subprocess.Popen[typing.Any], *args: typing.Any, **kwargs: typing.Any):
        spawn(self, *args, **kwargs)
        with contextlib.suppress(psutil.Error):
            _spawned[self.pid] = psutil.Process(self.pid)

    monkeypatch.setattr(subprocess.Popen, "__init__", identified)
    yield
    _spawned.clear()


def identify(pid: int) -> psutil.Process | None:
    """The process ``pid`` names now, by pid and start time; None if it has exited.

    Call it while the process is known to run: once it exits, the pid may
    name another.
    """
    try:
        return psutil.Process(pid)
    except psutil.NoSuchProcess:
        return None


_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0
_ERROR_INVALID_PARAMETER = 87


@functools.cache
def _kernel32() -> typing.Any:
    if sys.platform != "win32":
        raise OSError("process handles are asked on Windows only")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


@contextlib.contextmanager
def _held(pid: int) -> Iterator[bool]:
    """Hold ``pid`` to one process for a check, yielding whether it has exited.

    psutil reads a Windows process as running when its exit code is 259, the
    value Windows reports for a live one, or when its pid is still listed,
    which it can be after the process has exited. A handle asks the process
    itself, and while it is open the pid cannot pass to another process, so a
    check by start time made under it is about the same one. Elsewhere a
    process is there until it is reaped, which is what a test there means.
    """
    if sys.platform != "win32":
        yield False
        return
    kernel = _kernel32()
    handle = kernel.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        # No process has the pid. A refusal for any other reason leaves the
        # answer to psutil.
        yield ctypes.get_last_error() == _ERROR_INVALID_PARAMETER
        return
    try:
        yield kernel.WaitForSingleObject(handle, 0) == _WAIT_OBJECT_0
    finally:
        kernel.CloseHandle(handle)


def process_running(process: psutil.Process | int | None, created: float | None = None) -> bool:
    """Whether a process a test means still runs.

    Pass what ``identify`` returned, or a pid with the start time
    (``psutil.Process.create_time``) taken while it ran. A bare pid is matched
    against the start time recorded when this test started it, and only a pid
    this test did not start falls back to the pid alone, which names a process
    only where pids are not soon reused. A process that has exited is not
    running, though psutil may still find it on Windows (``_held``).
    """
    if process is None:
        return False
    pid = process.pid if isinstance(process, psutil.Process) else process
    with _held(pid) as exited:
        if exited:
            return False
        if isinstance(process, psutil.Process):
            return process.is_running()
        if created is not None:
            try:
                return psutil.Process(process).create_time() == created
            except psutil.NoSuchProcess:
                return False
        started = _spawned.get(process)
        if started is not None:
            return started.is_running()
        return psutil.pid_exists(process)


def _production_parser() -> parser_process.WarmParser | None:
    from ltspice_mcp.lib.parser_service import PROCESS_LIMITS

    return parser_process._SHARED.get(PROCESS_LIMITS)


def _spoiled(warm: parser_process.WarmParser) -> bool:
    """Whether the shared tree is no longer as clean as a new one: its process
    ended, its replies closed, it holds another process or a close of it was
    not confirmed."""
    tree = warm._tree
    if warm._unconfirmed is not False:
        return True
    return tree is not None and (
        tree.process.poll() is not None or tree.closed_replies or not tree.contained()
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown() -> Iterator[None]:
    """Check the parser trees once every fixture of the test is torn down."""
    try:
        return (yield)
    finally:
        _close_parser_trees()


def _close_parser_trees() -> None:
    """Leave the process's shared parser tree for the next test only while it
    is as clean as a new one, and fail a test that left any other tree.

    The server keeps one tree per process and its sessions share it, so the
    suite does too: each test reads through the tree the last one kept. A
    tree a test made of its own, an entry under other limits, or a shared tree
    whose process ended or that holds more than its worker does not outlive
    the test; closing one must be confirmed.

    It runs from ``pytest_runtest_teardown`` after the test's fixtures, not as
    a fixture of the test: a fixture can be torn down before ``monkeypatch``
    is undone, when a plugin's fixture requested ``monkeypatch`` first, and
    the check would then read the tree through the test's patches and judge
    the closes of the test's stand-ins.
    """
    production = _production_parser()
    kept = production._tree if production is not None else None
    left = [tree for tree in list(parser_process._LIVE_TREES) if tree is not kept]
    confirmed = all([tree.close() for tree in left])
    for limits, warm in list(parser_process._SHARED.items()):
        if warm is not production:
            confirmed = warm.close() and confirmed
            parser_process._SHARED.pop(limits, None)
    unconfirmed = False
    if production is not None and _spoiled(production):
        unconfirmed = production._unconfirmed is not False
        production._unconfirmed = False  # Reported here, not by the next test's read.
        confirmed = production.close() and confirmed
    if left:
        pytest.fail(f"the test left {len(left)} parser tree(s) besides the shared one running")
    if unconfirmed or not confirmed:
        pytest.fail("a parser tree's close was not confirmed")


@pytest.fixture
def fresh_parser() -> Iterator[None]:
    """A new shared parser for the test, closed after it, so the test sees the
    starts and ends of its own trees and its sessions are the parser's only
    users (the sessions of earlier tests never released theirs)."""

    def replaced() -> None:
        from ltspice_mcp.lib.parser_service import PROCESS_LIMITS

        production = parser_process._SHARED.pop(PROCESS_LIMITS, None)
        if production is not None:
            assert production.close(), "the shared parser tree's close was not confirmed"

    replaced()
    yield
    replaced()


@pytest.fixture(autouse=True)
def _close_hidden_desktop() -> Iterator[None]:
    """Close the desktop a test's simulator launches were made on.

    A session closes it when it shuts down, which a test's session usually
    never does, and detection takes the ``hidden_desktop`` setting from
    whatever configuration a test loaded: both are put back, so one test's
    choice is not the next one's.
    """
    yield
    hidden_desktop.configure(enabled=True)
    hidden_desktop.close_shared()


@pytest.fixture
def quick_looks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Look for a message box often, so a test of one does not wait out two
    looks at the pace a server keeps. The rule that it be seen twice is the
    same."""
    # timing: how often to look, not how long to wait; the box stays until the program is ended
    monkeypatch.setattr(hidden_desktop, "DIALOG_LOOK_S", 0.05)


@pytest.fixture
def settled_stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every source's stat stamp counts as settled when it is read.

    The first parse of a file then records its stamp, and later reads of the
    unchanged file are answered without a parser process, however soon after
    the test wrote it. A change the test makes afterwards still moves the
    stamp: it follows at least one parser run, which outlasts a filesystem
    timestamp tick, and a slower machine only widens that gap.
    """
    monkeypatch.setattr(parser_service, "_now_ns", lambda: time.time_ns() + 3600 * 10**9)


def start_when(
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    ready: Callable[..., object],
    *,
    what: str,
) -> None:
    """Hold each call of the coroutine method ``owner.name`` until ``ready``
    holds, then run it unchanged.

    For a bound that starts its clock when that method is called (a run
    timeout, a job deadline's watch, a snippet's timeout): the clock then
    starts once the state the test reads exists, however long the work before
    it took, and everything the bound does once it runs out is the real code.
    ``ready`` gets the call's arguments and may be a coroutine function; every
    later call waits on it too, so it should stay true once it holds.
    """
    original = getattr(owner, name)

    @functools.wraps(original)
    async def once_ready(*args: object, **kwargs: object) -> object:
        await await_until(lambda: ready(*args, **kwargs), what=what)
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner, name, once_ready)


@pytest.fixture
def parser_deadline_passed(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Set it, and the supervisor finds the deadline of the parser call it is
    waiting on has passed; clear it, and it reads the real clock again.

    A test of what a passed deadline does gives its call ``LIVENESS_S``, waits
    for the decoder to be where the test needs it, and then sets this. Only
    the supervisor's own reads move with it (``parser_process._deadline_clock``):
    the checks around a parse keep the real clock.
    """
    passed = threading.Event()
    monkeypatch.setattr(
        parser_process,
        "_deadline_clock",
        lambda: float("inf") if passed.is_set() else time.monotonic(),
    )
    return passed


@pytest.fixture
def unsettled_stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """No source's stat stamp ever settles, so every read reaches a parser
    process and the worker's own content-cache reply is what serves a repeat."""
    monkeypatch.setattr(parser_service, "_now_ns", lambda: 0)


@pytest.fixture
def project_dir(work_dir: Path) -> Path:
    """A circuit folder inside the working directory but apart from its store.

    A circuit sitting in the working directory itself shares a folder with the
    ``.ltspice-mcp/`` store, so a test there cannot see what was written beside
    the circuit. One here can: the folder holds only what the test put in it.
    """
    project = work_dir / "project"
    project.mkdir()
    return project


@pytest.fixture
def config(work_dir: Path) -> ServerConfig:
    """ServerConfig pointing at tmp working directory, sandboxed to it.

    Its config file is one nothing writes (``write_config`` off, and outside
    the working directory, whose contents tests inspect): a session re-reads
    its sandbox from that file whenever the file changes, so the sandbox stays
    the one given here. Its symbol library is the suite's own, configured as a
    user configures one (``symbol_paths``), so a session built from it finds
    the same symbols on every machine.
    """
    return ServerConfig(
        working_dir=work_dir,
        allowed_paths=[work_dir],
        log_level="DEBUG",
        config_path=work_dir.parent / f"{work_dir.name}.ltspice-mcp.toml",
        write_config=False,
        symbol_paths=[_FIXTURE_SYMBOLS],
    )


@pytest.fixture(autouse=True)
def _settle_sessions(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Stop and settle, at teardown, every session an async test created.

    A test that returns while a job it started is still running leaves the
    job's launch thread behind. The test's event loop closes and cancels the
    job's coroutine, but not that thread, which then submits the run to the
    simulator and parses its log after the test's ``monkeypatch`` patches are
    undone, inside whichever test runs next. So each ``SessionState`` an async
    test creates is recorded here, and at teardown, on the test's own loop and
    before its ``monkeypatch`` patches are undone (this fixture requests
    ``monkeypatch``), its running jobs are stopped the way a server shutdown
    stops them and its work is awaited through ``settled()``.

    A sync test has no loop to settle on, and a test on a module-scoped loop
    shares its sessions with the other tests of the module, so both are left
    alone, as is a session with work on another loop (a ``SyncApi`` call's
    own), which cannot be awaited from this one.
    """
    if not pytest_asyncio.is_async_test(request.node):
        yield
        return
    if "_function_scoped_runner" not in request.fixturenames:
        if not any(name.endswith("_scoped_runner") for name in request.fixturenames):
            pytest.fail(
                "no pytest-asyncio runner found for an async test; its sessions would not be settled"
            )
        yield
        return
    runner = request.getfixturevalue("_function_scoped_runner")
    created: list[SessionState] = []
    create = SessionState.create.__func__  # type: ignore[attr-defined]

    def recorded(cls: type[SessionState], *args: typing.Any, **kwargs: typing.Any) -> SessionState:
        state = create(cls, *args, **kwargs)
        created.append(state)
        return state

    monkeypatch.setattr(SessionState, "create", classmethod(recorded))
    yield

    async def stop_and_settle() -> None:
        loop = asyncio.get_running_loop()
        for state in created:
            pending = state.pending()
            if not pending or any(task.get_loop() is not loop for task in pending):
                continue
            try:
                async with asyncio.timeout(LIVENESS_S):
                    await state.job_registry.cancel_running(state.runners, state)
                    await state.settled()
            except TimeoutError:
                pytest.fail(
                    f"the work of the session in {state.working_dir} did not settle at teardown"
                )

    runner.run(stop_and_settle())


@pytest.fixture
def state_no_sim(config: ServerConfig) -> SessionState:
    """SessionState with no simulators available (degraded mode)."""
    return SessionState.create(config, available={})


@pytest.fixture
def state_with_sim(config: ServerConfig) -> SessionState:
    """SessionState with a (fake) default simulator, so handlers that guard on
    simulator availability (e.g. cancel_job's require_simulator) get past it."""
    return SessionState.create(config, available={"fake": FakeSim})


@pytest.fixture
def unpaired_state_no_sim(config: ServerConfig) -> SessionState:
    """``state_no_sim`` with the log pairing check off, for a test that stages
    one recording's log beside another recording's raw on purpose: that log
    names another run than the raw does (``tests/test_log_pairing.py``)."""
    return SessionState.create(dataclasses.replace(config, check_log_pairing=False), available={})


@pytest.fixture
def unpaired_state_with_sim(config: ServerConfig) -> SessionState:
    """``state_with_sim`` with the log pairing check off, as
    ``unpaired_state_no_sim``."""
    return SessionState.create(
        dataclasses.replace(config, check_log_pairing=False), available={"fake": FakeSim}
    )


@pytest.fixture(scope="session")
def _asc_symbol_cache() -> Iterator[Path]:
    """Warm AscEditor's class-level symbol cache with the .asy fixtures once.

    ``AscEditor._asy_file_find`` otherwise walks ``os.path.curdir`` (the project
    root, with ``.venv`` and ``.git``) on every cold load — ~1s per symbol
    lookup. Keeping the cache warm across the session eliminates that walk for
    every test after the first.
    """
    for asy in _FIXTURE_SYMBOLS.glob("*.asy"):
        AscEditor.symbol_cache[asy.name] = str(asy)
    yield _FIXTURE_SYMBOLS
    AscEditor.symbol_cache = {}


@pytest.fixture
def asc_symbols(_asc_symbol_cache: Path) -> Iterator[Path]:
    """Point spicelib's schematic editor at the .asy fixture library for this test.

    The server's own lookups read the session's library, which the ``config``
    fixture already makes the suite's. spicelib's editor, which still opens
    sheets, keeps its search paths as class attributes, so they are set here.
    Re-asserted per test rather than once per session: starting a session (any
    Api or server test) sets them process-wide to the host's real LTspice
    symbol library and never puts them back, so a session-scoped assignment
    would lose to whichever test ran first in the worker.
    """
    previous_paths = AscEditor.custom_lib_paths
    AscEditor.set_custom_library_paths(str(_FIXTURE_SYMBOLS))
    try:
        yield _FIXTURE_SYMBOLS
    finally:
        AscEditor.custom_lib_paths = previous_paths


@pytest.fixture
def suite_symbols_only(asc_symbols: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """spicelib's editor finds symbols beside a sheet and in the suite's stand-in
    library only, and its process-wide symbol cache starts empty and is put
    back afterwards.

    The server's lookups need nothing here: a session or a resolver built from
    the suite's library (``config``, ``_schematic_fixtures.suite_resolver``)
    already searches no LTspice library the machine has. A test that records
    what the server says of the suite's sheets uses this so spicelib, which
    still opens the sheets, agrees, and its record is the same on every machine.
    """
    monkeypatch.setattr(AscEditor, "simulator_lib_paths", [])
    monkeypatch.setattr(AscEditor, "symbol_cache", {})
    return asc_symbols


@pytest.fixture
def isolated_spicelib_symbol_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """spicelib caches a symbol's path by file name for the whole process; keep
    the temporary folders a test adds out of every later test."""
    monkeypatch.setattr(AscEditor, "symbol_cache", dict(AscEditor.symbol_cache))


@pytest.fixture
def asc_state(state_no_sim: SessionState, work_dir: Path, asc_symbols: Path) -> SessionState:
    """SessionState with .asc editor available and a Draft1.asc copied into work_dir."""
    dest = work_dir / "Draft1.asc"
    shutil.copy(_FIXTURE_DRAFT, dest)
    return state_no_sim


@pytest.fixture
def asc_file(asc_state: SessionState, work_dir: Path) -> Path:
    """Path to Draft1.asc within the test work_dir."""
    return work_dir / "Draft1.asc"


@pytest.fixture
def sample_netlist(work_dir: Path) -> Path:
    """Create a simple RC filter netlist and return its path."""
    p = work_dir / "rc_filter.cir"
    p.write_text(
        "* RC Low-Pass Filter\n"
        "R1 in out 1k\n"
        "C1 out 0 100n\n"
        "V1 in 0 AC 1\n"
        ".ac dec 100 1 1Meg\n"
        ".meas AC fc WHEN mag(V(out))=0.707\n"
        ".param Rval=1k\n"
        ".END\n"
    )
    return p


def exited_pid() -> int:
    """The pid of a process that has exited: what a dead owner's record holds."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.fixture(scope="module")
def live_peer_pid() -> Iterator[int]:
    """A real, live process that is not this one (a parallel session stand-in)."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    yield proc.pid
    proc.kill()
    proc.wait()


# ---------------------------------------------------------------------------
# PNG rasterizer absence
# ---------------------------------------------------------------------------
#
# The optional rasterizer is missing in one of two ways, and each must be
# reported as itself. Both fixtures fail the real imports the way the
# environment would, so the server's own loader decides which half is missing.

_RASTER_SUPPORT = raster.raster_support()

#: Skip a test that needs a real PNG where this host cannot make one.
needs_raster = pytest.mark.skipif(
    not _RASTER_SUPPORT.png, reason=f"no PNG rasterizer here: {_RASTER_SUPPORT.reason}"
)


#: Whether the server refuses a recoverable ngspice run on this host
#: (``recovery_startup_unsupported``), as it does on macOS. The server's own
#: check decides, from the capability table.
CONTROLLED_STARTUP_REFUSED = experiment_inputs._startup_unavailable("ngspice", platform_key())
CONTROLLED_STARTUP_REASON = (
    f"the server refuses a recoverable ngspice run on {platform_key()}: controlled "
    "ngspice startup is not verified there (recovery_startup_unsupported)"
)

#: Skip a test that runs a recoverable ngspice experiment where the server
#: refuses one.
needs_controlled_startup = pytest.mark.skipif(
    CONTROLLED_STARTUP_REFUSED, reason=CONTROLLED_STARTUP_REASON
)


class FailingImports(importlib.abc.MetaPathFinder):
    """Fails every import of a named module with its error, counting the
    attempts per module."""

    def __init__(self, errors: dict[str, Exception]) -> None:
        self._errors = errors
        self.attempts = dict.fromkeys(errors, 0)

    def find_spec(self, fullname, path, target=None):
        error = self._errors.get(fullname)
        if error is not None:
            self.attempts[fullname] += 1
            raise error
        return None


def not_installed(module: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(f"No module named {module!r}", name=module)


def fail_imports(monkeypatch: pytest.MonkeyPatch, errors: dict[str, Exception]) -> FailingImports:
    finder = FailingImports(errors)
    for module in errors:
        monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    # The loader keeps its first answer for the life of the process; start
    # from none so the answer is this test's.
    monkeypatch.setattr(raster, "_loaded", None)
    return finder


@pytest.fixture
def raster_dependency_missing(monkeypatch: pytest.MonkeyPatch) -> FailingImports:
    """resvg-py, a dependency, cannot be imported, nor is cairosvg installed:
    neither rasterizer imports."""
    return fail_imports(
        monkeypatch,
        {"resvg_py": not_installed("resvg_py"), "cairosvg": not_installed("cairosvg")},
    )


@pytest.fixture
def raster_native_missing(monkeypatch: pytest.MonkeyPatch) -> FailingImports:
    """resvg-py cannot be imported, and cairosvg is installed but libcairo is not.

    cairocffi opens the native library while it is imported, and reports a
    library it cannot find as an OSError, not an ImportError. The message is
    the one it builds on a host with no Cairo at all.
    """
    return fail_imports(
        monkeypatch,
        {
            "resvg_py": not_installed("resvg_py"),
            "cairosvg": OSError(
                'no library called "cairo-2" was found\n'
                'no library called "cairo" was found\n'
                'no library called "libcairo-2" was found'
            ),
        },
    )


# ---------------------------------------------------------------------------
# Machine-global state isolation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def _isolated_state_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point the global recently-touched-circuit index at this worker's own
    directory.

    Without it every test that touches a circuit reads and writes the machine's
    real ``~/.local/state/ltspice-mcp/recent.json``: one file, contended by all
    the xdist workers at once through a cross-process lock, and carrying entries
    left by earlier runs. Anything that counts what the startup preload found
    then depends on what a neighbouring worker happened to be doing. ``tmp_path``
    is per-worker, so this gives each its own index and leaves the developer's
    state directory alone.

    Tests that need a specific home still set ``LTSPICE_MCP_HOME`` themselves;
    function-scoped ``monkeypatch`` overrides this and restores it afterwards.
    """
    home = tmp_path_factory.mktemp("state-home")
    previous = os.environ.get("LTSPICE_MCP_HOME")
    os.environ["LTSPICE_MCP_HOME"] = str(home)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("LTSPICE_MCP_HOME", None)
        else:
            os.environ["LTSPICE_MCP_HOME"] = previous


# ---------------------------------------------------------------------------
# Output-schema conformance hook
# ---------------------------------------------------------------------------

# How many frames above a response helper the hook searches for the handler.
_FRAME_WINDOW = 25


_CHECK_FINDING_KEYS = frozenset({"rule_id", "severity", "at", "subject"})
_SHEET_FINDING_KINDS = frozenset(VALIDATION_WARNING_KINDS)


def _is_check_finding(value: dict) -> bool:
    """A lint or check finding in the shared shape (``FINDING_SCHEMA``)."""
    return value.keys() >= _CHECK_FINDING_KEYS and isinstance(value["at"], dict)


def _is_sheet_finding(value: dict) -> bool:
    """A sheet finding as ``edit_schematic`` reports it (``VALIDATION_WARNINGS_SCHEMA``)."""
    return "message" in value and value.get("kind") in _SHEET_FINDING_KINDS


#: Check findings about a file as a whole, which the file alone places, with
#: the reason no line or part can.
FILE_LEVEL_RULES: dict[str, str] = {
    "path_denied": (
        "The file named by an argument was refused, so it was never read. A refused "
        "include is placed at its directive's line instead."
    ),
}


def _placed(finding: dict) -> bool:
    """Whether a finding says where it is: a line, coordinates or a part reference."""
    if _is_check_finding(finding):
        at = finding["at"]
        evidence = finding.get("evidence")
        parts = (
            evidence.get("refs") or evidence.get("instances")
            if isinstance(evidence, dict)
            else None
        )
        if finding["rule_id"] in FILE_LEVEL_RULES and finding["subject"] in (
            at["file"],
            Path(at["file"]).name,
        ):
            return True
        return "line" in at or {"x", "y"} <= at.keys() or bool(parts)
    return (
        {"x", "y"} <= finding.keys()
        or bool(finding.get("points"))
        or {"from", "to"} <= finding.keys()
        or bool(finding.get("ref"))
        or bool(finding.get("refs"))
    )


def unplaced_findings(value: typing.Any, path: tuple = ()) -> Iterator[tuple[tuple, dict]]:
    """Every finding in a reply that says nowhere where it is, with its path.

    Design principle "A finding gives its place" (``docs/DESIGN.md``): a finding
    names the place, so the caller goes to it instead of searching the file.
    """
    if isinstance(value, dict):
        if (_is_check_finding(value) or _is_sheet_finding(value)) and not _placed(value):
            yield path, value
        items: typing.Iterable = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return
    for key, item in items:
        if isinstance(item, (dict, list)):
            yield from unplaced_findings(item, (*path, key))


def tool_modules() -> set[ModuleType]:
    """Every module of the ``ltspice_mcp.tools`` package."""
    import ltspice_mcp.tools as tools_pkg

    return {
        module
        for module in vars(tools_pkg).values()
        if isinstance(module, ModuleType) and module.__name__.startswith("ltspice_mcp.tools.")
    }


def declared_output_schemas() -> Iterator[tuple[ModuleType, Callable, dict]]:
    """Every handler in the tool modules that declares a ``structuredContent``
    contract (``@registry.tool`` or ``@declare_output_schema``), with its module
    and that schema. The one scan the reply checker and the schema walks use."""
    for module in tool_modules():
        for obj in vars(module).values():
            schema = getattr(obj, "__output_schema__", None)
            if schema is not None and callable(obj):
                yield module, obj, schema


#: Fields that continue a cut list from where it stopped.
CONTINUATIONS = frozenset({"next_cursor", "cursor", "next", "cut"})


def counts_what_was_left_out(name: str) -> bool:
    """Whether a field by this name counts the items a list left out:
    ``omitted``, ``*_omitted`` or ``*_truncated``. The reply checker below and
    the schema walk in ``tests/test_capped_lists_say_how_to_continue.py`` both
    read the names here, each on an integer field only."""
    return name == "omitted" or name.endswith(("_omitted", "_truncated"))


def cut_without_continuation(
    value: typing.Any, path: tuple = (), around: tuple[dict, ...] = ()
) -> Iterator[tuple]:
    """Every list a reply says it cut short that gives no way on: no cursor in
    it or around it within its reply item, and no hint, empty or absent,
    beside what says it was cut.

    A list says it was cut by a ``truncated: true`` flag, reported at the
    object that holds the flag, or by a count of what it left out above zero
    (an integer field :func:`counts_what_was_left_out` names), reported at the
    count.

    Design principle "Every check reports what's not covered" (``docs/DESIGN.md``): a list cut short says
    how to read the rest. ``tests/test_capped_lists_say_how_to_continue.py``
    holds the declared schemas to the same rule.
    """
    if isinstance(value, dict):
        cut = [
            (*path, key)
            for key, item in value.items()
            if counts_what_was_left_out(key)
            and isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0
        ]
        if value.get("truncated") is True:
            cut.insert(0, path)
        if cut and not (
            value.get("hint")
            or any(outer.get(key) for outer in (*around, value) for key in CONTINUATIONS)
        ):
            yield from cut
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                yield from cut_without_continuation(item, (*path, key), (*around, value))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                # A list's item is a reply item of its own.
                yield from cut_without_continuation(item, (*path, index), ())


#: What a hint holds when it names the page call (``continuation.page_call``).
NAMES_THE_PAGE_CALL = '{"kind": "page"'


def _sayings_within(value: typing.Any, key: str) -> Iterator[str]:
    """Every non-empty text under ``key`` in ``value``, at any depth: a
    ``hint``, or each of a ``warnings`` list."""
    if isinstance(value, dict):
        said = value.get(key)
        for text in said if isinstance(said, list) else [said]:
            if isinstance(text, str) and text:
                yield text
        items: typing.Iterable = value.values()
    elif isinstance(value, list):
        items = value
    else:
        return
    for item in items:
        yield from _sayings_within(item, key)


def _own_sayings(nodes: typing.Iterable[dict], key: str) -> Iterator[str]:
    """The non-empty texts under ``key`` of each of ``nodes`` itself."""
    for node in nodes:
        said = node.get(key)
        for text in said if isinstance(said, list) else [said]:
            if isinstance(text, str) and text:
                yield text


def cut_entries_without_a_way_on(
    value: typing.Any, path: tuple = (), around: tuple[dict, ...] = ()
) -> Iterator[tuple]:
    """Every ``cut`` entry that leaves entries out after the ones it holds
    and gives no way to read them, with its path.

    An entry with a ``next`` is read on with the page call, so a hint must
    name that call. An entry without one has no page to read: its answer's
    ``stored_answer`` says why no copy was kept, or a hint or a warning other
    than the page-call sentence says where the rest is (a series thinned to
    fit names the call that sends every point; a receipt with no job names
    where its runs are). The page-call sentence does not count for such an
    entry: it asks for a ``next`` the entry does not have. Either text may
    sit in the object that holds ``cut``, inside it, or around it.

    Design principle "Every check reports what's not covered" (``docs/DESIGN.md``):
    a list cut short says how to read the rest.
    """
    if isinstance(value, dict):
        cut = value.get("cut")
        if isinstance(cut, dict):
            # Around it, an object's own texts; inside it, every text.
            hints = [*_own_sayings(around, "hint"), *_sayings_within(value, "hint")]
            said = [*hints, *_own_sayings(around, "warnings"), *_sayings_within(value, "warnings")]
            not_kept = isinstance(value.get("stored_answer"), dict) and bool(
                value["stored_answer"].get("not_kept")
            )
            for pointer, entry in cut.items():
                if not isinstance(entry, dict) or entry.get("offset", 0) + entry.get(
                    "returned", 0
                ) >= entry.get("total", 0):
                    continue
                if entry.get("next"):
                    if not any(NAMES_THE_PAGE_CALL in text for text in hints):
                        yield (*path, "cut", pointer)
                elif not (not_kept or any(NAMES_THE_PAGE_CALL not in text for text in said)):
                    yield (*path, "cut", pointer)
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                yield from cut_entries_without_a_way_on(item, (*path, key), (*around, value))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                yield from cut_entries_without_a_way_on(item, (*path, index), around)


@pytest.fixture(scope="session", autouse=True)
def _enforce_output_schema_conformance():
    """Validate every structuredContent emitted during the suite against the
    emitting tool's declared output_schema.

    Motivating bug: check_job's batch branch emitted ``"error": null``
    against a schema typing error as a non-nullable string — every
    schema-validating MCP client (including the official python SDK) raised
    on every batch-job poll, and no test caught it because handler tests
    read structuredContent as a plain dict. This hook turns every existing
    handler test into a conformance test: the emitting handler is identified
    by walking the call stack for the nearest frame of a handler that declares
    an output schema (``@registry.tool`` or ``@declare_output_schema``), and
    that schema is enforced at the moment of emission.

    The walk looks at most ``_FRAME_WINDOW`` frames above the response
    helper. An emission with no schema-declaring frame inside that window is
    not validated and not reported: a response built outside any declared
    handler, or one nested deeper than the window, passes unchecked.

    The same hook holds every emission to the reply-field rule
    (``lib/reply_fields.py``): a reply that carries an empty list, an empty
    object, a null, a false flag or an implied sub-answer fails, unless the
    field is on the replying tool's ``ALWAYS_PRESENT`` list or the null stands
    for a number that is not finite (``sanitize_payload`` writes those and says
    so in ``warnings``). The replying tool is found on the call stack, apart
    from the one the reply builder was told, so a reply built under the wrong
    tool's list fails too. That keeps every new field under the rule.
    """
    import sys

    # The contract belongs to the handler, not to its registration: both
    # @registry.tool and @declare_output_schema stamp __output_schema__ on the
    # module-visible handler, so ONE scan over the tool modules finds every
    # contract — registered tool or internal adapter alike — and a delegated
    # emission validates against the ADAPTER's contract instead of falling
    # through to the delegating tool's outer envelope. Keyed by code object
    # (the frame that emits; __wrapped__ unwraps the registry's validation
    # wrapper), so two same-named handlers in different modules cannot share
    # a validator.
    import jsonschema

    import ltspice_mcp.tools as tools_pkg
    from ltspice_mcp.tools import _base as base_mod

    contracts: dict = {}  # code object -> (handler name, compiled validator)
    for _, handler, schema in declared_output_schemas():
        code = getattr(handler, "__wrapped__", handler).__code__
        if code not in contracts:
            contracts[code] = (handler.__name__, jsonschema.Draft202012Validator(schema))

    from ltspice_mcp.lib.reply_fields import silent_fields
    from ltspice_mcp.tools._base import ALL_KEPT, ALWAYS_PRESENT, registry

    # The registered tools, by the code object of the handler each wraps.
    tool_of_code = {
        getattr(rt.handler, "__wrapped__", rt.handler).__code__: rt.definition.name
        for rt in registry._registered
    }

    def _replying_tool(frame) -> str | None:
        """The outermost registered tool on the stack: the one whose reply this is."""
        tool = None
        while frame is not None:
            tool = tool_of_code.get(frame.f_code, tool)
            frame = frame.f_back
        return tool

    def _nonfinite_paths(value, path=()):
        if isinstance(value, float) and not math.isfinite(value):
            yield path
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from _nonfinite_paths(item, (*path, key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                yield from _nonfinite_paths(item, (*path, index))

    def _hold_to_reply_rule(sc, data, frame) -> None:
        tool = _replying_tool(frame)
        kept = ALL_KEPT if tool is None else ALWAYS_PRESENT[tool]
        silent = list(silent_fields(sc, kept))
        if silent:
            # A null written for a number that is not finite is said in warnings;
            # looked for only when there is a null to account for.
            nonfinite = set(_nonfinite_paths(data))
            silent = [at for at in silent if at not in nonfinite]
        if silent:
            named = ", ".join(".".join(str(part) for part in at) for at in silent[:5])
            raise AssertionError(
                f"{tool or 'a reply'}: structuredContent carries fields that say nothing "
                f"({named}{' and more' if len(silent) > 5 else ''}). Leave them out, or "
                "keep one on the tool's ALWAYS_PRESENT list with the reason."
            )

    def _dotted(path: tuple) -> str:
        return ".".join(str(part) for part in path) or "<root>"

    def _hold_findings_to_a_place(sc, frame) -> None:
        unplaced = next(unplaced_findings(sc), None)
        if unplaced is not None:
            path, finding = unplaced
            raise AssertionError(
                f"{_replying_tool(frame) or 'a reply'}: the finding at {_dotted(path)} says nowhere "
                f"where it is ({finding}). Give it a line, coordinates or a part reference."
            )

    def _hold_cut_lists_to_a_way_on(sc, frame) -> None:
        stranded = next(cut_without_continuation(sc), None)
        if stranded is not None:
            raise AssertionError(
                f"{_replying_tool(frame) or 'a reply'}: {_dotted(stranded)} says a list was cut "
                "short and the reply gives no way to read the rest: a cut entry or a cursor "
                "in its reply item, or a hint beside the flag or the count."
            )
        stranded = next(cut_entries_without_a_way_on(sc), None)
        if stranded is not None:
            raise AssertionError(
                f"{_replying_tool(frame) or 'a reply'}: {_dotted(stranded)} leaves entries out "
                "and the reply gives no way to read them: each such cut entry needs its next "
                "(or a stored_answer saying why none was kept), and the reply a hint that "
                "names the page call."
            )

    page_validators: dict = {}  # tool -> compiled validator of its pages

    def _hold_pages_to_their_tools(sc) -> None:
        """A page the page call read sits under its entry's ``reply``, in the
        output schema of the tool whose reply it is: held to that schema."""
        results = sc.get("results") if isinstance(sc, dict) else None
        for entry in results if isinstance(results, list) else ():
            if not (isinstance(entry, dict) and entry.get("kind") == "page" and "reply" in entry):
                continue
            tool = entry["tool"]
            validator = page_validators.get(tool)
            if validator is None:
                validator = page_validators[tool] = jsonschema.Draft202012Validator(
                    base_mod.page_schema_of(tool)
                )
            errors = list(validator.iter_errors(entry["reply"]))
            if errors:
                raise AssertionError(
                    f"{tool}: a page under inspect results[{entry.get('index')}].reply "
                    "violates its output schema: " + "; ".join(e.message[:300] for e in errors[:3])
                )

    def _validate(result, data=None) -> None:
        sc = result.structured_content
        if sc is None:
            return
        # 0=_validate, 1=checked_* wrapper, 2=the wrapper's caller.
        frame = sys._getframe(2)
        _hold_to_reply_rule(sc, data, frame)
        _hold_findings_to_a_place(sc, frame)
        _hold_cut_lists_to_a_way_on(sc, frame)
        _hold_pages_to_their_tools(sc)
        for _ in range(_FRAME_WINDOW):
            if frame is None:
                return
            contract = contracts.get(frame.f_code)
            if contract is not None:
                name, validator = contract
                errors = list(validator.iter_errors(sc))
                if errors:
                    raise AssertionError(
                        f"{name}: structuredContent violates its declared output_schema: "
                        + "; ".join(e.message for e in errors[:3])
                    )
                return
            frame = frame.f_back

    original_format = base_mod.format_response

    def checked_format_response(data):
        result = original_format(data)
        _validate(result, data)
        return result

    # Handlers bind these helpers at import time (``from _base import
    # format_response``), so patch the binding in every tool module, not just
    # the defining module. The module set is the same package-derived set the
    # contract scan used — deriving it from REGISTERED handlers would silently
    # drop a module whose handlers declare a contract with
    # @declare_output_schema but register no tool, or that only builds
    # responses for a handler elsewhere, leaving its emissions unvalidated.
    #
    # Known limitation: only a binding literally named format_response is
    # patched — an aliased import (``from _base import format_response as
    # fr``) or a module-local wrapper would escape the check.
    # tests/test_conformance_hook_armed.py proves the patch chain is live for
    # the canonical binding; it cannot prove no alias exists. Keep the
    # canonical name when adding tool modules.
    name = "format_response"
    patched = [
        mod
        for mod in tool_modules() | {base_mod, tools_pkg}
        if getattr(mod, name, None) is original_format
    ]
    for mod in patched:
        setattr(mod, name, checked_format_response)
    yield
    for mod in patched:
        setattr(mod, name, original_format)
