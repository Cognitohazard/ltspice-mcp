"""Native statistical facts survive durable jobs and public run collection."""

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.experiment_inputs import capture_case_inputs, prepare_startup
from ltspice_mcp.lib.native_records import NativeCaseRecord
from ltspice_mcp.lib.pdk_native import (
    LAUNCH_POLICY,
    PROFILE,
    ArtifactDigest,
    NativePaths,
    NativeRequest,
    NativeRequestError,
    PreparedLaunch,
    SimulatorFacts,
    ValidatedSample,
    validate_request,
)
from ltspice_mcp.lib.proc_kill import process_start_marker
from ltspice_mcp.lib.recovery_journal import new_root_journal, save_journal
from ltspice_mcp.lib.recovery_records import ProcessIdentity
from ltspice_mcp.lib.simulator_build import executable_identity
from ltspice_mcp.lib.store import Store
from ltspice_mcp.tools._base import as_sent
from ltspice_mcp.tools.jobs import JobsInput, handle_jobs
from tests.conftest import LIVENESS_S, coordinator_returned, needs_controlled_startup
from tests.test_experiment_job import _job


def _record(folder: Path, *, prepared: bool) -> NativeCaseRecord:
    request = NativeRequest("deck", "native", PROFILE, "mismatch", 42, 7)
    if not prepared:
        return NativeCaseRecord(request, unavailable_reason="input could not be staged")
    sample = ValidatedSample(
        request,
        "a" * 64,
        123,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        (),
        ".op",
        "e" * 64,
        ("models/model.spice",),
    )
    paths = NativePaths(
        folder,
        folder / "sample.input.cir",
        folder / "sample.setup.cir",
        folder / "sample.cir",
        folder / "sample.raw",
        folder / "sample.log",
    )
    launch = PreparedLaunch(
        paths,
        "f" * 64,
        "0" * 64,
        (ArtifactDigest(folder / "model.spice", "1" * 64, "models/model.spice"),),
        sample.sample_key,
        sample.effective_seed,
    )
    return NativeCaseRecord(
        request, sample, launch, SimulatorFacts("ngspice-42", "test build", "2" * 64, "test")
    )


@pytest.mark.parametrize("prepared", [False, True])
async def test_failed_native_case_survives_reload_and_public_runs(
    state_no_sim, work_dir, prepared
):
    circuit = work_dir / "deck.cir"
    circuit.write_text("* deck\n.op\n.end\n", encoding="utf-8")
    job = _job(work_dir, circuit, status="failed")
    case = job.cases[0]
    case.status = "failed"
    case.native_statistics = _record(work_dir, prepared=prepared)
    job.completeness.recount(job.cases)
    experiment_store.save_job(job)
    loaded = experiment_store.load_job(job.job_id, work_dir)
    assert loaded is not None
    restored = loaded.cases[0].native_statistics
    assert restored is not None
    assert restored == case.native_statistics
    state_no_sim.add_experiment_job(loaded)
    result = await handle_jobs(
        JobsInput.model_validate({"action": "runs", "job_id": job.job_id}), state_no_sim
    )
    assert result.structured_content is not None
    rows = result.structured_content["runs"]["items"]
    # As a reply sends it: without the fields that say nothing.
    assert rows[0]["native_statistics"] == as_sent(restored.public(), "jobs")
    assert rows[0]["assignments"] == {"R1": "1k"}
    if not prepared:
        assert "validated" not in rows[0]["native_statistics"]
        assert "prepared" not in rows[0]["native_statistics"]
        assert "effective_seed" in rows[0]["native_statistics"]["unavailable"]
    else:
        assert "coverage" not in rows[0]["native_statistics"]["validated"]
        assert "dependencies" not in rows[0]["native_statistics"]["prepared"]
        detail = await handle_jobs(
            JobsInput.model_validate(
                {"action": "runs", "job_id": job.job_id, "run_fields": ["native_statistics"]}
            ),
            state_no_sim,
        )
        assert detail.structured_content is not None
        assert detail.structured_content["runs"]["items"] == [
            {"native_statistics": as_sent(restored.public(detailed=True), "jobs")}
        ]


def test_native_projection_keeps_identity_checks_and_skips_unselected_evidence(
    work_dir, monkeypatch
):
    from dataclasses import replace

    from ltspice_mcp.lib import pdk_native
    from ltspice_mcp.lib.projection import keep_plan, project_row

    record = _record(work_dir, prepared=True)
    original_asdict = pdk_native.asdict
    calls = {"coverage": 0, "paths": 0, "digest": 0}
    original_digest = pdk_native._dependency_summary

    def counted_asdict(value):
        if isinstance(value, pdk_native.MosCoverage):
            calls["coverage"] += 1
        if isinstance(value, pdk_native.NativePaths):
            calls["paths"] += 1
        return original_asdict(value)

    def counted_digest(value, **kwargs):
        calls["digest"] += 1
        return original_digest(value, **kwargs)

    monkeypatch.setattr(pdk_native, "asdict", counted_asdict)
    monkeypatch.setattr(pdk_native, "_dependency_summary", counted_digest)
    for detailed in (False, True):
        full = record.public(detailed=detailed)
        plan = keep_plan(["validated.effective_seed"])
        calls.update(coverage=0, paths=0, digest=0)
        assert record.public(detailed=detailed, projection=plan) == project_row(full, plan)
        assert calls == {"coverage": 0, "paths": 0, "digest": 0}
        for fields in (
            ["requested.family_id", "prepared.ngbehavior"],
            ["validated.coverage" if detailed else "validated.coverage_count"],
            ["prepared.dependencies" if detailed else "prepared.dependency_digest"],
            ["prepared.paths" if detailed else "prepared.dependency_count"],
        ):
            plan = keep_plan(fields)
            assert record.public(detailed=detailed, projection=plan) == project_row(full, plan)
    assert record.prepared is not None
    record.prepared = replace(record.prepared, sample_key="different")
    for fields in (["validated.effective_seed"], ["requested.family_id"]):
        with pytest.raises(pdk_native.NativeRequestError, match="disagree"):
            record.public(projection=keep_plan(fields))
    with pytest.raises(pdk_native.NativeRequestError, match="disagree"):
        record.validate()


def test_unvalidated_native_projection_with_unavailable_index(work_dir):
    from ltspice_mcp.lib.projection import keep_plan, project_row

    record = NativeCaseRecord(NativeRequest("deck", "native", PROFILE, "nominal", 4, None))
    full = record.public()
    for fields in (["origin"], ["requested"], ["unavailable.sample_index"]):
        plan = keep_plan(fields)
        assert record.public(projection=plan) == project_row(full, plan)


def test_record_load_rejects_mismatched_nested_request(work_dir):
    from ltspice_mcp.lib.pdk_native import NativeRequestError

    raw = _record(work_dir, prepared=True).to_record()
    raw["sample"]["request"]["family_id"] = "other"
    with pytest.raises(NativeRequestError, match="disagree"):
        NativeCaseRecord.from_record(raw)


@pytest.mark.parametrize("route", ["public", "validate", "reload"])
def test_validated_record_requires_logical_sample_index(work_dir, route):
    from dataclasses import replace

    from ltspice_mcp.lib.pdk_native import NativeRequestError

    record = _record(work_dir, prepared=True)
    assert record.sample is not None
    record.request = replace(record.request, sample_index=None)
    record.sample = replace(record.sample, request=record.request)
    actions = {
        "public": lambda: record.public(projection={}),
        "validate": record.validate,
        "reload": lambda: NativeCaseRecord.from_record(record.to_record()),
    }
    with pytest.raises(NativeRequestError, match="sample index"):
        actions[route]()


@pytest.mark.parametrize("missing", [True, False])
def test_record_reload_requires_its_own_sample_request(work_dir, missing):
    raw = _record(work_dir, prepared=True).to_record()
    if missing:
        del raw["sample"]["request"]
    else:
        raw["sample"]["request"] = {}
    with pytest.raises((KeyError, TypeError)):
        NativeCaseRecord.from_record(raw)


@pytest.mark.parametrize("field", ["dependency_count", "dependency_digest_version"])
def test_compact_dependency_metadata_does_not_hash_unrequested_digest(
    work_dir, monkeypatch, field
):
    from ltspice_mcp.lib import pdk_native
    from ltspice_mcp.lib.projection import keep_plan, project_row

    record = _record(work_dir, prepared=True)
    plan = keep_plan(["prepared." + field])
    expected = project_row(record.public(), plan)
    calls = []
    original = pdk_native.canonical_json

    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(pdk_native, "canonical_json", counted)
    assert record.public(projection=plan) == expected
    assert calls == []


@needs_controlled_startup
async def test_a_stored_seed_above_the_bound_of_a_new_request_is_read_and_resumed(
    state_no_sim, work_dir, monkeypatch
):
    """The two ranges differ on purpose: a new request takes a seed through
    2**53 - 1, and a job stored when requests took one through 2**63 - 1 still
    loads, answers ``jobs`` and resumes with the sample it was given."""
    # Imported here: these modules import this one.
    from tests.test_recovery_input_integrity import _native_case
    from tests.test_recovery_launch import RecordedNGspice, _process

    job = _native_case(work_dir)
    case = job.cases[0]
    record = case.native_statistics
    assert record is not None and record.sample is not None
    record.request = replace(record.request, root_seed=2**63 - 1)
    record.sample = replace(record.sample, request=record.request)
    with pytest.raises(NativeRequestError, match=r"0\.\.9007199254740991$"):
        validate_request(record.request)

    # The rest of what a recoverable job records, for the stand-in simulator.
    store = Store(work_dir)
    identity = executable_identity(RecordedNGspice)
    marker = process_start_marker(os.getpid())
    assert identity is not None and marker is not None
    assert job.recovery is not None and case.recovery is not None and job.output_folder
    job.simulator = RecordedNGspice.__name__
    job.simulator_executable = identity
    job.owner_pid = os.getpid()
    job.recovery = replace(
        job.recovery,
        owner=ProcessIdentity(os.getpid(), marker),
        execution=replace(
            job.recovery.execution,
            simulator_argv=(sys.executable,),
            executable=identity,
            startup=prepare_startup(store, job.job_id, RecordedNGspice),
            platform=sys.platform,
            native_policy=LAUNCH_POLICY,
            run_timeout_s=LIVENESS_S,
            timeout_source="server_default",
            job_deadline_s=2 * LIVENESS_S,
        ),
    )
    case.recovery = replace(
        case.recovery,
        inputs=capture_case_inputs(case, job.sources[0], lineage_root=job.output_folder),
    )
    case.status = "failed"
    job.completeness.recount(job.cases)
    save_journal(store, new_root_journal(job))
    experiment_store.save_job(job)
    state_no_sim.job_registry.persist_enabled = True
    state_no_sim.available_simulators["ngspice"] = RecordedNGspice
    launches = _process(monkeypatch)

    async def jobs(**arguments):
        reply = await handle_jobs(JobsInput.model_validate(arguments), state_no_sim)
        assert not reply.is_error, str(reply.structured_content)
        assert reply.structured_content is not None
        return reply.structured_content

    assert (await jobs(action="status", job_id=job.job_id))["status"] == "failed"
    [row] = (await jobs(action="runs", job_id=job.job_id))["runs"]["items"]
    assert row["native_statistics"]["requested"]["root_seed"] == 2**63 - 1

    resumed = await jobs(
        action="resume",
        job_id=job.job_id,
        resume_request_id="resume-stored-seed",
        control_token=job.control_token,
        retry_failed=True,
    )
    child = state_no_sim.all_jobs[resumed["job_id"]]
    await coordinator_returned(state_no_sim, child)
    stored = experiment_store.load_job(child.job_id, work_dir)
    assert stored is not None and stored.job_id != job.job_id
    assert stored.cases[0].status == "produced", stored.cases[0].error
    assert len(launches) == 1
    rerun = stored.cases[0].native_statistics
    assert rerun is not None and rerun.sample == record.sample
