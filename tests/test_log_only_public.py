"""Recorded log facts stay usable independently of optional RAW payloads."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.errors import PathSecurityError, ResultError
from ltspice_mcp.lib import services
from ltspice_mcp.lib.store import Store
from ltspice_mcp.tools import analyze, experiments, inspect_tools
from tests.conftest import (
    LTSPICE_TRAN_RC_VFINAL,
    SyncApi,
    make_experiment_job,
    stage_recorded_fixture,
)
from tests.test_log_consumer_migration import forbid_parent_reads


def recorded_log(work_dir: Path) -> Path:
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    raw.unlink()
    return raw.with_suffix(".log")


def test_api_imports_measurements_with_no_raw(state_no_sim, work_dir, monkeypatch):
    log = recorded_log(work_dir)
    forbid_parent_reads(monkeypatch, log.with_suffix(".raw"))
    api = SyncApi(state_no_sim)
    value = api.measurements(log)
    assert value["measurements"]["vfinal"]["values"] == [LTSPICE_TRAN_RC_VFINAL]
    value["measurements"].clear()
    assert api.measurements(path=log)["measurements"]


@pytest.mark.parametrize(
    "case",
    [
        "tf_table",
        "pz_table",
        "sens_dc_table",
        "sens_ac_table",
        "disto_harm_table",
        "disto_two_table",
    ],
)
def test_existing_inspect_exposes_detached_native_rows(state_no_sim, work_dir, case):
    log = work_dir / f"{case}.log"
    shutil.copyfile(Path(__file__).parent / "fixtures" / "native_log_tables" / log.name, log)
    api = SyncApi(state_no_sim)
    reply = api.inspect(queries=[{"kind": "results", "view": "native_tables", "path": str(log)}])
    result = reply["results"][0]
    assert result["ok"], result
    data = result["data"]
    assert data["capture_facts"]["absent"] == ["raw", "console"]
    assert data["section"]["status"] == "parsed"
    rows = data["native_tables"]
    assert rows and all("plot_id" not in row and "step_index" not in row for row in rows)
    assert all(row["analysis_extent"] == "unknown" for row in rows)
    if case == "pz_table":
        assert rows[0]["entry"]["label"] == "all"
        assert rows[0]["entry"]["real"] == -1000.0
        assert "unit" not in rows[0]["entry"]
    rows[0].clear()
    fresh = api.inspect(queries=[{"kind": "results", "view": "native_tables", "path": str(log)}])
    assert fresh["results"][0]["data"]["native_tables"][0]


def test_analysis_measurements_no_raw_and_null_identity(state_no_sim, work_dir, monkeypatch):
    log = recorded_log(work_dir)
    forbid_parent_reads(monkeypatch, log.with_suffix(".raw"))
    reply = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(log), "label": "log", "dialect": "ltspice"}],
        recipes=[{"metric": "measurements", "key": "meas"}],
        include={
            "per_run": True,
            "provenance": True,
            "signals_available": True,
            "fields": ["source", "plot_index", "step_index", "step_values", "dialect", "value"],
        },
    )
    row = reply["results"]["meas"]["per_run"]["items"][0]
    assert "step_index" not in row and "plot_index" not in row
    assert "step_values" not in row
    assert "dialect" not in row
    # The log holds no signal, and a reply leaves out what says nothing.
    assert "signals_available" not in reply
    manifest = reply["source_hashes"][0]
    assert "raw_path" not in manifest and "raw_sha256" not in manifest
    assert manifest["explicit_dialect"] == "ltspice"
    assert "producing_dialect" not in manifest
    assert "raw_present" not in manifest
    assert manifest["log_present"] is True and "console_present" not in manifest
    assert any(
        observation["code"] == "path_without_deck_provenance"
        for observation in reply["observations"]
    )
    stored = json.loads(Store(work_dir).result_set(reply["result_set_id"]).read_text())
    assert stored["inputs"]["resolved_runs"][0]["raw"] is None


def test_malformed_raw_does_not_suppress_measurements(state_no_sim, work_dir):
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    raw.write_bytes(b"malformed RAW")
    reply = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(raw), "label": "mixed"}],
        recipes=[{"metric": "summary", "key": "raw"}, {"metric": "measurements", "key": "meas"}],
        include={"per_run": True},
    )
    assert reply["outcome"] == "partial"
    assert reply["results"]["meas"]["per_run"]["items"]
    raw_entry = reply["results"]["raw"]
    assert (
        not raw_entry.get("values")
        and not raw_entry.get("per_run", {}).get("items")
        and any(warning.startswith("No rows:") for warning in raw_entry["warnings"])
    )
    assert any(failure["stage"] == "analyze" for failure in reply["failures"])


def test_an_unstepped_logs_measurements_are_its_one_step(state_no_sim, work_dir):
    log = recorded_log(work_dir)
    reply = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(log), "label": "log"}],
        recipes=[{"metric": "measurements", "key": "meas"}],
        all_steps=True,
        include={"per_run": True},
    )
    (row,) = reply["results"]["meas"]["per_run"]["items"]
    assert row["step_index"] == 0
    assert row["value"]["measured"]["vfinal"] == LTSPICE_TRAN_RC_VFINAL


def test_a_step_an_unstepped_log_does_not_have_is_refused(state_no_sim, work_dir):
    log = recorded_log(work_dir)
    reply = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(log), "label": "log"}],
        recipes=[{"metric": "measurements", "key": "meas"}],
        step={"axis": "R", "value": 1},
    )
    assert reply["outcome"] == "failed"
    assert "step axis 'R' is not present" in reply["failures"][0]["message"]


def test_optional_selection_and_attached_serializer():
    attached = experiments.AttachedAnalysis.model_validate(
        {"recipes": [{"metric": "measurements", "key": "m"}]}
    )
    assert attached.plot_index is None
    payload = experiments._attached_analysis_payload("job", attached.model_dump(mode="json"))
    assert payload["sources"][0]["plot_index"] is None
    for model, request in [
        (analyze.AnalyzeSourceInput, {"path": "result.log", "label": "log"}),
        (
            inspect_tools.ResultsQuery,
            {"kind": "results", "view": "native_tables", "path": "result.log"},
        ),
    ]:
        with pytest.raises(ValidationError):
            model.model_validate({**request, "plot_index": 0})


def test_explicit_log_ignores_even_malformed_raw_sibling(state_no_sim, work_dir):
    log = recorded_log(work_dir)
    log.with_suffix(".raw").write_bytes(b"malformed RAW sibling")
    api = SyncApi(state_no_sim)
    query = {"kind": "results", "view": "measurements", "path": str(log)}
    reply = api.inspect(queries=[query])
    data = reply["results"][0]["data"]
    assert data["capture_facts"]["absent"] == ["raw", "console"]
    assert data["measurements"][0]["value"] == LTSPICE_TRAN_RC_VFINAL
    with pytest.raises(ApiCallError) as refused:
        api.load_raw(log.with_suffix(".raw"))
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)


def test_already_produced_record_can_read_measurements_without_raw(state_no_sim, work_dir):
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    job = make_experiment_job(state_no_sim, job_id="recorded-log-only", raw=raw)
    job.cases[0].raw_file = None
    raw.unlink()
    api = SyncApi(state_no_sim)
    assert api.measurements(job_id=job.job_id)["measurements"]
    reply = api.analyze_results(
        sources=[{"job_id": job.job_id, "label": "case"}],
        recipes=[{"metric": "measurements", "key": "m"}],
        include={"per_run": True},
    )
    assert reply["coverage"]["runs_analyzed"] == 1
    assert reply["results"]["m"]["per_run"]["items"][0].get("plot_index") is None
    with pytest.raises(ApiCallError) as refused:
        api.load_raw(job_id=job.job_id)
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)


def test_log_paging_reads_the_stored_answer(state_no_sim, work_dir):
    log = work_dir / "tf_table.log"
    shutil.copyfile(Path(__file__).parent / "fixtures" / "native_log_tables" / log.name, log)
    api = SyncApi(state_no_sim)
    query = {"kind": "results", "view": "native_tables", "path": str(log), "limit": 1}
    first = api.inspect(raw_page=True, queries=[query])["results"][0]
    assert first["ok"]
    cursor = first["cut"]["/data/native_tables"]["next"]
    page_query = {"kind": "page", "cursor": cursor}
    second = api.inspect(raw_page=True, queries=[page_query])["results"][0]
    assert second["ok"], second
    second = second["reply"]
    assert second["data"]["native_tables"][0]["entry"]["label"] == "output_impedance_at_v(out)"
    # A page reads the answer stored with its cursor: a console log written
    # since changes none of its rows, and a fresh query reads it.
    log.with_suffix(".exe.log").write_bytes(b"")
    later = api.inspect(raw_page=True, queries=[page_query])["results"][0]
    assert later["ok"], later
    assert later["reply"]["data"]["native_tables"] == second["data"]["native_tables"]
    fresh = api.inspect(raw_page=True, queries=[query])["results"][0]
    console = next(
        file for file in fresh["data"]["capture_facts"]["files"] if file["role"] == "console"
    )
    assert console["size_bytes"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["log", "console", "raw"])
async def test_manifests_reject_content_and_absence_drift(state_no_sim, work_dir, change):
    log = recorded_log(work_dir)
    source = services.resolve_analysis_source(state_no_sim, log_file=str(log))
    if change == "raw":
        # A RAW import records absent log companions, unlike a direct log import.
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        raw.with_suffix(".log").unlink()
        source = services.source_for_raw_path(raw, state_no_sim)
    run = analyze._ResolvedRun("log:0", "log", source, None)
    manifest = analyze._manifest_for(
        run, await services.load_artifacts(source, state_no_sim, require_raw=False)
    )
    if change == "console":
        log.with_suffix(".exe.log").write_bytes(b"")
    elif change == "raw":
        assert source.log is not None
        source.log.write_text("new log companion\n", encoding="utf-8")
    else:
        with log.open("a", encoding="utf-8") as stream:
            stream.write("\n")
    failures = await analyze._verify_direct_sources(
        [manifest],
        {"log:0"},
        time.monotonic() + 30,
        state=state_no_sim,
    )
    assert failures["log:0"].code == "source_drift"


def test_native_truncation_is_query_error_not_prefix_rows(state_no_sim, work_dir):
    log = work_dir / "tf_table.log"
    body = (Path(__file__).parent / "fixtures" / "native_log_tables" / log.name).read_text()
    log.write_text(body.rsplit("ngspice-42 done", 1)[0], encoding="utf-8")
    reply = SyncApi(state_no_sim).inspect(
        queries=[{"kind": "results", "view": "native_tables", "path": str(log)}]
    )
    assert not reply["results"][0]["ok"]
    assert "native_tables" in reply["results"][0]["error"]["message"]


def test_log_console_companion_is_authorized_before_capture(state_no_sim, work_dir, monkeypatch):
    log = recorded_log(work_dir)
    outside = work_dir.parent / "unapproved-console.log"
    outside.write_text("private example bytes", encoding="utf-8")
    try:
        log.with_suffix(".exe.log").symlink_to(outside)
    except OSError:
        pytest.skip("Creating file symlinks requires platform privileges")
    forbid_parent_reads(monkeypatch, log.with_suffix(".raw"))
    with pytest.raises(ApiCallError) as refused:
        SyncApi(state_no_sim).measurements(log)
    assert refused.value.code == "path_denied"
    assert isinstance(refused.value.__cause__, PathSecurityError)


def test_raw_analysis_retains_decoded_dialect_without_import_hint(state_no_sim, work_dir):
    raw = stage_recorded_fixture(work_dir, "ngspice_noise_2plot")
    reply = SyncApi(state_no_sim).analyze_results(
        sources=[{"path": str(raw), "label": "noise", "plot_index": 1}],
        recipes=[
            {
                "metric": "waveform",
                "key": "table",
                "format": "csv",
                "signals": ["v(onoise_total)", "v(inoise_total)"],
            }
        ],
    )
    row = reply["results"]["table"]["values"][0]
    assert row["plot_index"] == 1 and row["dialect"] == "ngspice"
    # The row reaches its snapshot through its source label.
    assert row["source"] == reply["source_hashes"][0]["label"]
    assert reply["source_hashes"][0]["snapshot_id"]
    # Capture-only manifest records caller/producer hints, not inferred evidence.
    assert "dialect" not in reply["source_hashes"][0]
