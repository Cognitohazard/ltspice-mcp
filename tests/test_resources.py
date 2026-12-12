"""Integration tests for MCP resource handlers."""

import os
from pathlib import Path
from urllib.parse import quote

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, ReadResourceRequestParams, TextResourceContents

from ltspice_mcp.errors import ERROR_HINTS, JobNotFoundError
from ltspice_mcp.lib import experiment_store, recent
from ltspice_mcp.resources import (
    get_static_resources,
    handle_read_resource,
)
from ltspice_mcp.server import read_resource
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.jobs import JobsInput, handle_jobs
from tests.conftest import dispatch, fake_request_context, persist_experiment_record


def _text(contents) -> str:
    """Extract text from a resource contents entry, asserting it is text."""
    assert isinstance(contents, TextResourceContents)
    return contents.text


class TestStaticResources:
    def test_returns_static_resources(self):
        resources = get_static_resources()
        assert len(resources) == 7
        names = {r.name for r in resources}
        assert names == {
            "netlists",
            "results",
            "config",
            "recent",
            "plot_widget",
            "guide",
            "capabilities",
        }

    def test_resource_uris(self):
        resources = get_static_resources()
        uris = {str(r.uri) for r in resources}
        assert "spice://netlists/" in uris
        assert "spice://results/" in uris


class TestReadResource:
    def test_read_config(self, state_no_sim: SessionState):
        import json

        result = handle_read_resource("spice://config", state_no_sim)
        assert result.contents
        text = _text(result.contents[0])
        data = json.loads(text)
        assert "working_dir" in data
        assert "allowed_paths" in data
        assert str(state_no_sim.config.working_dir) in data["working_dir"]
        assert "detected_simulators" in data

    def test_read_netlists_empty(self, state_no_sim: SessionState):
        result = handle_read_resource("spice://netlists/", state_no_sim)
        assert result.contents
        assert '"count": 0' in _text(result.contents[0])

    def test_read_netlists_with_files(self, state_no_sim: SessionState, sample_netlist: Path):
        result = handle_read_resource("spice://netlists/", state_no_sim)
        text = _text(result.contents[0])
        assert "rc_filter.cir" in text
        assert '"count": 1' in text

    def test_read_netlist_content(self, state_no_sim: SessionState, sample_netlist: Path):
        result = handle_read_resource(f"spice://netlists/{sample_netlist.name}", state_no_sim)
        text = _text(result.contents[0])
        assert "R1 in out 1k" in text

    def test_read_results_empty(self, state_no_sim: SessionState):
        result = handle_read_resource("spice://results/", state_no_sim)
        assert '"count": 0' in _text(result.contents[0])

    def test_models_resource_is_not_served(self, state_no_sim: SessionState):
        """It listed libraries loaded through tools removed in 0.6, so it could
        only ever answer empty; the simulator's own models are searched with
        inspect's model query instead."""
        with pytest.raises(ValueError, match="Unknown resource URI"):
            handle_read_resource("spice://models/", state_no_sim)

    def test_read_guide(self, state_no_sim: SessionState):
        result = handle_read_resource("spice://guide", state_no_sim)
        assert result.contents
        contents = result.contents[0]
        assert isinstance(contents, TextResourceContents)
        assert contents.mime_type == "text/markdown"
        text = contents.text
        # The core: a rule from its own text, and the index generated from the
        # sections' front matter, proving the packaged guide is served.
        assert "`M` is milli, not mega" in text
        assert "## Index" in text and "- `schematics`:" in text
        assert state_no_sim.guide_read

    def test_read_guide_section(self, state_no_sim: SessionState):
        contents = handle_read_resource("spice://guide/schematics", state_no_sim).contents[0]
        assert isinstance(contents, TextResourceContents)
        assert contents.mime_type == "text/markdown"
        assert "Schematic layout best practices" in contents.text

    def test_unknown_guide_section_names_the_known_ones(self, state_no_sim: SessionState):
        with pytest.raises(ValueError, match="name one of: python, tools"):
            handle_read_resource("spice://guide/nope", state_no_sim)

    def test_unknown_uri_raises(self, state_no_sim: SessionState):
        with pytest.raises(ValueError, match="Unknown resource URI"):
            handle_read_resource("spice://nonexistent", state_no_sim)

    def test_netlist_path_escape_blocked(self, state_no_sim: SessionState):
        with pytest.raises(ValueError, match="Unknown resource URI"):
            handle_read_resource("spice://netlists/../../etc/passwd", state_no_sim)


class TestRecentResource:
    """The job counts beside a recent circuit, and where they come from."""

    @staticmethod
    def _circuits(state: SessionState) -> list[dict]:
        import json

        result = handle_read_resource("spice://recent", state)
        return json.loads(_text(result.contents[0]))["circuits"]

    def test_counts_come_from_this_working_directorys_records(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Nothing else pins these four fields.

        They are read through a path digest shared with the per-circuit index;
        a divergence between the two would report zeros for every circuit and
        leave the suite green.
        """
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path_factory.mktemp("recent-home")))
        circuit = work_dir / "counted.cir"
        circuit.write_text(".op\n.end\n")
        recent.touch(circuit)
        persist_experiment_record(
            work_dir, circuit, job_id="exp_done", status="completed", expanded=3
        )
        persist_experiment_record(
            work_dir, circuit, job_id="exp_lost", status="interrupted", expanded=2
        )

        entry = self._circuits(state_no_sim)[0]

        assert Path(entry["path"]) == circuit
        assert entry["exists"] is True
        assert entry["total_jobs"] == 2
        assert entry["total_runs"] == 5
        assert entry["status_counts"] == {"completed": 1, "interrupted": 1}
        assert entry["interrupted_job_ids"] == ["exp_lost"]

    def test_a_record_in_another_working_directory_is_not_counted(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The index is user-global; the counts are one store's.

        A circuit last run from elsewhere reports no jobs here, which is why
        the resource description says which directory it is answering for.
        """
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path_factory.mktemp("recent-home")))
        elsewhere = tmp_path_factory.mktemp("another-working-dir")
        circuit = work_dir / "run-elsewhere.cir"
        circuit.write_text(".op\n.end\n")
        recent.touch(circuit)
        persist_experiment_record(elsewhere, circuit, job_id="exp_far", expanded=4)

        entry = self._circuits(state_no_sim)[0]

        assert entry["total_jobs"] == 0
        assert entry["total_runs"] == 0
        assert entry["status_counts"] == {}


class TestRecentAndJobsListAgree:
    """``spice://recent`` and ``jobs(list)`` are two views of one join.

    The counters are shared, so they cannot disagree about the records they
    both read. The three things they do differ on are deliberate and stated on
    ``services.CircuitJobSummary``; the tests below are what holds each of
    them to what it says.
    """

    @staticmethod
    async def _groups(state: SessionState) -> list[dict]:
        result = await handle_jobs(JobsInput.model_validate({"action": "list"}), state)
        data = result.structured_content
        assert data is not None
        return data["circuits"]["items"]

    async def test_the_same_records_produce_the_same_counters(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path_factory.mktemp("recent-home")))
        circuit = work_dir / "agreeing.cir"
        circuit.write_text(".op\n.end\n")
        recent.touch(circuit)
        persist_experiment_record(
            work_dir, circuit, job_id="exp_ok", status="completed", expanded=3
        )
        persist_experiment_record(
            work_dir, circuit, job_id="exp_lost", status="interrupted", expanded=2
        )

        entry = TestRecentResource._circuits(state_no_sim)[0]
        group = (await self._groups(state_no_sim))[0]

        assert entry["status_counts"] == group["status_counts"]
        assert entry["interrupted_job_ids"] == group["interrupted_job_ids"]
        assert entry["total_jobs"] == group["recent_jobs_total"]
        assert entry["exists"] == group["exists"] is True

    async def test_only_the_resource_prunes_a_circuit_whose_file_is_gone(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The listing keeps naming it, because its jobs are still addressable.

        Reading a list must not rewrite the user-global index as a side
        effect either, which is the other half of why only the resource
        prunes.
        """
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path_factory.mktemp("recent-home")))
        circuit = work_dir / "deleted.cir"
        circuit.write_text(".op\n.end\n")
        recent.touch(circuit)
        persist_experiment_record(work_dir, circuit, job_id="exp_orphan", status="completed")
        circuit.unlink()

        group = (await self._groups(state_no_sim))[0]
        assert Path(group["path"]) == circuit
        assert group["exists"] is False
        assert group["recent_jobs_total"] == 1

        assert TestRecentResource._circuits(state_no_sim) == []

    async def test_only_the_listing_counts_a_job_that_is_still_in_memory(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The listing prefers the live registry; the resource reads disk.

        The resource read runs on a worker thread, where the registry may not
        be touched, so a transition this process has made but not yet written
        reaches only the listing.
        """
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(tmp_path_factory.mktemp("recent-home")))
        circuit = work_dir / "in-flight.cir"
        circuit.write_text(".op\n.end\n")
        recent.touch(circuit)
        persist_experiment_record(
            work_dir,
            circuit,
            job_id="exp_live",
            status="running",
            owner_pid=os.getpid(),
            expanded=1,
        )
        job = experiment_store.load_job("exp_live", work_dir)
        assert job is not None and job.status == "running"
        # A transition made in memory and deliberately not persisted.
        job.status = "completed"
        state_no_sim.all_jobs[job.job_id] = job

        group = (await self._groups(state_no_sim))[0]
        entry = TestRecentResource._circuits(state_no_sim)[0]

        assert group["status_counts"] == {"completed": 1}
        assert entry["status_counts"] == {"running": 1}


class TestNetlistResourceHardening:
    def test_space_in_filename_round_trips_through_listing(self, state_no_sim: SessionState):
        # Listed URIs are percent-encoded (clients normalize via AnyUrl, which
        # would encode a raw space anyway) and dispatch percent-decodes, so
        # the exact URI the listing hands out must be readable.
        f = state_no_sim.working_dir / "rc filter.cir"
        f.write_text("* spaced\nR1 in out 1k\n.end\n")
        listing = _text(handle_read_resource("spice://netlists/", state_no_sim).contents[0])
        assert "spice://netlists/rc%20filter.cir" in listing
        result = handle_read_resource("spice://netlists/rc%20filter.cir", state_no_sim)
        assert "R1 in out 1k" in _text(result.contents[0])

    def test_utf16_netlist_decodes_cleanly(self, state_no_sim: SessionState):
        # LTspice writes UTF-16 LE artifacts; the resource must use the same
        # BOM-sniffing decode as the tool channel, not a hard-coded utf-8 read
        # that renders every character interleaved with NULs.
        f = state_no_sim.working_dir / "utf16.cir"
        f.write_bytes("* µ-title\nR1 in out 1k\n.end\n".encode("utf-16-le"))
        text = _text(handle_read_resource("spice://netlists/utf16.cir", state_no_sim).contents[0])
        assert "R1 in out 1k" in text
        assert "\x00" not in text

    def test_non_netlist_extension_rejected(self, state_no_sim: SessionState):
        f = state_no_sim.working_dir / "big.raw"
        f.write_bytes(b"\x00\x01binary")
        with pytest.raises(ValueError, match="Not a netlist file"):
            handle_read_resource("spice://netlists/big.raw", state_no_sim)

    def test_oversize_netlist_rejected(self, state_no_sim: SessionState, monkeypatch):
        import ltspice_mcp.resources as resources_mod

        f = state_no_sim.working_dir / "huge.cir"
        f.write_text("* padding\n" + "x" * 256)
        monkeypatch.setattr(resources_mod, "_NETLIST_RESOURCE_CAP_BYTES", 64)
        with pytest.raises(ValueError, match="too large"):
            handle_read_resource("spice://netlists/huge.cir", state_no_sim)


async def _read_failure(state: SessionState, uri: str) -> MCPError:
    """The error a ``resources/read`` of ``uri`` answers with, through the
    server's own handler."""
    with pytest.raises(MCPError) as failed:
        await read_resource(
            fake_request_context(state, "resources/read"), ReadResourceRequestParams(uri=uri)
        )
    return failed.value


class TestReadFailureCarriesCodeAndHint:
    """A failed read carries its failure's code and recovery step, as a tool
    call that fails the same way does: the step in the message after the
    failure, and both in the error's data for a client that branches on them."""

    async def test_an_unknown_job_is_job_not_found_with_its_step(self, state_no_sim: SessionState):
        failed = await _read_failure(state_no_sim, "spice://results/exp_nope_123/signals")
        step = ERROR_HINTS[JobNotFoundError]
        assert failed.code == INVALID_PARAMS
        assert failed.data == {"code": "job_not_found", "hint": step}
        assert failed.message.endswith(f"\n\n{step}")

        # The tool that reads the same job answers the same way.
        tool = await dispatch(
            state_no_sim, "inspect", {"queries": [{"kind": "results", "job_id": "exp_nope_123"}]}
        )
        assert tool.structured_content is not None
        (item,) = tool.structured_content["results"]
        assert (item["error"]["code"], item["error"]["hint"]) == ("job_not_found", step)

    async def test_a_refused_path_is_path_denied_with_the_sandbox_guidance(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        outside = work_dir.parent / "outside.cir"
        failed = await _read_failure(
            state_no_sim, f"spice://netlists/{quote(str(outside), safe='')}"
        )
        guidance = state_no_sim.sandbox_guidance()
        assert failed.code == INVALID_PARAMS
        assert failed.data == {"code": "path_denied", "hint": guidance}
        assert failed.message.endswith(f"\n\n{guidance}")

    async def test_a_failure_of_no_kind_carries_its_message_alone(
        self, state_no_sim: SessionState
    ):
        """A URI that names no resource has no code of its own: nothing is
        added to what the message says."""
        failed = await _read_failure(state_no_sim, "spice://nonexistent")
        assert failed.code == INVALID_PARAMS
        assert failed.data is None
        assert failed.message == "Unknown resource URI: spice://nonexistent"
