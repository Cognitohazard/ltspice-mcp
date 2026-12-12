"""Guards that the output-schema conformance hook actually protects, and that
the end-to-end scenario script only calls tools that still exist.

The session-scoped hook in ``conftest.py`` validates every ``structuredContent``
emission against its tool's declared ``output_schema``. It can quietly stop
protecting anything in two ways: the handler-frame walk finds no match and
skips validation, or the response-helper patch never takes effect and the
unpatched helpers run. The first test pins both at once: a rejection is only
possible when the patched helper runs AND the frame walk attributes the
emission, so forcing a real schema violation through a registered handler
proves the whole chain is armed.

The second test keeps ``scenario_active_filter.py`` honest: a renamed or
removed tool would leave the script calling a name the server no longer
answers to, and the script isn't exercised by the normal suite.
"""

import importlib
import re
from pathlib import Path
from typing import Any, cast

import pytest

from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze as analyze_mod
from ltspice_mcp.tools import get_tools
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from ltspice_mcp.tools.jobs import (
    JobsInput,
    handle_jobs,
)
from tests.conftest import (
    make_experiment_job,
    stage_recorded_fixture,
)
from tests.reply_check import refused_reply


async def test_hook_rejects_a_schema_violating_emission(
    state_no_sim: SessionState, work_dir: Path
):
    """A registered handler emitting structuredContent that contradicts its
    output_schema is caught at emission time, not silently passed through."""
    # jobs' status branch relays a job's recorded failures verbatim, and the
    # schema types each failure's ``message`` as a string. Seeding a non-string
    # makes the real handler emit a genuinely non-conforming payload from real
    # registry state through the (patched) format_response. The cast injects
    # the bad value deliberately — the point is that it is NOT a valid str.
    job = make_experiment_job(state_no_sim, job_id="hook_specimen", status="completed")
    job.failures = [
        {"case_id": "case-0000", "code": "execution_failed", "message": cast("str", [123])}
    ]

    with refused_reply("output_schema"):
        await handle_jobs(
            JobsInput.model_validate({"action": "status", "job_id": job.job_id}),
            state_no_sim,
        )


async def test_hook_rejects_a_reply_that_carries_fields_that_say_nothing(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """A reply that reaches the client with an empty list, a null or a false
    flag is caught at emission time. With the shared rule switched off in the
    response builder, a real handler's ordinary reply (a job with no failures,
    no warnings and no artifacts) carries exactly such fields, and the hook
    must refuse it; that proves the guard is armed for every new field."""
    from ltspice_mcp.tools import _base

    job = make_experiment_job(state_no_sim, job_id="silent_specimen", status="completed")
    monkeypatch.setattr(_base, "omit_silent", lambda value, kept: value)

    with refused_reply("fields that say nothing"):
        await handle_jobs(
            JobsInput.model_validate({"action": "status", "job_id": job.job_id}),
            state_no_sim,
        )


async def test_hook_rejects_a_finding_that_says_nowhere_where_it_is(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A finding reaches the client with a line, coordinates or a part
    reference. With verify_circuit's finding builder made to drop the line, a
    real check of a real deck emits a finding placed by its file alone, and the
    hook must refuse it; that proves the rule is armed for every new finding."""
    from ltspice_mcp.tools import verify as verify_mod
    from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit

    deck = work_dir / "rc.net"
    deck.write_bytes("* rc\nR1 in out 1k\nC1 out 0 23\u00b5\n.end\n".encode())
    built = verify_mod._finding

    def unplaced(**kwargs: Any) -> dict[str, Any]:
        return built(**{**kwargs, "at": {"file": kwargs["at"]["file"]}})

    monkeypatch.setattr(verify_mod, "_finding", unplaced)

    with refused_reply("says nowhere where it is"):
        await handle_verify_circuit(
            VerifyCircuitInput.model_validate({"path": str(deck), "checks": ["syntax"]}),
            state_no_sim,
        )


@pytest.mark.parametrize(
    ("drop_hint", "drop_next", "warning"),
    [(True, True, False), (True, False, False), (False, True, False), (True, True, True)],
    ids=["hint and next", "hint", "next", "next, with a warning"],
)
async def test_hook_rejects_a_list_cut_short_with_no_way_to_read_the_rest(
    state_no_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    drop_hint: bool,
    drop_next: bool,
    warning: bool,
):
    """A cut entry that leaves entries out gives its next, and the reply a
    hint that names the page call. With the hint, each next, or both left
    off, a real analysis of a real raw, cut to the smallest budget, emits a
    cut with no way on, and the hook must refuse it. A hint that names only
    the page call is no way on for an entry with no next to pass it, and
    neither is a warning that says something else: only the entry's own
    rest or a stored_answer saying why no copy was kept is."""
    said = analyze_mod.say_what_was_cut

    def without_the_way_on(whole: Any) -> Any:
        annotate, apart = said(whole)

        def forgetful(reply: dict[str, Any], *rest: Any) -> None:
            annotate(reply, *rest)
            if drop_hint:
                reply.pop("hint", None)
            if warning:
                reply["warnings"] = ["The sources were read in the order given."]
            for entry in (reply.get("cut") or {}).values():
                entry.pop("rest", None)
                if drop_next:
                    entry.pop("next", None)

        return forgetful, apart

    monkeypatch.setattr(analyze_mod, "say_what_was_cut", without_the_way_on)

    with refused_reply("the cut entry"):
        await _analyze_cut_to_the_smallest_budget(work_dir, state_no_sim)


async def test_hook_rejects_a_cut_entry_whose_rest_is_said_again(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """An entry no cursor reads on from says where its rest is in its own
    rest, and nowhere else: a reply that also puts that text in its hint
    says one thing twice, and the hook must refuse it."""
    said = analyze_mod.say_what_was_cut

    def said_twice(whole: Any) -> Any:
        annotate, apart = said(whole)

        def repeated(reply: dict[str, Any], *rest: Any) -> None:
            annotate(reply, *rest)
            where = "The rest is in the stored answer under 'answer'."
            for entry in (reply.get("cut") or {}).values():
                entry.pop("next", None)
                entry["rest"] = where
            reply["hint"] = where

        return repeated, apart

    monkeypatch.setattr(analyze_mod, "say_what_was_cut", said_twice)

    with refused_reply("its rest is said again in a hint or a warning"):
        await _analyze_cut_to_the_smallest_budget(work_dir, state_no_sim)


async def _analyze_cut_to_the_smallest_budget(work_dir: Path, state: SessionState) -> None:
    """A real analysis of a real raw whose per-run rows are cut, as a reply
    to 60 sources at the smallest budget is."""
    raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
    recipe = {"key": "vout", "metric": "value", "expr": "V(out)", "at": "900u"}
    await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": f"d{index}"} for index in range(60)],
                "recipes": [recipe],
                "include": {"per_run": True},
                "budget": 500,
            }
        ),
        state,
    )


async def test_hook_rejects_a_count_of_what_was_left_out_with_no_way_on(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A count of what a list left out says beside it how to read the rest, as
    a truncated flag does. plot_waveform's trace summary, capped and with its
    hint left empty, emits traces_truncated with no way on, and the hook must
    refuse it."""
    from ltspice_mcp.tools import analysis as analysis_mod

    monkeypatch.setattr(analysis_mod, "_TRACE_SUMMARY_MAX", 1)
    monkeypatch.setattr(analysis_mod, "_rest_of_summary", lambda *args, **kwargs: "")
    raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")

    with refused_reply("traces_truncated says a list was cut short"):
        await analysis_mod.handle_plot_waveform(
            analysis_mod.PlotWaveformInput(path=str(raw), signals=["V(out)"], open=False),
            state_no_sim,
        )


def _scenario_tool_names() -> set[str]:
    """Tool names passed to ``session.call_tool(...)`` in the scenario script."""
    source = (Path(__file__).parent / "scenario_active_filter.py").read_text(encoding="utf-8")
    return set(re.findall(r"call_tool\(\s*[\"']([A-Za-z_]\w*)[\"']", source))


def test_scenario_calls_only_registered_tools():
    """Every tool the scenario script drives must exist in the live registry
    (aliases included), so a rename can't leave the script calling a dead name."""
    _, dispatch = get_tools()
    called = _scenario_tool_names()
    assert called, "parsed no call_tool names from the scenario — the regex has rotted"
    unknown = sorted(called - set(dispatch))
    assert not unknown, f"scenario calls tools absent from the registry: {unknown}"


# ---------------------------------------------------------------------------
# Delegated-contract attribution (the schema belongs to the handler, not to
# its registration): a tool that delegates to another handler must have that
# handler's structuredContent validated against the DELEGATE's declared
# contract, never against the delegating tool's envelope.
# ---------------------------------------------------------------------------


def _tran_recipe() -> list[dict[str, Any]]:
    return [{"key": "signal_stats", "metric": "signal_stats", "signal": "V(out)"}]


async def test_malformed_final_analyze_results_payload_still_trips_the_hook(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Stopping the walk at adapter frames must not blind the hook to the
    delegating tool's OWN envelope: corrupt the final assembled payload and
    the emission is rejected at analyze_results itself."""
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    original_assemble = analyze_mod._assemble

    def corrupting_assemble(*args: Any, **kwargs: Any):
        data = original_assemble(*args, **kwargs)
        data["results"] = "not-an-object"
        return data

    monkeypatch.setattr(analyze_mod, "_assemble", corrupting_assemble)
    with refused_reply("output_schema"):
        await handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {"sources": [{"path": str(raw), "label": "dut"}], "recipes": _tran_recipe()}
            ),
            state_no_sim,
        )


_CONSOLIDATED_MODULES = ("analyze", "experiments", "inspect_tools", "schematic_edit", "verify")


def _delegate_targets() -> dict[str, Any]:
    """Every handle_* name a consolidated module's source references, resolved
    to the actual handler object. Derived from source, never hand-listed, so a
    new delegation cannot dodge the closure test."""
    providers = [
        importlib.import_module(name)
        for name in (
            "ltspice_mcp.tools.analysis",
            "ltspice_mcp.lib.schematic_ops",
        )
    ]
    targets: dict[str, Any] = {}
    for mod_name in _CONSOLIDATED_MODULES:
        mod = importlib.import_module(f"ltspice_mcp.tools.{mod_name}")
        source = Path(str(mod.__file__)).read_text(encoding="utf-8")
        for name in set(re.findall(r"\bhandle_[a-z0-9_]+\b", source)):
            target = getattr(mod, name, None)
            if target is None:
                for provider in providers:
                    target = getattr(provider, name, None)
                    if target is not None:
                        break
            assert target is not None, (
                f"{mod_name} references {name}, which resolves in no tool module"
            )
            targets[name] = target
    return targets


def test_every_delegated_handler_resolves_to_a_declared_contract():
    """A future delegation that forgets its @declare_output_schema fails the
    suite instead of quietly inheriting the delegating tool's envelope."""
    targets = _delegate_targets()
    assert targets, "derived no delegate names — the source scan has rotted"
    missing = sorted(
        name for name, fn in targets.items() if getattr(fn, "__output_schema__", None) is None
    )
    assert not missing, (
        f"delegated handlers without a declared contract: {missing}. The hook "
        "attributes an emission to the first frame that declares one, so a "
        "delegate with none would be validated against the delegating tool's "
        "envelope instead — declare @declare_output_schema on it."
    )
