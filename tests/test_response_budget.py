"""Contracts for the caller-set response budget.

Four claims are worth a test each and are the reason this file exists: a
budget never costs the caller a fact, a budget never changes what a result IS,
a page shrunk to fit a budget still pages to every row, and the most degraded
experiment receipt costs the same however many cases the job ran.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import response_budget
from ltspice_mcp.lib.continuation import PAGE_CALL
from ltspice_mcp.server import GUIDE_REMINDER
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze as analyze_mod
from ltspice_mcp.tools import receipts as receipts_mod
from ltspice_mcp.tools.analyze import (
    OUTPUT_SCHEMA,
    AnalyzeResultsInput,
    _request_digest,
    handle_analyze_results,
)
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.jobs import (
    JOBS_OUTPUT_SCHEMA,
    JobsInput,
    handle_jobs,
)
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    job_done,
    make_experiment_job,
    read_page_entry,
    recorded_fixture_simulator,
    stage_recorded_fixture,
    submit_experiment,
)
from tests.test_analyze_results import _analyze

# A .step AC sweep: 45 attributed rows off one raw, which is the shape a budget
# has anything to say about.
_WIDE_RECIPE: dict[str, Any] = {
    "key": "loop",
    "metric": "bode_filter",
    "signal": "V(out)",
}
_WIDE_SOURCES = 15


def _wide_args(raw: Path, **extra: Any) -> AnalyzeResultsInput:
    return AnalyzeResultsInput.model_validate(
        {
            "sources": [
                {"path": str(raw), "label": f"corner{index:02d}"} for index in range(_WIDE_SOURCES)
            ],
            "recipes": [_WIDE_RECIPE],
            "all_steps": True,
            **extra,
        }
    )


async def _analysis(state: SessionState, raw: Path, **extra: Any) -> dict[str, Any]:
    result = await handle_analyze_results(_wide_args(raw, **extra), state)
    assert result.structured_content is not None
    jsonschema.Draft202012Validator(OUTPUT_SCHEMA).validate(result.structured_content)
    return result.structured_content


# The same fan-out with a spec every sample fails, so spec.fail_cases — not the
# per-run page — is what the response is mostly made of.
_SPEC_RECIPE: dict[str, Any] = {
    "key": "vout",
    "metric": "value",
    "expr": "V(out)",
    "at": "900u",
    "spec": {"max": -1.0},
}


async def _spec_analysis(state: SessionState, raw: Path, **extra: Any) -> dict[str, Any]:
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [
                    {"path": str(raw), "label": f"corner{index:02d}"}
                    for index in range(_WIDE_SOURCES)
                ],
                "recipes": [_SPEC_RECIPE],
                "all_steps": True,
                **extra,
            }
        ),
        state,
    )
    assert result.structured_content is not None
    jsonschema.Draft202012Validator(OUTPUT_SCHEMA).validate(result.structured_content)
    return result.structured_content


# Three recipes over the same fan-out: three value lists, so one page limit caps
# three row surfaces at once.
_SURFACE_RECIPES: list[dict[str, Any]] = [
    {"key": f"v_{at}", "metric": "value", "expr": "V(out)", "at": at}
    for at in ("100u", "500u", "900u")
]


# Fractions of an undegraded response's own size, spanning a met budget down
# past the floor. A cut that only misbehaves partway down is invisible to a
# floor-only probe, so every walk in this file covers the spread.
_WALK_DIVISORS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)


def _budget_walk(full: int) -> list[int]:
    """The distinct budgets to try against a response measuring ``full`` tokens.

    Distinct because the deeper divisors all clamp to the floor, and the same
    budget twice returns the same bytes — paying for that twice buys nothing.
    """
    return sorted(
        {max(full // divisor, response_budget.BUDGET_MIN_TOKENS) for divisor in _WALK_DIVISORS},
        reverse=True,
    )


def _observation(data: dict[str, Any], code: str) -> dict[str, Any] | None:
    for item in data.get("observations", []):
        if item.get("code") == code:
            return item
    return None


def _stable(data: Any) -> str:
    """JSON of ``data`` with the per-call result-set identity blanked.

    A result set gets a fresh random id on every call, and every cursor embeds
    it, so two runs of the same request never share those bytes — with or
    without a budget. Blanking them is what makes an equality claim about the
    REST of the response meaningful.
    """
    text = json.dumps(data, sort_keys=True)
    if isinstance(data, dict) and isinstance(data.get("result_set_id"), str):
        text = text.replace(data["result_set_id"], "<result_set>")
    return text


# ---------------------------------------------------------------------------
# The measure and the hint
# ---------------------------------------------------------------------------


def test_estimate_is_the_serializer_over_four():
    payload = {"a": [1, 2, 3], "b": "xyz"}
    expected = len(json.dumps(payload, separators=(",", ":"))) // 4
    assert response_budget.estimate_tokens(payload) == expected


def test_append_hint_preserves_the_route_and_deduplicates_detail():
    data = {"hint": "keep me"}
    response_budget.append_hint(data, "continue here")
    response_budget.append_hint(data, "continue here")

    assert data["hint"] == "keep me continue here"


# ---------------------------------------------------------------------------
# analyze_results
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestAnalysisBudget:
    async def test_a_met_budget_changes_nothing(self, state_no_sim: SessionState, work_dir: Path):
        """Absent and comfortably-met budgets return the same bytes: a budget
        is a ceiling, not a rendering mode.

        The server's own default is switched off here so 'absent' means what it
        says — with it on, a large default response is cut to the default and the
        two are legitimately different (TestServerDefaultBudget covers that)."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        state_no_sim.config.default_budget = 0
        plain = await _analysis(state_no_sim, raw)
        met = await _analysis(state_no_sim, raw, budget=1_000_000)
        assert _stable(met) == _stable(plain)
        assert _observation(met, "budget_truncated") is None

    async def test_budget_is_not_part_of_a_request_identity(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """The budget lives outside the hash a cursor is checked against, so two
        budgets over one analysis are the same request and share its cursors."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        plain = _request_digest(_wide_args(raw))
        budgeted = _request_digest(_wide_args(raw, budget=600))
        assert budgeted == plain

    async def test_the_row_view_is_part_of_the_request_a_cursor_reads(self, work_dir: Path):
        """A stored answer holds rows in one view, so a cursor reads them only
        for the request that gave it, include.fields included."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        first = _request_digest(
            _wide_args(raw, include={"per_run": {"limit": 5}, "fields": ["value"]})
        )
        second = _request_digest(
            _wide_args(raw, include={"per_run": {"limit": 5}, "fields": ["case_id"]})
        )
        assert first != second

    async def test_a_cursor_minted_under_a_budget_resumes_without_one(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A page is read from the cursor alone, so a cursor minted under a
        budget reads on with none."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        first = await _analysis(state_no_sim, raw, budget=900, include={"per_run": {"limit": 20}})
        cursor = first["cut"]["/results/loop/per_run/items"].get("next")
        assert cursor is not None
        resumed = await read_page_entry(state_no_sim, cursor)
        assert resumed["results"]["loop"]["per_run"]["returned"] > 0

    async def test_facts_survive_the_smallest_budget(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A budget squeezes presentation. Failures, observations, coverage and
        the spec verdict come back whole or the response is a lie."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        recipes = [
            _WIDE_RECIPE,
            {"key": "absent", "metric": "bode_filter", "signal": "V(nope)"},
        ]
        args = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": recipes,
                "budget": response_budget.BUDGET_MIN_TOKENS,
            }
        )
        result = await handle_analyze_results(args, state_no_sim)
        assert result.structured_content is not None
        data = result.structured_content
        jsonschema.Draft202012Validator(OUTPUT_SCHEMA).validate(data)
        assert data["failures"], "a failing recipe's record is a fact, not presentation"
        assert data["coverage"]["runs_requested"] == 1
        assert data["coverage"]["runs_analyzed"] == 1
        # A cut is said by cut, not by a budget_truncated note; the identity echo is a
        # list like any other, cut to what fits and never below one entry.
        assert _observation(data, "budget_truncated") is None
        assert data["source_hashes"]
        assert data["result_set_id"]

    async def test_a_response_over_its_budget_says_so(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A response whose fact floor is bigger than the budget comes back over
        it — and says so rather than dropping facts to fit."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        data = await _analysis(
            state_no_sim,
            raw,
            budget=response_budget.BUDGET_MIN_TOKENS,
            include={"per_run": {"limit": 45}},
        )
        floor = response_budget.estimate_tokens(data)
        observation = _observation(data, "budget_not_met")
        if floor > response_budget.BUDGET_MIN_TOKENS:
            assert observation is not None
            assert "over its target of" in observation["detail"]
        else:
            assert observation is None

    async def test_every_budget_in_the_walk_stays_inside_the_schema(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """No budget yields a reply this tool's own schema rejects — walked from
        a met budget down to the floor."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        plain = await _analysis(state_no_sim, raw, include={"per_run": {"limit": 45}})
        for budget in _budget_walk(response_budget.estimate_tokens(plain)):
            data = await _analysis(
                state_no_sim, raw, budget=budget, include={"per_run": {"limit": 45}}
            )
            jsonschema.Draft202012Validator(OUTPUT_SCHEMA).validate(data)

    async def test_a_budget_cuts_lists_and_keeps_every_opt_in(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A budget is a target the presenter cuts lists to; what the caller
        asked to include stays included, cut like any list."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        include = {"per_run": {"limit": 45}, "provenance": True, "signals_available": True}
        state_no_sim.config.default_budget = 0
        plain = await _analysis(state_no_sim, raw, include=include)
        assert plain["source_hashes"][0].get("raw_sha256") is not None

        data = await _analysis(
            state_no_sim, raw, budget=response_budget.BUDGET_MIN_TOKENS, include=include
        )
        assert _observation(data, "budget_truncated") is None
        assert data["source_hashes"][0].get("raw_sha256") is not None
        assert data["signals_available"]
        page = data["results"]["loop"]["per_run"]
        assert page["returned"] < plain["results"]["loop"]["per_run"]["returned"]
        assert page["returned"] == len(page["items"])
        assert data["cut"]["/results/loop/per_run/items"]["next"]

    async def test_shrunk_pages_still_reach_every_row(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """The point of shrinking before assembly: a cursor from a shrunk page
        resumes at the row after the last one shown — no gap, no repeat."""
        state_no_sim.config.default_budget = 0
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        plain = await _analysis(state_no_sim, raw, include={"per_run": {"limit": 45}})
        page = plain["results"]["loop"]["per_run"]
        expected = [(row["source"], row["step_index"]) for row in page["items"]]
        assert page["total"] == len(expected) > 40

        pointer = "/results/loop/per_run/items"
        seen: list[tuple[Any, Any]] = []
        page_data = await _analysis(
            state_no_sim,
            raw,
            budget=response_budget.BUDGET_MIN_TOKENS,
            include={"per_run": {"limit": 45}},
        )
        cursor: str | None = None
        for _ in range(400):
            page = page_data["results"]["loop"]["per_run"]
            rows = page["items"]
            assert rows, "a shrunk page must still carry at least one row"
            assert page["returned"] < 45, "this budget is supposed to shrink the page"
            seen.extend((row["source"], row["step_index"]) for row in rows)
            cursor = page_data["cut"][pointer].get("next")
            if cursor is None:
                break
            page_data = await read_page_entry(
                state_no_sim, cursor, budget=response_budget.BUDGET_MIN_TOKENS
            )
        assert cursor is None, "the shrunk page chain never terminated"
        assert seen == expected

    async def test_the_same_budget_gives_the_same_bytes(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        first = await _analysis(state_no_sim, raw, budget=800)
        second = await _analysis(state_no_sim, raw, budget=800)
        assert _stable(first) == _stable(second)

    async def test_a_spec_heavy_call_shrinks_its_fail_cases(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A call whose size is mostly its failing cases is cut in spec.fail_cases
        rather than going out over budget_not_met. The page shrinks; the fail
        COUNT does not."""
        state_no_sim.config.default_budget = 0
        raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
        plain = await _spec_analysis(state_no_sim, raw)
        wide = plain["results"]["vout"]["spec"]
        assert wide["fail_count"] > 4, "fixture stopped producing failing cases"
        assert "truncated" not in wide["fail_cases"]

        data = await _spec_analysis(state_no_sim, raw, budget=response_budget.BUDGET_MIN_TOKENS)
        spec = data["results"]["vout"]["spec"]
        page = spec["fail_cases"]["items"]
        assert len(page) < wide["fail_cases"]["returned"]
        assert spec["fail_count"] == wide["fail_count"], "a count is a fact, not a page"
        assert spec["verdict"] == wide["verdict"]

    async def test_a_grouped_call_leaves_groups_whole_that_a_cut_would_not_shorten(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A group list is cut like any list, but three short groups cost
        less than the ``cut`` entry that would replace two of them: the reply
        sends them whole and cuts what does shorten it."""
        state_no_sim.config.default_budget = 0
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        plain = await _analysis(state_no_sim, raw, group_by=["r"])
        every_group = plain["results"]["loop"]["groups"]
        assert len(every_group) > 1

        data = await _analysis(
            state_no_sim, raw, group_by=["r"], budget=response_budget.BUDGET_MIN_TOKENS
        )
        entry = data["results"]["loop"]
        assert entry["groups"] == every_group
        assert "/results/loop/groups" not in data.get("cut", {})

    async def test_several_row_surfaces_share_the_budget_instead_of_each_taking_it(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Three recipes' value lists share one budget: each is cut so that the
        reply fits, rather than each taking the whole allowance and the reply
        coming back budget_not_met for a request whose smaller page would have
        fitted."""
        state_no_sim.config.default_budget = 0
        raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
        full = response_budget.estimate_tokens(
            await _analysis(state_no_sim, raw, recipes=_SURFACE_RECIPES)
        )

        # A sixth of the whole is below the floor now that the identity echo
        # keeps one entry of its list where it once was emptied.
        for divisor in (2, 3, 4):
            budget = full // divisor
            data = await _analysis(state_no_sim, raw, recipes=_SURFACE_RECIPES, budget=budget)
            assert _observation(data, "budget_not_met") is None, budget
            assert response_budget.estimate_tokens(data) <= budget
            assert all(entry.get("values") for entry in data["results"].values()), budget

    async def test_a_budget_below_the_floor_is_refused_at_the_edge(self):
        """Not a silent clamp: a number no cut could ever meet is a
        request error, so the caller learns the floor instead of guessing."""
        with pytest.raises(Exception, match="greater than or equal to 500"):
            AnalyzeResultsInput.model_validate(
                {"sources": [{"path": "x.raw"}], "recipes": [_WIDE_RECIPE], "budget": 1}
            )


@pytest.mark.asyncio
async def test_a_receipts_cursor_starts_after_the_rows_it_holds(
    state_no_sim: SessionState, work_dir: Path
):
    """The cut's cursor reads the job's record from the first row the reply
    left out: a status under the floor budget, then the runs it names."""
    job = make_experiment_job(state_no_sim, job_id="b_cursor", count=80, status="completed")
    data = await _jobs(
        state_no_sim,
        action="status",
        job_id=job.job_id,
        budget=response_budget.BUDGET_MIN_TOKENS,
    )
    page = data["runs"]
    cut = data["cut"]["/runs/items"]
    assert 1 <= page["returned"] == cut["returned"] < 80
    assert [row["case_id"] for row in page["items"]] == [
        case.case_id for case in job.cases[: page["returned"]]
    ]
    follow = await read_page_entry(
        state_no_sim, cut["next"], budget=response_budget.BUDGET_MIN_TOKENS
    )
    assert follow["cut"]["/runs/items"]["offset"] == page["returned"]
    assert follow["runs"]["items"][0]["case_id"] == job.cases[page["returned"]].case_id


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------


def _batch_with_runs(state, count: int):
    """A completed experiment with ``count`` produced cases — the runs page
    the jobs budget has to shrink."""
    return make_experiment_job(state, job_id="b_budget", count=count, status="completed")


async def _jobs(state: SessionState, **values: Any) -> dict[str, Any]:
    result = await handle_jobs(JobsInput.model_validate(values), state)
    assert result.structured_content is not None
    jsonschema.Draft202012Validator(JOBS_OUTPUT_SCHEMA).validate(result.structured_content)
    return result.structured_content


@pytest.mark.asyncio
class TestServerDefaultBudget:
    """The budget that runs when the caller sets none.

    Opting in to a budget requires already knowing the response is too big —
    which a caller learns by receiving it. The server therefore applies its own
    target, which cuts lists and no fact, and revokes no detail the caller asked
    for.
    """

    async def test_a_large_default_response_is_cut_with_a_cursor(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        state_no_sim.config.default_budget = 500
        trimmed = await _analysis(state_no_sim, raw)
        assert trimmed["results"]["loop"]["values"]
        assert trimmed["cut"]["/results/loop/values"]["next"]
        assert _observation(trimmed, "budget_truncated") is None

    async def test_the_default_and_a_caller_budget_are_one_target(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """The same number from the config or the call gives the same reply:
        the default is the same target, not a milder one."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        state_no_sim.config.default_budget = 500
        defaulted = await _analysis(state_no_sim, raw, include={"per_run": {"limit": 20}})
        state_no_sim.config.default_budget = 0
        explicit = await _analysis(
            state_no_sim, raw, budget=500, include={"per_run": {"limit": 20}}
        )
        assert _stable(defaulted) == _stable(explicit)
        assert defaulted["results"]["loop"]["per_run"]["returned"] < 20

    async def test_zero_disables_the_default_entirely(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        state_no_sim.config.default_budget = 0
        undegraded = await _analysis(state_no_sim, raw, include={"provenance": True})
        assert undegraded["source_hashes"], "nothing should have been trimmed"

    async def test_facts_come_back_whole_under_the_default(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        state_no_sim.config.default_budget = 500
        args = AnalyzeResultsInput.model_validate(
            {
                "sources": [{"path": str(raw), "label": "dut"}],
                "recipes": [
                    _WIDE_RECIPE,
                    {"key": "absent", "metric": "bode_filter", "signal": "V(nope)"},
                ],
            }
        )
        result = await handle_analyze_results(args, state_no_sim)
        data = result.structured_content
        assert data is not None
        assert data["failures"], "a failing recipe is a fact, not presentation"
        assert data["coverage"]["runs_analyzed"] >= 1


_FIVE_TRACES = ["V(in)", "V(out)", "I(C1)", "I(R1)", "I(V1)"]


async def _waveform_reply(
    state: SessionState, raw: Path, *, budget: int | None = None, **recipe: Any
) -> dict[str, Any]:
    """Five traces of one transient, inline, as one ``waveform`` recipe."""
    extra = {} if budget is None else {"budget": budget}
    recipes = [{"key": "w", "metric": "waveform", "signals": _FIVE_TRACES, **recipe}]
    return await _analyze(state, raw, recipes, **extra)


def _inline_values(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [row["value"] for row in entry["values"]]


def _thinning_warnings(entry: dict[str, Any]) -> list[str]:
    return [warning for warning in entry.get("warnings", []) if "thinned" in warning]


@pytest.mark.asyncio
class TestWaveformSamplesFitTheBudget:
    """Five traces of a 221-point transient fit the budget: the samples, a
    bounded min/max decimation, are thinned further to fit, keeping each
    bucket's extremes."""

    async def test_the_server_default_thins_an_unsized_waveform_to_fit(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        state_no_sim.config.default_budget = 0
        full = await _waveform_reply(state_no_sim, raw)
        state_no_sim.config.default_budget = 2000
        thinned = await _waveform_reply(state_no_sim, raw)

        assert response_budget.estimate_tokens(full) > 2000, "the premise: over the default"
        assert response_budget.estimate_tokens(thinned) <= 2000
        (whole,) = _inline_values(full["results"]["w"])
        (thin,) = _inline_values(thinned["results"]["w"])
        assert thin["points_total"] == whole["points_total"]
        assert thin["points_returned"] == len(thin["x"]) < whole["points_returned"]
        for before, after in zip(whole["series"], thin["series"], strict=True):
            assert after["signal"] == before["signal"]
            assert len(after["y"]) == len(thin["x"])
            assert min(after["y"]) == min(before["y"])
            assert max(after["y"]) == max(before["y"])
        (warning,) = _thinning_warnings(thinned["results"]["w"])
        # The warning says what was done; the cut entry says where every point is.
        rest = thinned["cut"]["/results/w/values/0/value/x"]["rest"]
        assert rest not in warning
        assert rest.endswith(" sends every point; format 'csv' writes every sample to a file")
        assert _observation(thinned, "budget_not_met") is None
        # The call the rest names sends every point.
        called = re.fullmatch(r"analyze_results\(\.\.\., budget=(\d+)\) sends .*", rest)
        assert called is not None, rest
        again = await _waveform_reply(state_no_sim, raw, budget=int(called.group(1)))
        (every,) = _inline_values(again["results"]["w"])
        assert every["points_returned"] == whole["points_returned"]
        assert "/results/w/values/0/value/x" not in again.get("cut", {})

    async def test_a_reply_too_long_thins_an_explicit_max_points_too(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """max_points is the most points the answer holds; a reply too long for
        its target shows fewer, and its cut gives the points held and shown."""
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        state_no_sim.config.default_budget = 2000
        data = await _waveform_reply(state_no_sim, raw, max_points=2000)

        assert response_budget.estimate_tokens(data) <= 2000
        (value,) = _inline_values(data["results"]["w"])
        assert value["points_returned"] < value["points_total"]
        cut = data["cut"]["/results/w/values/0/value/x"]
        assert (cut["total"], cut["returned"]) == (value["points_total"], len(value["x"]))
        assert "next" not in cut
        assert "csv" in cut["rest"]
        # The budget the cut entry names sends every point the caller asked for.
        named = re.search(r"analyze_results\(\.\.\., budget=(\d+)\)", cut["rest"])
        assert named is not None, cut
        every = await _waveform_reply(
            state_no_sim, raw, budget=int(named.group(1)), max_points=2000
        )
        (whole,) = _inline_values(every["results"]["w"])
        assert whole["points_returned"] == whole["points_total"] == len(whole["x"])
        assert "cut" not in every

    async def test_a_caller_budget_thins_as_the_default_does(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        state_no_sim.config.default_budget = 0
        data = await _waveform_reply(state_no_sim, raw, budget=2000, max_points=2000)

        assert response_budget.estimate_tokens(data) <= 2000
        (value,) = _inline_values(data["results"]["w"])
        assert value["points_returned"] < value["points_total"]
        assert _thinning_warnings(data["results"]["w"])
        assert "budget" in data["cut"]["/results/w/values/0/value/x"]["rest"]
        assert _observation(data, "budget_truncated") is None

    async def test_receipts_thin_their_attached_waveform_to_fit(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """A receipt's attached waveform is thinned under the server's default
        too, whatever max_points the request set, and every case's row is
        shown or reached by the cut's cursor."""
        budget = state_with_sim.config.default_budget
        recipe = {"key": "w", "metric": "waveform", "signals": ["V(in)", "V(out)"]}
        receipt = await _grid_receipt(state_with_sim, grid_deck, 4, None, recipes=[recipe])
        status = await _jobs(state_with_sim, action="status", job_id=receipt["job_id"])

        for data in (receipt, status):
            assert response_budget.estimate_tokens(data) <= budget
            entry = data["analysis"]["result"]["results"]["w"]
            values = _inline_values(entry)
            cut = data["analysis"]["result"].get("cut", {}).get("/results/w/values")
            assert len(values) == (4 if cut is None else cut["returned"])
            assert cut is None or (cut["total"] == 4 and cut["next"])
            for value in values:
                assert value["points_returned"] == len(value["x"]) < value["points_total"]
            (warning,) = _thinning_warnings(entry)
            result_cut = data["analysis"]["result"]["cut"]
            rests = [
                cut_entry["rest"]
                for pointer, cut_entry in result_cut.items()
                if pointer.endswith("/value/x")
            ]
            assert rests and all("analyze_results(..., budget=" in rest for rest in rests)
            assert not any(rest in warning for rest in rests)


def _named_budget(data: dict[str, Any]) -> int:
    """The budget the cut entry of every thinned series names as sending every
    point: one number for the reply."""
    named = {
        int(match.group(1))
        for pointer, entry in data["cut"].items()
        if pointer.endswith(("/value/x", "/value/series"))
        and (match := re.search(r"analyze_results\(\.\.\., budget=(\d+)\)", entry["rest"]))
    }
    assert len(named) == 1, data["cut"]
    return named.pop()


def _thinned_series(data: dict[str, Any]) -> list[str]:
    return [
        pointer
        for pointer in data.get("cut", {})
        if pointer.endswith(("/value/x", "/value/series"))
    ]


_FIVE_TRACE_REQUEST: dict[str, Any] = {
    "recipes": [{"key": "w", "metric": "waveform", "signals": _FIVE_TRACES}]
}


@pytest.mark.asyncio
class TestTheNamedBudgetSendsEveryPoint:
    """The budget a thinned series names is the one at which the reply is
    whole, through the tool door, in every state of a session: the
    read-the-guide reminder the door closes a session's first reply with is
    counted, so the named call sent as the first call of a session (a
    restarted server) is whole too."""

    async def test_sent_in_a_session_that_has_not_read_the_guide(
        self, config: ServerConfig, work_dir: Path
    ):
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        request = {**_FIVE_TRACE_REQUEST, "sources": [{"path": str(raw)}]}
        config.default_budget = 2000
        first = SessionState.create(config, available={})
        thinned = await dispatched(first, "analyze_results", **request)
        assert _thinned_series(thinned), "the premise: the default thins the series"
        assert GUIDE_REMINDER in thinned["hint"], "the premise: the first reply holds it"
        budget = _named_budget(thinned)

        # The same session, whose reminder is spent, and a new one that has
        # not read the guide, whose first reply carries it.
        for state in (first, SessionState.create(config, available={})):
            again = await dispatched(state, "analyze_results", **request, budget=budget)
            assert _thinned_series(again) == [], again.get("cut")
            (value,) = _inline_values(again["results"]["w"])
            assert value["points_returned"] == value["points_total"] == len(value["x"])
        # The Python API driving its own pages takes the same budget. It
        # closes no reply with the reminder, so this leg guards that door
        # against a budget it does not apply as named.
        api = SyncApi(SessionState.create(config, available={}))
        page = await asyncio.to_thread(
            api.analyze_results, raw_page=True, budget=budget, **request
        )
        assert _thinned_series(page) == [], page.get("cut")

    async def test_in_a_session_that_has_read_the_guide_it_is_not_far_above_the_need(
        self, config: ServerConfig, work_dir: Path
    ):
        """The named budget counts the reminder this session no longer gets,
        so it is above what this session needs by at most the reminder's
        tokens as a ``hint`` of its own: one budget below that thins. Fails on
        a margin that counts more than the reminder."""
        raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        request = {**_FIVE_TRACE_REQUEST, "sources": [{"path": str(raw)}]}
        config.default_budget = 2000
        state = SessionState.create(config, available={})
        await dispatched(state, "inspect", queries=[{"kind": "guide"}])
        thinned = await dispatched(state, "analyze_results", **request)
        budget = _named_budget(thinned)
        whole = await dispatched(state, "analyze_results", **request, budget=budget)
        assert _thinned_series(whole) == []
        # The reply holds no hint, so the reminder would be one: the
        # characters of ',"hint":"<reminder>"', in tokens of four characters
        # rounded up.
        assert "hint" not in whole
        margin = -(-len(',"hint":' + json.dumps(GUIDE_REMINDER)) // 4)
        below = await dispatched(state, "analyze_results", **request, budget=budget - margin - 1)
        assert _thinned_series(below), "the named budget is further above the need"

    async def test_a_page_names_the_budget_of_the_whole_answer(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """A page of a cut reply, read with the page call, names for its
        thinned series the budget at which the first call sends the whole
        answer. Guards against measuring the page, or the answer with the
        kept fields of the tool that reads the page, in place of the
        answer as analyze_results sends it."""
        receipt = await _grid_receipt(
            state_with_sim,
            grid_deck,
            8,
            10**6,
            recipes=[{"key": "m", "metric": "signal_stats", "signal": "V(out)"}],
        )
        request = {
            "sources": [{"job_id": receipt["job_id"], "runs": "all"}],
            "recipes": [{"key": "w", "metric": "waveform", "signals": ["V(in)", "V(out)"]}],
        }
        first = await dispatched(state_with_sim, "analyze_results", **request, budget=2000)
        page = await read_page_entry(
            state_with_sim, first["cut"]["/results/w/values"]["next"], budget=2000
        )
        assert _thinned_series(page), "the premise: the page thins its series"
        whole = await dispatched(
            state_with_sim, "analyze_results", **request, budget=_named_budget(page)
        )
        assert _thinned_series(whole) == [] and "cut" not in whole, whole.get("cut")

    async def test_the_call_a_receipt_names_is_not_enough_and_its_reply_names_one_that_is(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """The analysis attached to a receipt is not the reply a later
        analyze_results call gives (its source is the experiment, not the
        job), so the budget it names is short of the later reply's need: the
        named call thins again. The budget that reply names sends every
        point, so a caller following the names arrives in two calls."""
        request = {"recipes": [{"key": "w", "metric": "waveform", "signals": ["V(in)", "V(out)"]}]}
        receipt = await _grid_receipt(state_with_sim, grid_deck, 4, None, **request)
        attached = receipt["analysis"]["result"]
        assert _thinned_series(attached), "the premise: the receipt thins its series"
        sources = [{"job_id": receipt["job_id"], "runs": "all"}]
        first = await dispatched(
            state_with_sim,
            "analyze_results",
            sources=sources,
            **request,
            budget=_named_budget(attached),
        )
        assert _thinned_series(first), "the receipt's named budget now sends every point"
        second = await dispatched(
            state_with_sim,
            "analyze_results",
            sources=sources,
            **request,
            budget=_named_budget(first),
        )
        assert _thinned_series(second) == [] and "cut" not in second, second.get("cut")


@pytest.mark.asyncio
class TestJobsBudget:
    async def test_a_met_budget_changes_nothing(self, state_no_sim: SessionState, work_dir: Path):
        job = _batch_with_runs(state_no_sim, 60)
        # The same target, once from the server's default and once from the
        # call: with no target at all an MCP reply holds 50 run rows.
        state_no_sim.config.default_budget = 1_000_000
        plain = await _jobs(state_no_sim, action="runs", job_id=job.job_id)
        met = await _jobs(state_no_sim, action="runs", job_id=job.job_id, budget=1_000_000)
        assert _stable(met) == _stable(plain)

    async def test_shrunk_run_pages_reach_every_record(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = _batch_with_runs(state_no_sim, 60)
        plain = await _jobs(state_no_sim, action="runs", job_id=job.job_id)
        assert plain["runs"]["total"] == 60
        expected = [f"case-{index:04d}" for index in range(60)]

        seen: list[str] = []
        cursor: str | None = None
        page = await _jobs(
            state_no_sim,
            action="runs",
            job_id=job.job_id,
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        for _ in range(200):
            rows = page["runs"]["items"]
            assert rows
            assert page["runs"]["returned"] < 50, "this budget is supposed to shrink the page"
            seen.extend(row["case_id"] for row in rows)
            cursor = page["cut"]["/runs/items"].get("next")
            if cursor is None:
                break
            page = await read_page_entry(
                state_no_sim, cursor, budget=response_budget.BUDGET_MIN_TOKENS
            )
        assert cursor is None
        assert seen == expected

    async def test_rows_keep_their_keys_at_every_budget(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A budget shrinks the page, never a row: a produced run's paths
        dropped under a budget read back as absent to a caller reading its
        log from the row."""
        job = _batch_with_runs(state_no_sim, 60)
        job.cases[7].status = "failed"
        job.cases[7].raw_file = None
        job.cases[7].log_file = None
        plain = await _jobs(state_no_sim, action="runs", job_id=job.job_id)
        assert "raw" in plain["runs"]["items"][0]

        page = await _jobs(
            state_no_sim,
            action="runs",
            job_id=job.job_id,
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        rows = page["runs"]["items"]
        assert page["runs"]["returned"] < 60, "this budget is supposed to shrink the page"
        assert all(set(row) == set(plain["runs"]["items"][0]) for row in rows)

    async def test_facts_and_handles_survive(self, state_no_sim: SessionState, work_dir: Path):
        job = _batch_with_runs(state_no_sim, 60)
        data = await _jobs(
            state_no_sim,
            action="runs",
            job_id=job.job_id,
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        assert "failures" not in data
        assert data["job_id"] == job.job_id
        assert data["status"] == job.status
        # The cut says what the page holds; no note claims nothing was cut.
        cut = data["cut"]["/runs/items"]
        assert cut["total"] == 60 and 1 <= cut["returned"] < 60
        assert _observation(data, "budget_truncated") is None


# ---------------------------------------------------------------------------
# The experiment receipt's floor
# ---------------------------------------------------------------------------

_GRID_DECK = "* grid\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n"

# Three recipes with no reduction, so the attached analysis carries one row per
# run for each of them: a run page plus three row surfaces under one limit.
_GRID_RECIPES: list[dict[str, Any]] = [
    {"key": f"v_{at}", "metric": "value", "expr": "V(out)", "at": at}
    for at in ("100u", "500u", "900u")
]

# How far the floor may move between a 4-case and a 64-case grid: the digits
# of the counts it reports, not anything per case.
_FLOOR_DIGIT_SLACK = 16


# A signal no run carries: the recipe fails the same way on every run.
_ABSENT_SIGNAL_RECIPE: dict[str, Any] = {
    "key": "absent",
    "metric": "value",
    "expr": "V(nope)",
    "at": "900u",
}


@pytest.fixture
def grid_deck(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The grid's deck, run by a stand-in simulator that hands back a recorded raw+log."""
    recorded_fixture_simulator(monkeypatch)
    deck = work_dir / "grid.cir"
    deck.write_text(_GRID_DECK)
    return deck


async def _grid_receipt(
    state: SessionState,
    deck: Path,
    cases: int,
    budget: int | None,
    recipes: list[dict[str, Any]] = _GRID_RECIPES,
) -> dict[str, Any]:
    """A completed ``cases``-case grid over two-by-two by ``cases // 4`` values.

    ``budget=None`` sends none, so the server's default applies.
    """
    values = [f"{index}k" for index in range(1, cases // 4 + 1)]
    payload: dict[str, Any] = {
        "request_id": f"grid-{recipes[0]['key']}-{cases}-{budget}",
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        "variations": [
            {"kind": "assign", "assign": {"R1": values, "C1": ["1u", "2u"], "V1": ["1", "2"]}}
        ],
        "analyze": {"recipes": recipes},
    }
    if budget is not None:
        payload["budget"] = budget
    _is_error, data = await submit_experiment(state, payload)
    if data["status"] != "completed":
        # The call's own wait can end before a slow runner finishes the job:
        # wait for the job, then replay its request_id for the finished receipt.
        assert await job_done(state, state.all_jobs[data["job_id"]])
        _is_error, data = await submit_experiment(state, payload)
    assert data["status"] == "completed", data["hint"]
    assert data["completeness"]["produced"] == cases
    return data


def _assert_floor_flat(small: dict[str, Any], large: dict[str, Any]) -> None:
    """Two floors that differ by the digits of their counts, nothing per case.
    ``runs_not_shown`` is bounded on its own (``NOT_SHOWN_BOUND_TOKENS``), so
    it is measured apart."""
    for floor in (small, large):
        note = floor.get("runs_not_shown")
        if note is not None:
            assert (
                response_budget.estimate_tokens({"runs_not_shown": note})
                <= receipts_mod.NOT_SHOWN_BOUND_TOKENS
            )
    lean = [{k: v for k, v in floor.items() if k != "runs_not_shown"} for floor in (small, large)]
    sizes = (response_budget.estimate_tokens(lean[0]), response_budget.estimate_tokens(lean[1]))
    assert sizes[1] - sizes[0] <= _FLOOR_DIGIT_SLACK, sizes


@pytest.mark.asyncio
class TestReceiptFloor:
    """The most degraded receipt costs the same whatever the job's size.

    A budget is set because a receipt is large, and a receipt is large because
    the job ran many cases. A floor that carried a row per case — a run row, an
    attributed value per recipe, an identity echo per run — grew with exactly
    the number that made the caller reach for a budget, so a big grid came back
    over any budget it could set. At the floor one run row stays, the rest are
    counted in ``cut``, and its cursor reads every one from the job's record.
    """

    async def test_the_floor_does_not_grow_with_the_case_count(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        floor = response_budget.BUDGET_MIN_TOKENS

        receipts = {
            cases: await _grid_receipt(state_with_sim, grid_deck, cases, floor)
            for cases in (4, 64)
        }
        statuses = {
            cases: await _jobs(
                state_with_sim, action="status", job_id=data["job_id"], budget=floor
            )
            for cases, data in receipts.items()
        }

        _assert_floor_flat(receipts[4], receipts[64])
        _assert_floor_flat(statuses[4], statuses[64])
        large = receipts[64]
        # Counted, not carried: completeness and the cut say how many runs
        # there are; one row stays, and no per-run echo is inline.
        assert large["completeness"]["expanded"] == large["runs"]["total"] == 64
        assert large["runs"]["returned"] == large["cut"]["/runs/items"]["returned"] >= 1
        assert len(large["analysis"]["result"]["source_hashes"]) == 1
        assert large["analysis"]["result"]["coverage"]["runs_analyzed"] == 64
        assert _observation(large, "budget_truncated") is None
        assert large["hint"].count(PAGE_CALL) == 1

        # The cursor is the route back to every row, in order.
        seen = [row["case_id"] for row in large["runs"]["items"]]
        cursor = large["cut"]["/runs/items"].get("next")
        while cursor is not None:
            page = await read_page_entry(state_with_sim, cursor)
            seen.extend(row["case_id"] for row in page["runs"]["items"])
            cursor = page["cut"]["/runs/items"].get("next")
        assert seen == [f"dut-case-{index:04d}" for index in range(64)]

    async def test_a_recipe_failing_on_every_run_is_one_counted_row(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """Failures are a fact channel no budget cuts, so a failure per run kept
        the floor growing with the job: a signal no run carries is one message
        per run, identical but for ``where``. It is one reason, so one row,
        counted — on the receipt and on analyze_results over the job alike."""
        floor = response_budget.BUDGET_MIN_TOKENS
        # The row names its places up to a cap, so the floor stops moving once
        # the job has more runs than that: both sizes here are past it.
        sizes = (16, 64)
        assert sizes[0] > analyze_mod._FAILURE_WHERE_CAP
        # The places, in run order, capped: the count says how many more.
        places = [
            f"experiment:dut-case-{index:04d}" for index in range(analyze_mod._FAILURE_WHERE_CAP)
        ]

        # A session sends a pointer once, and says once that it shortened
        # one: two receipts before the measured ones say both, so the two
        # measured differ by their counts alone.
        for cases in (4, 8):
            await _grid_receipt(
                state_with_sim, grid_deck, cases, floor, recipes=[_ABSENT_SIGNAL_RECIPE]
            )
        receipts = {
            cases: await _grid_receipt(
                state_with_sim, grid_deck, cases, floor, recipes=[_ABSENT_SIGNAL_RECIPE]
            )
            for cases in sizes
        }

        _assert_floor_flat(receipts[sizes[0]], receipts[sizes[1]])
        for cases, data in receipts.items():
            (row,) = data["analysis"]["result"]["failures"]
            assert row["code"] == "recipe_failed"
            assert row["count"] == cases
            assert row["wheres"] == places
            assert row["where"] == places[0]

        standalone = await handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {
                    "sources": [{"job_id": receipts[64]["job_id"]}],
                    "recipes": [_ABSENT_SIGNAL_RECIPE],
                }
            ),
            state_with_sim,
        )
        data = standalone.structured_content
        assert data is not None
        jsonschema.Draft202012Validator(OUTPUT_SCHEMA).validate(data)
        (row,) = data["failures"]
        assert row["count"] == 64
        assert data["coverage"]["runs_requested"] == 64
        assert data["coverage"]["runs_analyzed"] == 0
        assert data["outcome"] != "complete"

    async def test_a_budget_the_rows_can_share_keeps_as_many_as_fit(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """A receipt with several row surfaces keeps as many rows as fit its
        budget, measured on the reply itself rather than priced as one page
        that cuts nothing."""
        budget = 6000

        data = await _grid_receipt(state_with_sim, grid_deck, 24, budget)

        assert _observation(data, "budget_not_met") is None
        assert response_budget.estimate_tokens(data) <= budget
        assert 0 < data["runs"]["returned"] < 24

    async def test_a_jobs_receipt_keeps_as_many_rows_as_the_run_receipt(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """One receipt, one measure. jobs(status) left the attached analysis's
        rows out of its estimate, charging them as fixed cost, so it started its
        search at one row and returned that where run_experiments, for the same
        job under the same budget, returned as many as fit."""
        budget = 6000
        receipt = await _grid_receipt(state_with_sim, grid_deck, 24, budget)

        status = await _jobs(
            state_with_sim, action="status", job_id=receipt["job_id"], budget=budget
        )

        assert _observation(status, "budget_not_met") is None
        assert response_budget.estimate_tokens(status) <= budget
        # The envelopes differ by a few keys, which may cost a row either way.
        assert abs(status["runs"]["returned"] - receipt["runs"]["returned"]) <= 1, (
            status["runs"]["returned"],
            receipt["runs"]["returned"],
        )

    async def test_the_server_default_cuts_the_receipt_beside_its_attached_analysis(
        self, state_with_sim: SessionState, grid_deck: Path
    ):
        """The attached analysis is cut under the receipt's target like its
        run rows: each of its lists at least one entry, the rest behind the
        cursor its cut names."""
        state_with_sim.config.default_budget = response_budget.BUDGET_MIN_TOKENS

        data = await _grid_receipt(state_with_sim, grid_deck, 4, None, recipes=_GRID_RECIPES[:1])

        attached = data["analysis"]["result"]
        assert attached["source_hashes"]
        assert attached["results"]["v_100u"]["values"]
        # A list of the analysis is cut where that shortens the reply, and
        # each cut it names reads on.
        assert all("next" in entry for entry in attached.get("cut", {}).values())
        assert 1 <= data["runs"]["returned"] == data["cut"]["/runs/items"]["returned"] <= 4
        assert _observation(data, "budget_truncated") is None


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def _many_component_netlist(work_dir: Path, count: int) -> Path:
    path = work_dir / "budget_deck.cir"
    lines = ["* budget deck"]
    lines += [f"R{index} n{index} 0 {index + 1}k" for index in range(count)]
    lines += [".op", ".end"]
    path.write_text("\n".join(lines) + "\n")
    return path


async def _inspect(state: SessionState, queries: list[dict[str, Any]], **extra: Any):
    result = await handle_inspect(
        InspectInput.model_validate({"queries": queries, **extra}), state
    )
    assert result.structured_content is not None
    return result.structured_content


def test_the_api_automatic_door_gets_no_server_default(state_no_sim: SessionState, work_dir: Path):
    """The interface that promises complete results gets no server default target.

    It refuses ``budget`` outright, so a response degraded there would route the
    caller at the one field that interface rejects — and its promise of complete
    results would be false while the server quietly trimmed the presentation.

    Sync rather than async because the interface's own bridge runs the call to
    completion on its own loop, which is the thing under test.
    """
    path = _many_component_netlist(work_dir, 90)
    query = {"kind": "components", "path": str(path), "detail": "full"}
    api = SyncApi(state_no_sim)

    state_no_sim.config.default_budget = 500
    defaulted = api.inspect(queries=[copy.deepcopy(query)])
    state_no_sim.config.default_budget = 0
    disabled = api.inspect(queries=[copy.deepcopy(query)])

    assert _stable(defaulted) == _stable(disabled), "the default trimmed the automatic mode"

    # Same session, same query, MCP: there the default does engage, so
    # it is the interface and not the configuration that decides.
    wire_disabled = asyncio.run(_inspect(state_no_sim, [copy.deepcopy(query)]))
    state_no_sim.config.default_budget = 500
    wire = asyncio.run(_inspect(state_no_sim, [copy.deepcopy(query)]))
    assert _stable(wire) != _stable(wire_disabled), "the default did not engage on the wire"


def test_the_server_default_sends_no_caller_to_a_budget(
    state_no_sim: SessionState, work_dir: Path
):
    """A caller who set no budget has none to raise, and the API refuses the
    field outright. Checked on jobs(list), the collected surface that keeps the
    observations its pages carried: its trim only drops an empty 'analysis'
    block, which takes nothing a caller reads, so neither interface is told
    anything was reduced."""
    for index in range(6):
        job = _batch_with_runs(state_no_sim, 20)
        job.job_id = f"b_budget_{index}"
        state_no_sim.all_jobs[job.job_id] = job
    state_no_sim.config.default_budget = 100

    complete = SyncApi(state_no_sim).jobs(action="list")
    wire = asyncio.run(_jobs(state_no_sim, action="list"))

    for data in (wire, complete):
        assert _observation(data, "budget_truncated") is None
        assert not [o for o in data.get("observations", []) if "budget'" in o.get("detail", "")]


@pytest.mark.asyncio
class TestInspectBudget:
    async def test_a_met_budget_changes_nothing(self, state_no_sim: SessionState, work_dir: Path):
        path = _many_component_netlist(work_dir, 90)
        query = {"kind": "components", "path": str(path)}
        plain = await _inspect(state_no_sim, [query])
        met = await _inspect(state_no_sim, [query], budget=1_000_000)
        assert _stable(met) == _stable(plain)

    async def test_a_batch_shares_the_budget_instead_of_each_query_taking_it(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Each query's page is its own surface under the one shrunk limit, so
        a batch priced as one pool of rows gave every query the whole allowance
        and came back over a budget a smaller page per query would have met."""
        state_no_sim.config.default_budget = 0
        path = _many_component_netlist(work_dir, 90)
        batch = [{"kind": "components", "path": str(path)} for _ in range(3)]
        full = response_budget.estimate_tokens(await _inspect(state_no_sim, batch))

        # The floor: every list held at one row, which no target goes under.
        least = await _inspect(state_no_sim, batch, budget=response_budget.BUDGET_MIN_TOKENS)
        assert _observation(least, "budget_not_met") is not None
        # The floor is that reply without the words saying it is over its
        # target, which a reply that meets its target does not carry.
        floor = response_budget.estimate_tokens(
            {
                **least,
                "observations": [
                    o for o in least["observations"] if o.get("code") != "budget_not_met"
                ],
            }
        )
        for budget in range(full - 1, response_budget.BUDGET_MIN_TOKENS, -(full // 8)):
            data = await _inspect(state_no_sim, batch, budget=budget)
            if budget >= floor:
                assert response_budget.estimate_tokens(data) <= budget, budget
                assert _observation(data, "budget_not_met") is None, budget
            else:
                assert _observation(data, "budget_not_met") is not None, budget
            assert all(item["data"]["components"] for item in data["results"]), budget
            assert any("cut" in item for item in data["results"]), budget
        # Just under the whole reply, the three cut answers fit it together.
        data = await _inspect(state_no_sim, batch, budget=full - 1)
        assert _observation(data, "budget_not_met") is None

    async def test_shrunk_pages_reach_every_component(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        path = _many_component_netlist(work_dir, 250)
        plain = await _inspect(state_no_sim, [{"kind": "components", "path": str(path)}])
        expected = plain["results"][0]["data"]["components"]
        assert len(expected) == 250

        seen: list[Any] = []
        cursor: str | None = None
        data = await _inspect(
            state_no_sim,
            [{"kind": "components", "path": str(path)}],
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        item = data["results"][0]
        assert item["ok"] is True
        for _ in range(250):  # every page holds a row at least
            rows = item["data"]["components"]
            assert rows
            assert len(rows) < 250, "this budget is supposed to shrink the page"
            seen.extend(rows)
            cursor = item["cut"]["/data/components"].get("next")
            if cursor is None:
                break
            item = await read_page_entry(
                state_no_sim, cursor, budget=response_budget.BUDGET_MIN_TOKENS
            )
        assert cursor is None
        assert seen == expected

    async def test_a_failing_query_still_reports_its_error(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Per-item isolation is a fact channel: no budget hides why a query
        failed, and the batch outcome still says the batch was partial."""
        path = _many_component_netlist(work_dir, 90)
        data = await _inspect(
            state_no_sim,
            [
                {"kind": "components", "path": str(path)},
                {"kind": "components", "path": str(work_dir / "missing.cir")},
            ],
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        assert data["outcome"] == "partial"
        failed = data["results"][1]
        assert failed["ok"] is False
        assert failed["error"]["code"]
        assert failed["error"]["message"]
        assert "cut" in data["results"][0]
        # The cut is said on its entry; the hint stays the batch's own.
        assert data["hint"] == (
            "1 of 2 queries failed; see each result's 'error.code'. Other queries "
            "returned normally."
        )

    async def test_no_budget_in_a_sweep_lands_over_cap_without_saying_so(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Swept rather than spot-checked, because the failure was a band: the
        note this tool mirrors into 'hint' is written twice, and reserving room
        for one copy let responses across a whole stretch of budgets exceed the
        cap while flagged only as truncated. Over the cap is allowed — the fact
        floor is never cut to fit — but only when the response SAYS it is."""
        path = _many_component_netlist(work_dir, 90)
        query = {"kind": "components", "path": str(path), "detail": "full"}
        over_and_silent: list[tuple[int, int]] = []
        for budget in range(response_budget.BUDGET_MIN_TOKENS, 1400, 20):
            data = await _inspect(state_no_sim, [query], budget=budget)
            estimate = response_budget.estimate_tokens(data)
            if estimate > budget and _observation(data, "budget_not_met") is None:
                over_and_silent.append((budget, estimate))
        assert not over_and_silent, f"over cap, flagged only truncated: {over_and_silent}"

    async def test_a_tight_budget_cuts_the_rows_and_keeps_the_detail_asked_for(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A reply too long for its budget sends fewer rows, each as asked:
        detail='full' is never traded for the shorter list."""
        path = _many_component_netlist(work_dir, 90)
        data = await _inspect(
            state_no_sim,
            [{"kind": "components", "path": str(path), "detail": "full"}],
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        (item,) = data["results"]
        assert item["data"]["detail"] == "full"
        assert item["cut"]["/data/components"]["returned"] == len(item["data"]["components"]) < 90


# ---------------------------------------------------------------------------
# Rows keep their shape at every budget
# ---------------------------------------------------------------------------


def _columns_siblings(node: Any, path: str = "") -> list[str]:
    """Every ``*_columns`` key in a response, by path.

    A positional row rendering cannot exist without one: arrays of values are
    unreadable unless something names the positions. So an empty list here is
    the machine-checkable form of "these rows are still objects", wherever in
    the envelope they sit.
    """
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else key
            if key.endswith("_columns"):
                found.append(here)
            found.extend(_columns_siblings(value, here))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_columns_siblings(value, f"{path}[{index}]"))
    return found


def _assert_object_rows(rows: list[Any], within: set[str], *, where: str) -> None:
    """``rows`` are objects, keyed by names the untightened response also had."""
    assert rows, f"{where}: a budgeted page must still carry at least one row"
    for row in rows:
        assert isinstance(row, dict), f"{where}: row rendered positionally as {row!r}"
        assert set(row) <= within, f"{where}: row grew keys the plain response never had"


@pytest.mark.asyncio
class TestRowsKeepTheirShape:
    """A row is an object at every budget.

    Row surfaces were once re-rendered positionally under a tight budget — a
    column list plus arrays of values — so a row's shape depended on how tight
    the budget was. That made the caller branch on the shape of what came back,
    so it was removed before 0.6.0. A smaller response now comes from a smaller
    page, which pages on through the same cursors.
    """

    async def test_analysis_rows_stay_objects_at_every_budget(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """Swept rather than spot-checked: the floor cuts the page to a row or
        two, and it was the budgets ABOVE the floor that rendered a wide page
        positionally."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
        include = {"per_run": {"limit": 45}}
        plain = await _analysis(state_no_sim, raw, include=include)
        keys = set(plain["results"]["loop"]["per_run"]["items"][0])

        for budget in _budget_walk(response_budget.estimate_tokens(plain)):
            data = await _analysis(state_no_sim, raw, budget=budget, include=include)
            assert _columns_siblings(data) == [], f"budget={budget} renamed its rows"
            _assert_object_rows(
                data["results"]["loop"]["per_run"]["items"], keys, where=f"budget={budget}"
            )

    async def test_spec_rows_stay_objects_at_every_budget(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """The row surface beside per_run — a spec's failing cases — keeps its
        shape too, at every budget."""
        raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
        plain = await _spec_analysis(state_no_sim, raw)
        keys = set(plain["results"]["vout"]["spec"]["fail_cases"]["items"][0])

        for budget in _budget_walk(response_budget.estimate_tokens(plain)):
            data = await _spec_analysis(state_no_sim, raw, budget=budget)
            assert _columns_siblings(data) == [], f"budget={budget} renamed its rows"
            _assert_object_rows(
                data["results"]["vout"]["spec"]["fail_cases"]["items"],
                keys,
                where=f"fail_cases budget={budget}",
            )

    async def test_run_receipt_rows_stay_objects(self, state_no_sim: SessionState):
        job = make_experiment_job(state_no_sim, job_id="b_objects", count=80)
        state_no_sim.config.default_budget = 0
        plain = await _jobs(state_no_sim, action="status", job_id=job.job_id)
        data = await _jobs(
            state_no_sim,
            action="status",
            job_id=job.job_id,
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        assert data["runs"]["returned"] < 80, "this budget is supposed to cut the rows"
        assert _columns_siblings(data) == []
        _assert_object_rows(
            data["runs"]["items"], set(plain["runs"]["items"][0]), where="receipt runs"
        )

    async def test_jobs_run_page_rows_stay_objects(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = _batch_with_runs(state_no_sim, 60)
        plain = await _jobs(state_no_sim, action="runs", job_id=job.job_id)
        keys = set(plain["runs"]["items"][0])

        data = await _jobs(
            state_no_sim,
            action="runs",
            job_id=job.job_id,
            budget=response_budget.BUDGET_MIN_TOKENS,
        )
        assert _columns_siblings(data) == []
        _assert_object_rows(data["runs"]["items"], keys, where="jobs runs")

    async def test_inspect_rows_stay_objects(self, state_no_sim: SessionState, work_dir: Path):
        path = _many_component_netlist(work_dir, 250)
        query = {"kind": "components", "path": str(path)}
        plain = await _inspect(state_no_sim, [query])
        keys = set(plain["results"][0]["data"]["components"][0])

        data = await _inspect(state_no_sim, [query], budget=response_budget.BUDGET_MIN_TOKENS)
        assert _columns_siblings(data) == []
        _assert_object_rows(
            data["results"][0]["data"]["components"], keys, where="inspect components"
        )


async def test_a_budget_cuts_a_reference_lookup_and_says_how_to_read_on(
    state_no_sim: SessionState,
):
    """A tight budget sends fewer branches of a lookup, the closest first,
    and says how to read the rest; the match count still says how many there
    were."""
    query = {"kind": "reference", "query": "gain", "limit": 20}
    plain = await _inspect(state_no_sim, [query], budget=1_000_000)
    tight = await _inspect(state_no_sim, [query], budget=response_budget.BUDGET_MIN_TOKENS)

    full = plain["results"][0]["data"]
    cut = tight["results"][0]
    assert len(full["matches"]) > 1
    assert len(cut["data"]["matches"]) < len(full["matches"])
    # The number that matched is a fact and is not cut with the rows.
    assert cut["data"]["total_matches"] == full["total_matches"]
    # Best-first ordering survives the cut: what is left out is the tail.
    assert cut["data"]["matches"] == full["matches"][: len(cut["data"]["matches"])]
    assert cut["cut"]["/data/matches"]["next"] not in cut["data"]["hint"]
    assert cut["data"]["hint"].count(PAGE_CALL) == 1
