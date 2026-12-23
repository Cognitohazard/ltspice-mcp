"""The vocabulary index behind ``inspect(kind="reference")``.

Three things have to hold. The index must cover everything the models declare
— every branch, and every tool's own arguments — because anything missing from
it is a capability a caller cannot find. Every entry must carry a readable one
line, because a name alone answers nothing. And search has to reach a recipe
both by its own name and by the plain words a person types instead — that last
one is what the whole lookup exists for.
"""

from __future__ import annotations

import pytest

from ltspice_mcp.lib import lint_rules, sheet_findings
from ltspice_mcp.lib.model_fields import literal_values, model_union
from ltspice_mcp.lib.recipes import DISCRIMINANTS
from ltspice_mcp.lib.signal_analysis import THD_HARMONICS_CAP
from ltspice_mcp.tools import reference_index
from ltspice_mcp.tools.reference_index import (
    build_index,
    search_branches,
    table_of_contents,
    validation_error_detail,
)
from tests.test_rule_remedies import DECK_CHECK_RULES


def _entries():
    return build_index()


def _named(tool: str, name: str) -> reference_index.BranchEntry:
    return next(e for e in _entries() if e.tool == tool and e.name == name)


def _names(tool: str) -> set[str]:
    return {entry.name for entry in _entries() if entry.tool == tool}


class TestIndexCompleteness:
    """Every discriminator literal the models declare has an entry.

    Derived from the live unions, not from a list kept alongside them: a recipe
    added to ``Recipe`` or an op added to ``SchematicOp`` fails here until it is
    in the index.
    """

    def test_every_recipe_metric_is_indexed(self):
        assert set(DISCRIMINANTS) <= _names("analyze_results")

    def test_every_schematic_op_is_indexed(self):
        from ltspice_mcp.lib.schematic_ops import SchematicOp

        declared = {
            values[0]
            for model in model_union(SchematicOp)
            if (values := literal_values(model, "op"))
        }
        assert declared <= _names("edit_schematic")

    def test_every_inspect_kind_is_indexed(self):
        from ltspice_mcp.tools.inspect_tools import SUPPORTED_KINDS

        assert set(SUPPORTED_KINDS) <= _names("inspect")

    def test_every_jobs_action_is_indexed(self):
        from ltspice_mcp.tools.jobs import JOBS_ACTIONS

        assert set(JOBS_ACTIONS) <= _names("jobs")

    def test_every_variation_kind_and_random_rule_is_indexed(self):
        from ltspice_mcp.lib.variations import RandomRule, Variation

        declared = {
            values[0]
            for union, tag in ((Variation, "kind"), (RandomRule, "rule"))
            for model in model_union(union)
            if (values := literal_values(model, tag))
        }
        assert declared <= _names("run_experiments")

    def test_every_verify_check_is_indexed(self):
        """The checks are a Literal on the ``checks`` argument, so they are read
        off the input model rather than off a union of branch models."""
        from typing import get_args

        from ltspice_mcp.tools.verify import VerifyCircuitInput

        annotation = VerifyCircuitInput.model_fields["checks"].annotation
        declared = {
            value
            for member in get_args(annotation)
            for item in get_args(member)
            for value in get_args(item)
            if isinstance(value, str)
        }
        assert declared, "the checks argument no longer declares its literals"
        assert declared <= _names("verify_circuit")

    def test_every_tool_indexes_its_own_arguments(self):
        """A tool's own arguments are vocabulary too.

        The branch families describe what goes *inside* a discriminated item,
        which left 'all_steps', 'budget' and 'expected_sha256' described
        nowhere a compact session can reach: the listing strips their prose and
        no branch carries them.
        """
        from ltspice_mcp.tools import get_tools

        _, dispatch = get_tools()
        expected = {name for name, tool in dispatch.items() if tool.input_model is not None}
        assert expected, "no registered tool declares an input model"
        indexed = {entry.name for entry in _entries() if entry.family == "argument" and entry.tool}
        assert indexed == expected
        for entry in _entries():
            if entry.family == "argument":
                assert entry.tool == entry.name, "an argument table is named for its tool"
                assert entry.fields, f"{entry.name} indexed no arguments"
                assert len(entry.fields) < reference_index._MAX_FIELDS, (
                    f"{entry.name}'s argument table hit the field cap, so the "
                    "tail of it is silently missing"
                )

    def test_the_index_has_no_branch_the_models_do_not_declare(self):
        """The reverse direction: nothing is indexed that cannot be called."""
        from ltspice_mcp.lib.schematic_ops import SchematicOp
        from ltspice_mcp.lib.variations import RandomRule, Variation
        from ltspice_mcp.tools import get_tools
        from ltspice_mcp.tools.inspect_tools import SUPPORTED_KINDS
        from ltspice_mcp.tools.jobs import JOBS_ACTIONS
        from ltspice_mcp.tools.verify import CHECK_ORDER

        _, dispatch = get_tools()
        declared = (
            {(name, name) for name, tool in dispatch.items() if tool.input_model is not None}
            | {("analyze_results", metric) for metric in DISCRIMINANTS}
            | {("inspect", kind) for kind in SUPPORTED_KINDS}
            | {("jobs", action) for action in JOBS_ACTIONS}
            | {("verify_circuit", check) for check in CHECK_ORDER}
            | {("run_experiments", rule.rule_id) for rule in lint_rules.RULES}
            | {("verify_circuit", rule_id) for rule_id in sheet_findings.RULES}
            | {("verify_circuit", rule_id) for rule_id in DECK_CHECK_RULES}
            | {
                ("edit_schematic", values[0])
                for model in model_union(SchematicOp)
                if (values := literal_values(model, "op"))
            }
            | {
                ("run_experiments", values[0])
                for union, tag in ((Variation, "kind"), (RandomRule, "rule"))
                for model in model_union(union)
                if (values := literal_values(model, tag))
            }
        )
        assert {(entry.tool, entry.name) for entry in _entries()} == declared


class TestEntryShape:
    def test_every_branch_carries_a_summary_and_a_call(self):
        unsummarized = [f"{e.tool}.{e.name}" for e in _entries() if not e.summary.strip()]
        assert not unsummarized, (
            f"branches with no one-line summary: {unsummarized} — give each model a "
            "docstring, or add one to reference_index._SUMMARIES"
        )
        # A rule is reported by a check, which names no rule: its call is
        # that check (``test_rule_remedies``).
        uncallable = [
            f"{e.tool}.{e.name}"
            for e in _entries()
            if e.family != reference_index.RULE_FAMILY and e.name not in e.call
        ]
        assert not uncallable, f"branches whose call does not name them: {uncallable}"

    def test_fields_carry_types_defaults_and_units(self):
        stability = _named("analyze_results", "stability")
        by_name = {field.name: field for field in stability.fields}
        assert "signal" in by_name and by_name["signal"].required
        assert by_name["signal"].type == "string"
        # Inherited reduction fields are part of what the branch takes.
        assert {"key", "reduce", "field", "spec.min", "spec.max"} <= set(by_name)
        assert by_name["reduce"].default == "empty"
        assert by_name["sources"].default == "null"
        # .step selection is one choice for the whole call, so it is on
        # analyze_results itself and not restated on every recipe branch.
        assert {"step", "all_steps"}.isdisjoint(by_name)
        # The discriminator is not an argument the caller chooses twice.
        assert "metric" not in by_name

    def test_a_field_entry_carries_the_whole_description(self):
        """The lookup is the only channel this prose has on the compact
        listing, so a first-sentence cut leaves the rest reaching nobody.

        'applies_to' is the case that showed it: the sentence saying it is not
        a device filter is the second one, and losing it is how a caller sends
        device references to a circuit-id argument.
        """
        from ltspice_mcp.lib.model_fields import describe_field
        from ltspice_mcp.lib.variations import AssignVariation

        assign = _named("run_experiments", "assign")
        indexed = {field.name: field.description for field in assign.fields}
        for name, field in AssignVariation.model_fields.items():
            declared = " ".join(describe_field(field).split())
            if declared and name in indexed:
                assert indexed[name] == declared, name
        assert "not a device filter" in indexed["applies_to"].lower()

    def test_bounds_are_read_off_the_model(self):
        native = _named("run_experiments", "pdk_native")
        seed = next(field for field in native.fields if field.name == "seed")
        assert ">= 0" in seed.type and f"<= {2**63 - 1}" in seed.type

    def test_a_cap_that_holds_is_not_advertised_as_a_bound(self):
        """A value above the harmonics cap is summed to the cap, not refused, so
        the index states no upper bound for it; the description names the cap."""
        thd = _named("analyze_results", "thd")
        harmonics = next(field for field in thd.fields if field.name == "harmonics")
        assert ">= 1" in harmonics.type and "<=" not in harmonics.type
        assert f"held to {THD_HARMONICS_CAP}" in harmonics.description

    def test_a_check_with_no_model_still_names_its_argument(self):
        compare = _named("verify_circuit", "compare")
        names = {field.name for field in compare.fields}
        assert "compare.reference" in names
        assert not _named("verify_circuit", "syntax").fields

    def test_serialization_carries_the_whole_entry(self):
        """What one match on the wire holds. The contents listing builds its own
        two-key rows instead, so there is no half-serialized form."""
        entry = _named("jobs", "wait").as_dict()
        assert set(entry) == {"tool", "family", "name", "summary", "call", "fields"}


class TestTableOfContents:
    def test_groups_every_branch_by_tool_and_family(self):
        toc = table_of_contents()
        assert [group["tool"] for group in toc][:2] == ["run_experiments", "run_experiments"]
        listed = sum(len(group["branches"]) for group in toc)
        # Every entry but the rules, which a query finds by their id.
        rules = [e for e in _entries() if e.family == reference_index.RULE_FAMILY]
        assert len(rules) == (
            len(lint_rules.RULES) + len(sheet_findings.RULES) + len(DECK_CHECK_RULES)
        )
        assert listed == len(_entries()) - len(rules)
        assert reference_index.RULE_FAMILY not in {group["family"] for group in toc}
        for group in toc:
            for branch in group["branches"]:
                assert set(branch) == {"name", "summary"}
                assert branch["summary"]


#: What a person types when they want each recipe, written as the question
#: rather than as the discriminant. Search has to reach the recipe from here —
#: this is the whole reason the lookup exists, and a ranking change that broke
#: it would otherwise pass every other test in the suite.
RECIPE_SEARCH_PHRASES: dict[str, str] = {
    "summary": "what is in this run",
    "measurements": "read the .meas results",
    "value": "differential voltage at one point",
    "signal_stats": "output ripple rms",
    "edges": "rise time",
    "timing": "propagation delay",
    "periodic": "duty cycle",
    "transient_response": "overshoot and settling time",
    "thd": "distortion",
    "tone": "amplitude and phase at one frequency",
    "time_steps": "which run collapsed its time step",
    "bode_filter": "cutoff frequency",
    "bode_point": "gain at a frequency",
    "bode_crossing": "0 db crossing",
    "bode_slope": "roll off db per decade",
    "stability": "phase margin",
    "ac_structure": "poles and zeros",
    "resonance": "q factor",
    "return_loss": "vswr",
    "noise_integral": "integrated noise",
    "operating_point": "bias point gm",
    "waveform": "export the samples to csv",
    "plot": "chart the waveform",
}


class TestSearch:
    @pytest.mark.parametrize("metric", DISCRIMINANTS)
    def test_a_recipe_is_found_by_its_own_name(self, metric: str):
        hits, total = search_branches(metric, limit=5)
        assert total >= 1
        assert hits[0].name == metric and hits[0].tool == "analyze_results", (
            f"searching {metric!r} ranked {hits[0].tool}.{hits[0].name} first"
        )

    def test_the_phrase_table_covers_every_recipe(self):
        assert set(RECIPE_SEARCH_PHRASES) == set(DISCRIMINANTS)

    @pytest.mark.parametrize(("metric", "phrase"), sorted(RECIPE_SEARCH_PHRASES.items()))
    def test_a_recipe_is_found_by_the_words_a_person_types(self, metric: str, phrase: str):
        hits, _ = search_branches(phrase, limit=5)
        found = [hit for hit in hits if hit.tool == "analyze_results" and hit.name == metric]
        assert found, f"{phrase!r} did not reach the {metric} recipe; it returned " + ", ".join(
            f"{hit.tool}.{hit.name}" for hit in hits
        )

    @pytest.mark.parametrize("phrase", ["percentile", "99th percentile", "robust peak to peak"])
    def test_a_robust_spread_reaches_signal_stats(self, phrase: str):
        hits, _ = search_branches(phrase, limit=5)
        assert (hits[0].tool, hits[0].name) == ("analyze_results", "signal_stats"), (
            f"{phrase!r} ranked {hits[0].tool}.{hits[0].name} first"
        )

    def test_ranking_prefers_the_name_over_a_field_or_prose_hit(self):
        hits, _ = search_branches("waveform", limit=5)
        assert hits[0].name == "waveform"

    def test_ties_break_on_advertised_order(self):
        """Hits that score alike come back in index order, so a page boundary
        falls in the same place however the matches were collected. 'signal'
        is a field on most recipes: a long run of equal scores whose index
        order is not alphabetical."""
        query = "signal"
        hits, total = search_branches(query, limit=10_000)
        assert len(hits) == total
        index = build_index()
        position = {(entry.tool, entry.name): at for at, entry in enumerate(index)}
        stacks = dict(zip(index, reference_index._haystacks(), strict=True))
        phrase, tokens = reference_index._normalize(query), reference_index._tokens(query)
        keys = [
            (-reference_index._score(stacks[hit], phrase, tokens), position[(hit.tool, hit.name)])
            for hit in hits
        ]
        assert len({score for score, _ in keys}) < len(keys), "the query produced no tie"
        assert keys == sorted(keys)

    def test_limit_bounds_the_hits_but_not_the_count(self):
        hits, total = search_branches("signal", limit=2)
        assert len(hits) == 2
        assert total > 2

    def test_a_query_that_matches_nothing_returns_nothing(self):
        hits, total = search_branches("xyzzy quuxbar", limit=5)
        assert hits == [] and total == 0

    def test_a_tool_level_argument_is_reachable_by_its_own_name(self):
        """The branch families cover what goes inside a discriminated item.

        A tool's own arguments sat on neither channel a compact session has:
        the listing strips their prose, and no branch declares them. Searching
        for one now lands on its tool's argument table.
        """
        for argument, tool in (
            ("all_steps", "analyze_results"),
            ("expected_sha256", "edit_schematic"),
            ("allow_live_includes", "run_experiments"),
            ("export_to", "verify_circuit"),
        ):
            hits, _ = search_branches(argument, limit=5)
            found = next(
                (hit for hit in hits if hit.tool == tool and hit.family == "argument"), None
            )
            assert found is not None, f"{argument!r} returned " + ", ".join(
                f"{hit.tool}.{hit.name}" for hit in hits
            )
            assert argument in {field.name for field in found.fields}

    def test_other_tools_are_reachable_too(self):
        for phrase, expected in (
            ("connect two pins with a wire", ("edit_schematic", "wire_pins")),
            ("monte carlo", ("run_experiments", "random")),
            ("cancel a run", ("jobs", "cancel")),
            ("trace a net", ("inspect", "net")),
            ("pelgrom mismatch", ("run_experiments", "mismatch")),
            ("check my allowed paths", ("inspect", "capabilities")),
            ("which config file", ("inspect", "capabilities")),
        ):
            hits, _ = search_branches(phrase, limit=5)
            assert expected in [(hit.tool, hit.name) for hit in hits], (
                f"{phrase!r} returned " + ", ".join(f"{h.tool}.{h.name}" for h in hits)
            )


class TestErrorReference:
    """A validation error that names a branch carries that branch's field table,
    so the caller corrects the call from the error instead of looking it up."""

    def test_a_branch_error_carries_that_branchs_field_table(self):
        from pydantic import ValidationError

        from ltspice_mcp.lib.recipes import validate_recipe

        with pytest.raises(ValidationError) as excinfo:
            validate_recipe(
                {"key": "s", "metric": "stability", "signal": "V(out)", "spec": {"min": 45}}
            )
        text = validation_error_detail("analyze_results", excinfo.value)
        assert "set 'field'" in text
        assert "Reference for stability:" in text
        assert "field (" in text

    def test_an_error_naming_no_branch_adds_no_reference(self):
        from pydantic import ValidationError

        from ltspice_mcp.tools.schematic_edit import EditSchematicInput

        with pytest.raises(ValidationError) as excinfo:
            EditSchematicInput.model_validate({})
        assert "Reference for" not in validation_error_detail("edit_schematic", excinfo.value)


class TestRandomRuleFieldsSayWhatTheyMean:
    """A random rule's ``tolerance`` is a 3-sigma bound for a normal draw. The
    only statement of that used to be a design document: an agent asked for
    a Monte Carlo at 'tolerance = 3 sigma' read the installed package's source
    to find out. The convention belongs on the field every listing carries."""

    def test_tolerance_scale_and_distribution_carry_the_convention(self):
        from ltspice_mcp.lib.variations import RandomRuleBase

        fields = RandomRuleBase.model_fields
        assert "3-sigma" in (fields["tolerance"].description or "")
        assert "fraction of the nominal" in (fields["scale"].description or "")
        assert "3 sigma" in (fields["distribution"].description or "")


class TestWholeWordSearch:
    """A query word matches a whole word of an entry, with or without one
    final "s", or a declared synonym; it never matches inside another word.
    An argument whose whole name the query says ranks its tool's argument
    entry."""

    @staticmethod
    def _ranked(query: str, limit: int = 3) -> list[tuple[str, str]]:
        hits, _ = search_branches(query, limit=limit)
        return [(hit.tool, hit.name) for hit in hits]

    def test_a_word_does_not_match_inside_another_word(self):
        # "age" is inside "average", "voltage" and "page", and is no word of any entry.
        hits, total = search_branches("age", limit=5)
        assert (hits, total) == ([], 0)

    def test_a_word_matches_its_plural_and_its_singular(self):
        singular, one = search_branches("step", limit=10_000)
        plural, other = search_branches("steps", limit=10_000)
        assert one == other
        assert {(hit.tool, hit.name) for hit in singular} == {
            (hit.tool, hit.name) for hit in plural
        }
        assert ("analyze_results", "time_steps") in self._ranked("step", 5)

    def test_average_reaches_signal_stats_first(self):
        assert self._ranked("average", 1) == [("analyze_results", "signal_stats")]
        assert ("analyze_results", "signal_stats") in self._ranked("average of a waveform")

    def test_an_argument_named_in_the_query_ranks_its_tool(self):
        assert self._ranked("group by step", 2) == [
            ("analyze_results", "analyze_results"),
            ("run_experiments", "run_experiments"),
        ]
