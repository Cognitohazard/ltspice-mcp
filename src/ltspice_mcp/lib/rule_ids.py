"""Which rule an id names: the one answer for everything that takes one.

A finding names its rule by ``rule_id``, and the replies spell one rule in more
than one way: the lint of a run writes ``temp-as-param`` where
``verify_circuit`` writes ``temp_as_param``, and where another check of
``verify_circuit`` reports a lint rule's fact, it does so under an id of its
own (``lint_rules.REPORTED_ELSEWHERE_AS``). ``run_experiments``' ``suppress``,
the lint (``lint_rules.lint_deck``), a run's circuit checks
(``circuit_checks.run_checks``), ``verify_circuit`` and the reference
(``inspect`` with kind ``reference``) all ask :func:`rules_named`, so an id one
reply reports is an id every one of them takes, and no other text is one.

Nothing else reads a spelling back to its rule (``REPORTED_ELSEWHERE_AS`` and
``lint_rules.lint_rule_of`` are banned elsewhere in ``pyproject.toml``, and
``tests/test_rule_ids.py`` finds a module that rewrites an id's separators).
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping

from ltspice_mcp.lib.closest_name import did_you_mean
from ltspice_mcp.lib.lint_rules import (
    REPORTED_ELSEWHERE_AS,  # noqa: TID251 - the one reader of an id's spellings
    RULES_BY_ID,
    finding_rule_id,
)
from ltspice_mcp.lib.pointers import FAMILIES

#: The families of codes that are rules: what a finding can be suppressed by.
#: The others are errors, which no rule reports.
RULE_FAMILIES = ("lint rules", "sheet rules", "circuit checks", "verify_circuit rules")


@functools.cache
def _rules() -> Mapping[str, frozenset[str]]:
    """Each spelling a reply reports a rule by, mapped to the rules it names,
    each by its own id: that id, a lint rule's as ``verify_circuit`` writes it
    (``finding_rule_id``), and the id another check reports its fact under."""
    named: dict[str, set[str]] = {}
    for family in RULE_FAMILIES:
        for rule_id in FAMILIES[family]:
            named.setdefault(rule_id, set()).add(rule_id)
    for rule_id in RULES_BY_ID:
        named.setdefault(finding_rule_id(rule_id), set()).add(rule_id)
    for rule_id, elsewhere in REPORTED_ELSEWHERE_AS.items():
        named[elsewhere].add(rule_id)
    return {spelling: frozenset(rules) for spelling, rules in named.items()}


def rules_named(code: str) -> frozenset[str]:
    """The rules ``code`` names, each by its own id, in any spelling a reply
    reports a rule by; empty when it names none. More than one where two
    checks report one fact, each under its own rule."""
    return _rules().get(code, frozenset())


def rules_suppressed(codes: Iterable[str]) -> frozenset[str]:
    """Every rule the ids of a request's ``suppress`` name."""
    return frozenset(rule for code in codes for rule in rules_named(code))


def unknown_rule(code: str) -> str:
    """The refusal of an id that names no rule, with the closest one when one
    is close."""
    known = sorted(rule for rules in _rules().values() for rule in rules)
    return (
        f"{code!r} names no rule.{did_you_mean(code, known, fold=finding_rule_id)} "
        "An entry is the rule_id of a finding of a lint rule or a circuit check, as a "
        "run or verify_circuit reports it"
    )
