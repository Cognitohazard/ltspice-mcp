"""The suite's check of the shared parser tree after each test runs once the
test's patches are undone, whatever order the test's fixtures were set up in.

Each case runs a small suite in its own interpreter with the suite's own
``conftest`` and a plugin, given with ``-p``, whose autouse fixture requests
``monkeypatch``. A plugin's fixtures are set up before the conftest's, so
there the test's ``monkeypatch`` is set up before the conftest's fixtures and
undone after their teardown, as with ``scripts/nonwsl_plugin.py``.

Run as a fixture, the check would there read the tree through the test's
patches: a patched ``open`` fails it, a stand-in close is judged as the
tree's own, and a patched ``PROCESS_LIMITS`` makes it take a tree under other
limits for the production one and leave that tree open.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import LIVENESS_S

# The inner run starts an interpreter that imports the server and the suite's
# conftest and starts parser trees, which takes far longer than one wait on a
# loaded runner.
_INNER_RUN_TIMEOUT_S = 10 * LIVENESS_S

pytest_plugins = ["pytester"]

ROOT = Path(__file__).resolve().parents[1]

_CONFTEST = """
pytest_plugins = ["tests.conftest"]
"""

_EARLY_PLUGIN = """
import pytest


@pytest.fixture(autouse=True)
def _requests_monkeypatch_first(monkeypatch):
    monkeypatch.setenv("INNER_EARLY_PLUGIN", "1")
"""


def _run(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tests: str):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(early=_EARLY_PLUGIN, test_inner=tests)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    # A failure of the inner suite is this test's to report: keep it out of
    # the annotations a CI run draws for failing tests.
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return pytester.runpytest_subprocess(
        "-p", "early", "-p", "no:cacheprovider", "-p", "no:randomly", timeout=_INNER_RUN_TIMEOUT_S
    )


_FILESYSTEM_FORBIDDEN = """
import builtins
import io
import os

import pytest

from ltspice_mcp.lib import parser_process, parser_service, services
from tests.test_parser_service import source, write_raw

KEPT = []


def test_reads_then_forbids_the_filesystem(state_no_sim, work_dir, monkeypatch):
    selected = source(write_raw(work_dir / "kept.raw"), state_no_sim)
    services.load_raw_sync(selected, state_no_sim)
    tree = parser_process.shared_parser(parser_service.PROCESS_LIMITS)._tree
    assert tree is not None
    KEPT.append(tree)

    def forbidden(*args, **kwargs):
        pytest.fail("filesystem access under the test's patch")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    monkeypatch.setattr(os, "open", forbidden)
    # The check reads the filesystem only on Linux; it asks every tree
    # whether it is contained on every platform.
    monkeypatch.setattr(parser_process.ParserTree, "contained", forbidden)


def test_the_kept_tree_was_checked_and_closes_confirmed():
    warm = parser_process.shared_parser(parser_service.PROCESS_LIMITS)
    assert warm._tree is KEPT[0]
    assert KEPT[0].contained()
    assert warm.close()
    assert KEPT[0].process.poll() is not None
"""


def test_the_tree_check_does_not_run_under_a_tests_filesystem_patch(pytester, monkeypatch):
    result = _run(pytester, monkeypatch, _FILESYSTEM_FORBIDDEN)
    result.assert_outcomes(passed=2)


_STAND_IN_CLOSE = """
import pytest

from ltspice_mcp.lib import parser_process, parser_service, services
from tests.test_parser_service import lose_cleanup_receipts, source, write_raw


def test_a_close_reported_unconfirmed_by_a_stand_in(state_no_sim, work_dir, monkeypatch):
    closed = lose_cleanup_receipts(monkeypatch)
    with pytest.raises(parser_service.ParserCleanupError):
        services.load_raw_sync(source(write_raw(work_dir / "lost.raw"), state_no_sim), state_no_sim)
    assert len(closed) == 1


def test_the_next_test_reads_through_a_clean_shared_parser(state_no_sim, work_dir):
    warm = parser_process.shared_parser(parser_service.PROCESS_LIMITS)
    assert warm._unconfirmed is False
    services.load_raw_sync(source(write_raw(work_dir / "next.raw"), state_no_sim), state_no_sim)
    assert warm._tree is not None and warm._tree.contained()
"""


def test_the_tree_check_is_not_judged_by_a_tests_stand_in_close(pytester, monkeypatch):
    result = _run(pytester, monkeypatch, _STAND_IN_CLOSE)
    result.assert_outcomes(passed=2)


_LEFT_TREE = """
from dataclasses import replace

from ltspice_mcp.lib import parser_process, parser_service, services
from tests.test_parser_service import source, write_raw

PRODUCTION = parser_service.PROCESS_LIMITS
OTHER = replace(PRODUCTION, cleanup_grace_s=PRODUCTION.cleanup_grace_s + 1)


def test_leaves_a_tree_under_other_limits(state_no_sim, work_dir, monkeypatch):
    monkeypatch.setattr(parser_service, "PROCESS_LIMITS", OTHER)
    services.load_raw_sync(source(write_raw(work_dir / "other.raw"), state_no_sim), state_no_sim)
    assert parser_process._SHARED[OTHER]._tree is not None


def test_the_next_test_finds_that_tree_closed():
    assert OTHER not in parser_process._SHARED
    production = parser_process._SHARED.get(PRODUCTION)
    kept = production._tree if production is not None else None
    assert [tree for tree in parser_process._LIVE_TREES if tree is not kept] == []
"""


def test_the_tree_check_still_fails_a_test_that_left_a_tree(pytester, monkeypatch):
    result = _run(pytester, monkeypatch, _LEFT_TREE)
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(
        [
            "*ERROR at teardown of test_leaves_a_tree_under_other_limits*",
            "E * Failed: the test left 1 parser tree* besides the shared one running",
        ]
    )
