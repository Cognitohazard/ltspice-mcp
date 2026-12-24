"""The ngspice ngbehavior override.

It changes a process-wide spicelib class attribute
(``NGspiceSimulator._compatibility_mode``), which the suite's ``conftest`` puts
back after every test.
The sectioned-.lib failure it exists for is covered where the failure is
classified: ``tests/test_log_parser.py`` and ``tests/test_run_experiments.py``.
"""

from __future__ import annotations

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.simulator import (
    _SPICELIB_DEFAULT_NGBEHAVIOR,
    _apply_ngbehavior,
    current_ngbehavior,
)
from tests.test_parser_tree_teardown import _run as run_suite

pytest_plugins = ["pytester"]

INCLUDE_ERR = "Error: Could not find include file tt"


class TestApplyNgbehavior:
    def test_sets_class_attribute(self):
        _apply_ngbehavior(ServerConfig(ngbehavior="kia"))
        assert current_ngbehavior() == "kia"

    def test_lowercases_and_strips(self):
        _apply_ngbehavior(ServerConfig(ngbehavior="  HSA  "))
        assert current_ngbehavior() == "hsa"

    def test_default_is_kiltpsa(self):
        # Sanity: spicelib still ships the lt-containing default we guard against.
        assert _SPICELIB_DEFAULT_NGBEHAVIOR == "kiltpsa"

    @pytest.mark.parametrize("unset", [ServerConfig(ngbehavior=None), None])
    def test_unset_resets_to_default_after_override(self, unset):
        # The re-entrancy guard: a prior override must NOT leak into a later unset
        # config (or a None config). Unset RESETS to spicelib's captured default,
        # it is not a no-op.
        _apply_ngbehavior(ServerConfig(ngbehavior="hsa"))
        assert current_ngbehavior() == "hsa"
        _apply_ngbehavior(unset)
        assert current_ngbehavior() == _SPICELIB_DEFAULT_NGBEHAVIOR


_LEAVES_THE_MODE = """
import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import Api
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.simulator import current_ngbehavior, detect_simulators

# Not the mode spicelib ships, so putting that one back is not enough.
NGspiceSimulator.set_compatibility_mode("ps")


def detect_in_hsa(folder):
    detect_simulators(ServerConfig(working_dir=folder, allowed_paths=[folder], ngbehavior="hsa"))
    assert current_ngbehavior() == "hsa"


def found_unchanged():
    assert current_ngbehavior() == "ps"


@pytest.fixture(scope="module")
def module_in_hsa(tmp_path_factory):
    detect_in_hsa(tmp_path_factory.mktemp("module"))


@pytest.fixture
def raises_in_hsa(work_dir):
    detect_in_hsa(work_dir)
    raise RuntimeError("the fixture's own failure")


@pytest.fixture
def skips_in_hsa(work_dir):
    detect_in_hsa(work_dir)
    pytest.skip("after its setup set the mode")


# First, so the module's fixture is set up before any fixture of a test.
def test_uses_a_module_fixture(module_in_hsa):
    assert current_ngbehavior() == "hsa"


def test_after_the_module_fixture():
    found_unchanged()


def test_closes_a_session(work_dir):
    with Api(
        working_dir=work_dir,
        config_path=work_dir / "owned.toml",
        allowed_paths=[work_dir],
        enabled_simulators=["ngspice"],
        ngbehavior="hsa",
    ):
        assert current_ngbehavior() == "hsa"


def test_after_the_session():
    found_unchanged()


def test_patches_the_mode_after_detection(work_dir, monkeypatch):
    detect_in_hsa(work_dir)
    monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "kia")


def test_after_the_patch():
    found_unchanged()


def test_fails(work_dir):
    detect_in_hsa(work_dir)
    pytest.fail("the test's own failure")


def test_after_the_failure():
    found_unchanged()


def test_with_a_fixture_that_raises(raises_in_hsa):
    pass


def test_after_the_fixture_that_raised():
    found_unchanged()


def test_with_a_fixture_that_skips(skips_in_hsa):
    pass


def test_after_the_skip():
    found_unchanged()
"""


def test_the_mode_a_test_leaves_is_not_seen_by_the_next(pytester, monkeypatch):
    """Each test of the inner suite that leaves ``hsa`` is followed by one that
    reads the mode a session built without detection would run in."""
    monkeypatch.delenv("LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION", raising=False)
    result = run_suite(pytester, monkeypatch, _LEAVES_THE_MODE)
    # The failure, the error and the skip are the inner tests' own.
    result.assert_outcomes(passed=9, failed=1, errors=1, skipped=1)
