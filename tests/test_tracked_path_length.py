"""Every tracked path is short enough for the install from GitHub on Windows.

``uvx --from git+https://...``, which the README gives for the development
version, checks the whole repository out below uv's cache. Without
``core.longpaths``, which is off by default, git on Windows creates no file
whose full path reaches 260 characters and no folder whose path reaches 248.
One path past either limit fails the install.
"""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from tests import privacy_scan

#: The longest path git on Windows creates without ``core.longpaths``.
MAX_FILE = 259
MAX_FOLDER = 247
#: uv's checkout folder for the longest account name Windows takes (20
#: characters). The last part is the commit's short id: 7 or 8 digits now, and
#: git lengthens it as a repository grows.
CHECKOUT = "C:\\Users\\{}\\AppData\\Local\\uv\\cache\\git-v0\\checkouts\\{}\\{}\\".format(
    "u" * 20, "0" * 16, "0" * 10
)


@pytest.mark.usefixtures("git_checkout")
def test_every_tracked_path_fits_uvs_checkout_folder_on_windows():
    paths = [name.decode("utf-8") for name in privacy_scan.git("ls-files", "-z").split(b"\0")[:-1]]
    assert "pyproject.toml" in paths

    longest_file = MAX_FILE - len(CHECKOUT)
    longest_folder = MAX_FOLDER - len(CHECKOUT)
    too_long = [
        f"{len(path)}: {path}"
        for path in paths
        if len(path) > longest_file or len(str(PurePosixPath(path).parent)) > longest_folder
    ]

    assert not too_long, (
        f"a tracked file's path may have {longest_file} characters and its folder's "
        f"{longest_folder}, or the install from GitHub fails on Windows"
    )
