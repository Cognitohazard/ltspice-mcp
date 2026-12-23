"""The page shape of a list a reply carries whole: its items and their counts,
and no cursor, since the page call reads on from a reply's cut."""

from ltspice_mcp.lib.pagination import page_of, unpaged


def test_page_of_reports_a_window_a_caller_already_cut():
    data = page_of(["d", "e"], total=10)
    assert data == {"items": ["d", "e"], "total": 10, "returned": 2}


def test_unpaged_carries_everything():
    assert unpaged([1, 2, 3]) == {"items": [1, 2, 3], "total": 3, "returned": 3}
