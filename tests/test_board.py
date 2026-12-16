# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Board coordinate conversions (absolute <-> mine/theirs)."""

from bgpt.board import (BAR, BAR_POS, index_to_point, initial_board, pip_count, point_to_index,
                        signed_counts, to_relative)


def test_point_index_roundtrip():
    for player in (0, 1):
        for point in range(1, 25):
            assert index_to_point(player, point_to_index(player, point)) == point
        assert index_to_point(player, BAR_POS) == BAR
    # X's 24-point is OpenSpiel index 0, O's 24-point is index 23
    assert point_to_index(0, 24) == 0 and point_to_index(1, 24) == 23
    # X's 1-point and O's 24-point are the same physical point (index 23)
    assert point_to_index(0, 1) == point_to_index(1, 24) == 23


def test_relative_view_of_start_is_symmetric():
    b = initial_board()
    rx, ro = to_relative(b, 0), to_relative(b, 1)
    assert rx == ro  # the opening position looks the same to both players
    # my checkers: 2 on my 24, 5 on 13, 3 on 8, 5 on 6
    assert {p + 1: n for p, n in enumerate(rx["mine"]) if n} == {24: 2, 13: 5, 8: 3, 6: 5}
    # their checkers seen on MY points: their 24-point is my 1-point, etc.
    assert {p + 1: n for p, n in enumerate(rx["theirs"]) if n} == {1: 2, 12: 5, 17: 3, 19: 5}


def test_signed_counts():
    b = initial_board()
    absolute = signed_counts(b)
    assert absolute[0] == 2 and absolute[23] == -2  # X positive, O negative
    assert sum(absolute) == 0
    mine = signed_counts(b, perspective=1)
    assert mine[23] == 2 and mine[0] == -2  # O's own 24-point is positive for O


def test_pip_count_with_bar():
    b = initial_board()
    b["x"][0] -= 1  # move one of X's back checkers (24-point, 24 pips) to the bar
    b["bar"][0] += 1
    assert pip_count(b, 0) == 167 - 24 + 25
