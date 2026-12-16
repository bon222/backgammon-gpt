# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Facts about OpenSpiel's backgammon that the rest of the code relies on.

Each test pins down something written in docs/openspiel_notes.md, so if a
future OpenSpiel version changes behaviour, these fail first.
"""

import pyspiel

from bgpt.board import initial_board, pip_count, read_board
from bgpt.moves import CHANCE_OUTCOME_DICE, PASS_ACTION, action_to_hops, outcome_to_dice
from bgpt.players import RandomPlayer, distinct_plays


def test_chance_table_matches_openspiel(bg_game):
    # Opening roll: 30 outcomes (no doubles), each 1/30, parity = who starts.
    s = bg_game.new_initial_state()
    outcomes = s.chance_outcomes()
    assert len(outcomes) == 30
    assert all(abs(p - 1 / 30) < 1e-12 for _, p in outcomes)
    for a, _ in outcomes:
        text = s.action_to_string(pyspiel.PlayerId.CHANCE, a)
        d = CHANCE_OUTCOME_DICE[a]
        assert text.endswith(f"(roll: {d[0]}{d[1]})")
        assert ("X starts" in text) == (a % 2 == 0)
    # Normal roll: 36 outcomes, each 1/36.
    s.apply_action(0)
    s.apply_action(s.legal_actions()[0])
    assert s.is_chance_node()
    outcomes = s.chance_outcomes()
    assert len(outcomes) == 36
    for a, p in outcomes:
        assert abs(p - 1 / 36) < 1e-12
        d = CHANCE_OUTCOME_DICE[a]
        assert s.action_to_string(pyspiel.PlayerId.CHANCE, a).endswith(f"(roll: {d[0]}{d[1]})")


def test_opening_roll_decides_starter(bg_game):
    for outcome, starter in [(0, 0), (1, 1), (28, 0), (29, 1)]:
        s = bg_game.new_initial_state()
        s.apply_action(outcome)
        assert s.current_player() == starter


def test_initial_board(bg_game):
    s = bg_game.new_initial_state()
    assert read_board(s) == initial_board()
    assert pip_count(initial_board(), 0) == pip_count(initial_board(), 1) == 167


def test_action_encoding_high_die_first(bg_game):
    s = bg_game.new_initial_state()
    s.apply_action(2)  # X starts with (1, 3)
    assert outcome_to_dice(2) == (3, 1)
    for a in s.legal_actions():
        cms = s.spiel_move_to_checker_moves(0, a)
        assert len(cms) == 2
        # ids below 676 use the high die (3) first, the rest the low die (1) first
        assert cms[0].num == (3 if a < 676 else 1)


def test_duplicate_action_ids_exist(bg_game):
    """Several action ids can produce the same position (why distinct_plays exists)."""
    s = bg_game.new_initial_state()
    s.apply_action(2)  # X to play 31
    plays = distinct_plays(s, read_board(s))
    assert len(s.legal_actions()) > len(plays)
    assert "8/5 6/5" in {" ".join(f"{f}/{t}" for f, t in hops) for _, hops, _ in plays}


def test_double_gives_two_decision_nodes(random_games):
    """A double with 4 playable hops is stored as 2 OpenSpiel actions."""
    found = False
    for g in random_games:
        for t in g["turns"]:
            if t["dice"][0] == t["dice"][1] and len(t["hops"]) == 4:
                assert len(t["actions"]) == 2
                found = True
            elif t["dice"][0] != t["dice"][1]:
                assert len(t["actions"]) == 1
    assert found


def test_pass_is_action_1351(random_games, bg_game):
    """When no move is possible the only legal action is (pass, pass) = 1351."""
    passes = [t for g in random_games for t in g["turns"] if not t["hops"]]
    assert passes, "expected at least one forced pass in the random sample"
    assert all(t["actions"][0] == PASS_ACTION for t in passes)


def test_hops_have_valid_geometry(all_games):
    """from - to is a die value, except bear-offs (to = 0) which may overshoot."""
    for g in all_games:
        for t in g["turns"]:
            for (frm, to) in t["hops"]:
                assert 1 <= frm <= 25 and 0 <= to <= 24
                if to > 0:
                    assert (frm - to) in t["dice"]
                else:
                    assert frm <= 6 and frm <= max(t["dice"])


def test_random_player_is_reproducible(bg_game):
    import random
    s = bg_game.new_initial_state()
    s.apply_action(5)  # O starts with 4-1
    p = RandomPlayer()
    a1 = p.choose(s, read_board(s), (4, 1), random.Random("x"))
    a2 = p.choose(s, read_board(s), (4, 1), random.Random("x"))
    assert a1 == a2 and a1 in s.legal_actions()
    assert action_to_hops(s, a1)
