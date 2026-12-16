# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Players always choose legal moves; the gnubg bridge talks the right board format."""

import random

from bgpt.board import initial_board, read_board
from bgpt.gnubg_oracle import to_gnubg_board
from bgpt.players import HeuristicPlayer, RandomPlayer, distinct_plays, features

from conftest import needs_gnubg


def _walk_states(bg_game, n_games=3):
    """Yield (state, dice) at decision nodes of a few random games."""
    from bgpt.moves import outcome_to_dice
    rng = random.Random(0)
    for _ in range(n_games):
        s = bg_game.new_initial_state()
        dice = None
        while not s.is_terminal():
            if s.is_chance_node():
                o = rng.choice([a for a, _ in s.chance_outcomes()])
                dice = outcome_to_dice(o)
                s.apply_action(o)
            else:
                yield s, dice
                s.apply_action(rng.choice(s.legal_actions()))


def test_distinct_plays_are_distinct_and_complete(bg_game):
    for s, _ in _walk_states(bg_game):
        plays = distinct_plays(s, read_board(s))
        boards = [str(after) for _, _, after in plays]
        assert len(boards) == len(set(boards))
        # every legal action's result is one of the distinct plays
        results = set()
        for a in s.legal_actions():
            c = s.clone()
            c.apply_action(a)
            results.add(str(read_board(c)))
        assert results == set(boards)


def test_players_choose_legal_actions(bg_game):
    rng = random.Random(1)
    for player in (RandomPlayer(), RandomPlayer(mode="action"), HeuristicPlayer()):
        for s, dice in _walk_states(bg_game, n_games=2):
            assert player.choose(s, read_board(s), dice, rng) in s.legal_actions()


def test_heuristic_features_on_start():
    f = features(initial_board(), 0, bar_before_opp=0)
    assert f["made_point"] == 4 and f["home_point"] == 1 and f["borne_off"] == 0
    assert f["pips"] == 167 and f["back_checker"] == 2


def test_gnubg_board_layout_of_start():
    # gnubg's own description of the start: 5 on the 6, 3 on the 8, 5 on the 13, 2 on the 24
    start = [0, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0]
    for player in (0, 1):
        assert to_gnubg_board(initial_board(), player) == [start, start]


@needs_gnubg
def test_gnubg_opening_moves(gnubg_player):
    b = initial_board()
    assert gnubg_player.oracle.best_move(b, 0, (3, 1)) == [[8, 5], [6, 5]]
    assert gnubg_player.oracle.best_move(b, 1, (6, 6)) == [[24, 18], [24, 18], [13, 7], [13, 7]]
    probs = gnubg_player.oracle.evaluate(b, 0)
    assert len(probs) == 6 and 0.45 < probs[0] < 0.6  # P(win) from the start ~ 0.5


@needs_gnubg
def test_gnubg_games_need_no_fallback(gnubg_games, gnubg_player):
    assert gnubg_games and gnubg_player.mismatches == 0
