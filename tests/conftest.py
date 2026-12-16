# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Shared test fixtures: a small, fixed set of games generated in-process."""

import pyspiel
import pytest

from bgpt.generate import play_game
from bgpt.gnubg_oracle import find_gnubg
from bgpt.players import GnubgPlayer, HeuristicPlayer, RandomPlayer

GNUBG_AVAILABLE = find_gnubg() is not None
needs_gnubg = pytest.mark.skipif(not GNUBG_AVAILABLE, reason="gnubg not installed (docs/engine.md)")


@pytest.fixture(scope="session")
def bg_game():
    return pyspiel.load_game("backgammon")


def make_games(bg_game, player, regime, seeds):
    games = []
    for s in seeds:
        turns, winner = play_game(bg_game, (player, player), s)
        games.append({"game_id": f"test-{regime}-{s}", "index": s, "regime": regime,
                      "first_player": turns[0]["player"], "winner": winner, "turns": turns})
    return games


@pytest.fixture(scope="session")
def random_games(bg_game):
    return make_games(bg_game, RandomPlayer(), "random", range(40))


@pytest.fixture(scope="session")
def heuristic_games(bg_game):
    return make_games(bg_game, HeuristicPlayer(), "heuristic", range(20))


@pytest.fixture(scope="session")
def gnubg_player():
    if not GNUBG_AVAILABLE:
        pytest.skip("gnubg not installed")
    p = GnubgPlayer(plies=0)
    yield p
    p.close()


@pytest.fixture(scope="session")
def gnubg_games(bg_game, gnubg_player):
    return make_games(bg_game, gnubg_player, "gnubg", range(20))


@pytest.fixture(scope="session")
def all_games(random_games, heuristic_games, request):
    games = random_games + heuristic_games
    if GNUBG_AVAILABLE:
        games = games + request.getfixturevalue("gnubg_games")
    return games
