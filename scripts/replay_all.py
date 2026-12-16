# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: written after Aaron asked how we know the replay plays the same game as the original (16 Nov). Full record: AUTHORSHIP.md.
"""Replay EVERY game of the pilot datasets from its tokens and compare every board.

The test suite replays ~80 games. This script runs the same check on every
game of every dataset, for every tokenisation scheme:

    tokens -> decode -> replay in OpenSpiel -> boards and winner == saved?

It also answers "does replay pick the same OpenSpiel actions as the original
game?": at every decision node it asks `find_action_for_hops` (what replay
uses) for an action and compares it with the action the original game played.

    uv run python scripts/replay_all.py            # all datasets in data/
    uv run python scripts/replay_all.py data/random_s0_n5000
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import pyspiel

from bgpt.board import player_id
from bgpt.generate import load_games
from bgpt.moves import action_to_hops, dice_to_outcome, find_action_for_hops
from bgpt.replay import ReplayError, replay
from bgpt.tokenizers import SCHEMES, get_tokenizer

REPO = Path(__file__).resolve().parents[1]


def check_game(g):
    """Return (boards_match_per_scheme, decisions, same_action_decisions)."""
    saved = [t["board"] for t in g["turns"]]
    ok = {}
    for name in SCHEMES:
        tok = get_tokenizer(name)
        try:
            boards, winner = replay(tok.decode_ids(tok.encode_ids(g)))
            ok[name] = boards == saved and winner == g["winner"]
        except ReplayError:
            ok[name] = False

    # Action-level comparison: walk the ORIGINAL actions; at each decision node
    # ask what replay would have chosen for the remaining hops.
    state = pyspiel.load_game("backgammon").new_initial_state()
    decisions = same = 0
    for i, t in enumerate(g["turns"]):
        p = player_id(t["player"])
        state.apply_action(dice_to_outcome(t["dice"], opening_player=p if i == 0 else None))
        hops = [list(h) for h in t["hops"]]
        for a in t["actions"]:
            replay_choice, _ = find_action_for_hops(state, hops)
            decisions += 1
            same += replay_choice == a
            hops = hops[len(action_to_hops(state, a)):]
            state.apply_action(a)
    return g["game_id"], ok, decisions, same


def main():
    dirs = [Path(a) for a in sys.argv[1:]] or sorted((REPO / "data").glob("*_s*_n*"))
    for d in dirs:
        games = list(load_games(d))
        with Pool() as pool:
            results = pool.map(check_game, games, chunksize=50)
        turns = sum(len(g["turns"]) for g in games)
        print(f"{d.name}: {len(games)} games, {turns} turns")
        for name in SCHEMES:
            bad = [gid for gid, ok, _, _ in results if not ok[name]]
            print(f"  scheme {name:9s}: every board and winner identical in "
                  f"{len(games) - len(bad)}/{len(games)} games"
                  + (f"  FAILED: {bad[:5]}" if bad else ""))
        dec = sum(r[2] for r in results)
        same = sum(r[3] for r in results)
        print(f"  replay's action == original action at {same}/{dec} decision nodes")


if __name__ == "__main__":
    main()
