# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-10, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""The best test loss any model could reach on random-legal games (added 2026-12-10).

Why: random moves can't be predicted, so the random-data model's 0.77 nats
can't be compared with the engine-data model's 0.29 without knowing the floor.

How: the random player picks uniformly among the DISTINCT legal plays at each
decision node (a double is two nodes, the second chosen after the first), and
each play is written in one fixed hop order (the smallest OpenSpiel id). Every
other graded token is fixed by the game so far, except who starts (the first
player token, 50/50). So a perfect model's loss on one game is exactly

    ln 2  +  sum over decision nodes of ln(number of distinct plays),

and the floor in nats per graded token is that total over the same games the
loss was measured on, divided by their graded tokens. gnubg 0-ply is
deterministic, so on engine games only the ln 2 per game remains.

    uv run python scripts/loss_floor.py                 (writes results/floor/)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyspiel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bgpt.board import player_id, read_board  # noqa: E402
from bgpt.cache import load_cache  # noqa: E402
from bgpt.moves import action_to_hops, apply_hop, dice_to_outcome  # noqa: E402
from bgpt.players import distinct_plays  # noqa: E402
from bgpt.probe import load_games_by_index  # noqa: E402
from bgpt.tokenizers import get_tokenizer, token_kind  # noqa: E402

TOK = get_tokenizer("hop")


def game_choice_entropy(record, max_turns=500):
    """(sum of ln(#distinct plays) over the game's decision nodes, #nodes)."""
    game = pyspiel.load_game("backgammon", {"max_player_turns": max_turns})
    state = game.new_initial_state()
    total, nodes = 0.0, 0
    for t, turn in enumerate(record["turns"]):
        p = player_id(turn["player"])
        state.apply_action(dice_to_outcome(turn["dice"], opening_player=p if t == 0 else None))
        board = read_board(state)
        for a in turn["actions"]:
            n = len(distinct_plays(state, board))
            total += math.log(n)
            nodes += 1
            for hop in action_to_hops(state, a):
                apply_hop(board, p, hop)
            state.apply_action(a)
    return total, nodes


def graded_tokens_by_kind(split, g):
    """Graded (loss-bearing) target tokens of test game g, counted by kind."""
    lo, hi = split["offsets"][g], split["offsets"][g + 1]
    ids, mask = split["ids"][lo:hi], split["mask"][lo:hi]
    out = {}
    for i, m in zip(ids, mask):
        if m:
            k = token_kind(TOK.id_to_token[int(i)])
            out[k] = out.get(k, 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/random_s1_n200000")
    ap.add_argument("--loss-games", type=int, default=3000, help="as in eval_play.py")
    ap.add_argument("--out", default="results/floor")
    ap.add_argument("--policy", choices=("auto", "random", "deterministic"), default="auto",
                    help="auto: deterministic for gnubg data (0-ply has no randomness), else random")
    args = ap.parse_args()
    policy = args.policy
    if policy == "auto":
        policy = "deterministic" if "gnubg" in Path(args.data).name else "random"

    te = load_cache(REPO / args.data, splits=("test",))["test"]
    n_test = len(te["offsets"]) - 1
    # exactly the games eval_play.py measured the test loss on
    games = list(np.random.default_rng(3).choice(n_test, min(args.loss_games, n_test), replace=False))
    records = load_games_by_index(REPO / args.data, te["game_index"][games])

    nats, nodes, kinds = 0.0, 0, {}
    for g in games:
        h, n = (game_choice_entropy(records[int(te["game_index"][g])]) if policy == "random"
                else (0.0, 0))
        nats += h + math.log(2)
        nodes += n
        for k, c in graded_tokens_by_kind(te, g).items():
            kinds[k] = kinds.get(k, 0) + c
    graded = sum(kinds.values())
    res = {"dataset": Path(args.data).name, "policy": policy, "games": len(games), "decision_nodes": nodes,
           "graded_tokens": graded, "graded_by_kind": kinds,
           "floor_nats_per_graded_token": nats / graded,
           "floor_nats_per_move_token": (nats - len(games) * math.log(2)) / kinds.get("move", 1),
           "mean_ln_choices_per_node": (nats - len(games) * math.log(2)) / max(nodes, 1),
           "ln2_only_floor": len(games) * math.log(2) / graded}
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{res['dataset']}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
