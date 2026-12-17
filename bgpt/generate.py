# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: the two data regimes (random-legal vs gnubg) and per-game seeds from Aaron's proposal and brief. Full record: AUTHORSHIP.md.
"""Generate backgammon transcripts with OpenSpiel.

    uv run python -m bgpt.generate --regime random --games 5000 --seed 0

writes data/<regime>_s<seed>_n<games>/
    games.jsonl.gz   one JSON record per game (format below)
    manifest.json    regime, seed, counts, git hash, settings, timestamp, timing
    splits.json      game-level train/val/test split (see bgpt/splits.py)
and copies the manifest to manifests/ (data/ is git-ignored, manifests/ is not).

One game record:
{
  "game_id": "random_s0_n5000-000017",  "index": 17,
  "regime": "random",
  "first_player": "o",
  "winner": "x" | "o" | null,           # null only if OpenSpiel's turn cap hit
  "turns": [                             # one entry per dice roll
    {"player": "o", "dice": [6, 4],      # high die first
     "hops": [[24, 18], [13, 9]],        # mover-relative [from, to]; 25=bar, 0=off
     "hits": [false, false],             # did each hop hit a blot? (metadata only)
     "actions": [610],                   # the OpenSpiel action id(s) played
     "board": {"x": [...24], "o": [...24], "bar": [x, o], "off": [x, o]}},
    ...                                  # "board" = exact board AFTER this turn
  ]
}
A turn with no hops is a pass (no legal move). See docs/WALKTHROUGH.md.
"""

import argparse
import datetime
import gzip
import json
import multiprocessing as mp
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyspiel

from .board import PLAYERS, check_board, player_name, read_board
from .moves import action_to_hops, apply_hop, outcome_to_dice
from .players import GnubgPlayer, HeuristicPlayer, RandomPlayer
from .splits import make_splits

REPO = Path(__file__).resolve().parent.parent
REGIMES = ("random", "heuristic", "gnubg")
# OpenSpiel ends a game as "no result" after this many turns (its default).
DEFAULT_MAX_TURNS = 500


def make_player(regime, gnubg_plies=0):
    """Return the player that makes every move for a data regime (random, heuristic or gnubg)."""
    if regime == "random":
        return RandomPlayer(mode="play")
    if regime == "heuristic":
        return HeuristicPlayer()
    if regime == "gnubg":
        return GnubgPlayer(plies=gnubg_plies)
    raise ValueError(regime)


def play_game(game, players, seed):
    """Play one complete game and return (turns, winner, stats).

    `players` = (player for X, player for O). Two separate random streams are
    derived from `seed`: one for the dice, one for the players' choices, so
    changing a player never changes the dice sequence of game `seed`.
    """
    dice_rng = random.Random(f"{seed}:dice")
    policy_rng = random.Random(f"{seed}:policy")
    state = game.new_initial_state()
    turns = []
    while not state.is_terminal():
        # 1) Chance node: roll the dice (the very first roll also picks who starts).
        assert state.is_chance_node()
        outcomes = [a for a, _ in state.chance_outcomes()]  # 30 at the start, else 36
        outcome = dice_rng.choice(outcomes)
        dice = outcome_to_dice(outcome)
        state.apply_action(outcome)

        # 2) One turn: 1 decision node, or 2 if the roll is a double.
        player = state.current_player()
        board = read_board(state)
        turn = {"player": player_name(player), "dice": list(dice),
                "hops": [], "hits": [], "actions": []}
        while not state.is_terminal() and state.current_player() == player:
            action = players[player].choose(state, board, dice, policy_rng)
            for hop in action_to_hops(state, action):
                turn["hops"].append(hop)
                turn["hits"].append(apply_hop(board, player, hop))  # updates `board`
            turn["actions"].append(action)
            state.apply_action(action)

        # 3) Save the exact board after the turn, cross-checked: our pure-Python
        #    bookkeeping must agree with OpenSpiel's own state.
        exact = read_board(state)
        if exact != board:
            raise AssertionError(f"python board != OpenSpiel board after turn {len(turns)}")
        check_board(exact)
        turn["board"] = exact
        turns.append(turn)

    returns = state.returns()
    winner = "x" if returns[0] > 0 else "o" if returns[1] > 0 else None
    return turns, winner


# ---------------------------------------------------------------- workers
_WORKER = {}


def _init_worker(regime, gnubg_plies, max_turns):
    _WORKER["game"] = pyspiel.load_game("backgammon", {"max_player_turns": max_turns})
    p = make_player(regime, gnubg_plies)
    _WORKER["players"] = (p, p)  # the same policy plays both sides
    _WORKER["player"] = p


def _play_one(job):
    """Play game `index`; return (record, number of gnubg fallbacks in it)."""
    name, regime, index, game_seed = job
    before = getattr(_WORKER["player"], "mismatches", 0)
    turns, winner = play_game(_WORKER["game"], _WORKER["players"], game_seed)
    fallbacks = getattr(_WORKER["player"], "mismatches", 0) - before
    return {
        "game_id": f"{name}-{index:06d}",
        "index": index,
        "seed": game_seed,
        "regime": regime,
        "first_player": turns[0]["player"],
        "winner": winner,
        "turns": turns,
    }, fallbacks


def game_seed(dataset_seed, index):
    """Per-game seed. Game i of a dataset is reproducible on its own."""
    return dataset_seed * 1_000_000 + index


# ---------------------------------------------------------------- main
def git_info():
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def generate(regime, num_games, seed, out_root=REPO / "data", workers=None,
             gnubg_plies=0, max_turns=DEFAULT_MAX_TURNS, split_fracs=(0.90, 0.05, 0.05),
             name=None):
    """Play num_games games in parallel and save games.jsonl.gz, splits.json and manifest.json
    (see the module docstring)."""
    name = name or f"{regime}_s{seed}_n{num_games}"
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, min(8, mp.cpu_count() - 1))
    jobs = [(name, regime, i, game_seed(seed, i)) for i in range(num_games)]

    t0 = time.time()
    stats = {"total_turns": 0, "no_result_games": 0, "engine_fallbacks": 0}
    with mp.get_context("spawn").Pool(workers, _init_worker, (regime, gnubg_plies, max_turns)) as pool, \
            gzip.open(out / "games.jsonl.gz", "wt", encoding="utf-8") as f:
        # imap keeps the input order, so the file is identical for any `workers`.
        for k, (rec, fallbacks) in enumerate(pool.imap(_play_one, jobs, chunksize=8)):
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            stats["total_turns"] += len(rec["turns"])
            stats["no_result_games"] += rec["winner"] is None
            stats["engine_fallbacks"] += fallbacks
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{num_games} games, {time.time() - t0:.0f}s", flush=True)
    elapsed = time.time() - t0

    splits = make_splits(num_games, seed, split_fracs)
    (out / "splits.json").write_text(json.dumps(splits) + "\n")

    manifest = {
        "dataset": name,
        "regime": regime,
        "seed": seed,
        "num_games": num_games,
        "game_seed_rule": "game i uses seed = dataset_seed * 1_000_000 + i; "
                          "dice rng = Random(f'{seed}:dice'), policy rng = Random(f'{seed}:policy')",
        "players": {"x": regime, "o": regime},
        "settings": {
            "openspiel_game": "backgammon",
            "openspiel_params": {"max_player_turns": max_turns, "scoring_type": "winloss_scoring",
                                 "hyper_backgammon": False},
            "random_mode": "play" if regime == "random" else None,
            "gnubg_plies": gnubg_plies if regime == "gnubg" else None,
            "cube": "none (cubeless)",
        },
        "split": {"fractions": list(split_fracs), "seed": seed,
                  "counts": {k: len(v) for k, v in splits.items()}},
        "stats": stats,  # engine_fallbacks = gnubg plays we could not map to OpenSpiel
        "timing": {"seconds": round(elapsed, 2), "workers": workers,
                   "games_per_second": round(num_games / elapsed, 2),
                   "machine": platform.machine(), "platform": platform.platform()},
        "versions": {"python": sys.version.split()[0], "open_spiel": _version("open_spiel")},
        "git": git_info(),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "files": ["games.jsonl.gz", "splits.json", "manifest.json"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Keep a committed copy of the manifest for datasets in the repo's data/
    # folder (data/ itself is git-ignored). Test runs elsewhere are not copied.
    if Path(out_root).resolve() == (REPO / "data").resolve():
        mdir = REPO / "manifests"
        mdir.mkdir(exist_ok=True)
        shutil.copy(out / "manifest.json", mdir / f"{name}.json")
    print(f"wrote {out}  ({num_games} games, {elapsed:.1f}s, {num_games / elapsed:.1f} games/s)")
    return out


def _version(pkg):
    from importlib.metadata import version
    try:
        return version(pkg)
    except Exception:
        return None


def load_games(dataset_dir):
    """Yield the game records of a dataset one at a time."""
    with gzip.open(Path(dataset_dir) / "games.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main(argv=None):
    """Command line for generate()."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regime", choices=REGIMES, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--gnubg-plies", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--out", default=str(REPO / "data"))
    a = ap.parse_args(argv)
    generate(a.regime, a.games, a.seed, a.out, a.workers, a.gnubg_plies, a.max_turns)


if __name__ == "__main__":
    main()
