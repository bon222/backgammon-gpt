# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Held-out loss + legal-turn rate + engine agreement for checkpoints.

    uv run python scripts/eval_play.py --run runs/gnubg_seed0 \
        --data data/gnubg_s1_n300000 --ckpts final

Writes results/play/<run>__<ckpt>__<dataset>.json. See bgpt/play_eval.py
for what each number means.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bgpt.cache import load_cache  # noqa: E402
from bgpt.gnubg_oracle import GnubgOracle, find_gnubg  # noqa: E402
from bgpt.model import load_checkpoint  # noqa: E402
from bgpt.play_eval import (generate_turns, loss_by_kind, sample_turns, score_items,  # noqa: E402
                            summarise, unigram_baseline)
from bgpt.probe import load_games_by_index  # noqa: E402
from bgpt.train import pick_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="final")
    ap.add_argument("--games", type=int, default=400, help="test games to sample turns from")
    ap.add_argument("--turns-per-game", type=int, default=5)
    ap.add_argument("--loss-games", type=int, default=3000)
    ap.add_argument("--no-gnubg", action="store_true")
    ap.add_argument("--out", default=str(REPO / "results" / "play"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    data = load_cache(args.data, splits=("train", "test"))
    tr, te = data["train"], data["test"]
    n_test = len(te["offsets"]) - 1
    play_games = np.sort(np.random.default_rng(2).choice(n_test, min(args.games, n_test), replace=False))
    loss_games = list(np.random.default_rng(3).choice(n_test, min(args.loss_games, n_test), replace=False))
    records = load_games_by_index(args.data, te["game_index"][play_games])
    items = sample_turns(te, records, play_games, args.turns_per_game, seed=0)
    baseline = unigram_baseline(tr, te)
    oracle = None if args.no_gnubg or find_gnubg() is None else GnubgOracle(plies=0)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run, dataset = Path(args.run).name, Path(args.data).name
    for ck in args.ckpts.split(","):
        f = out_dir / f"{run}__{ck}__{dataset}.json"
        if f.exists() and not args.overwrite:
            print(f"skip {f.name} (exists; --overwrite to redo)", flush=True)
            continue
        model, meta = load_checkpoint(Path(args.run) / f"ckpt_{ck}.pt", device)
        t0 = time.time()
        loss = loss_by_kind(model, te, loss_games, device)
        prefixes = [it["prefix"] for it in items]
        greedy = summarise(score_items(items, generate_turns(model, prefixes, device), oracle))
        sampled = summarise(score_items(items, generate_turns(model, prefixes, device, greedy=False),
                                        None))
        result = {"run": run, "ckpt": ck, "dataset": dataset,
                  "tokens_seen": int(meta.get("tokens_seen", 0)),
                  "test_loss": loss, "unigram_baseline_loss": baseline,
                  "loss_games": len(loss_games), "play_turns": len(items),
                  "greedy": greedy, "sampled_t1": sampled,
                  "engine": "gnubg 0-ply" if oracle else None}
        f.write_text(json.dumps(result, indent=1))
        g = greedy
        print(f"{run} {ck} on {dataset}: loss {loss['all']:.4f} (unigram {baseline:.4f})  "
              f"legal {g['legal']:.3f}  sampled-legal {sampled['legal']:.3f}  "
              f"gnubg-agree {g.get('matches_gnubg', float('nan')):.3f}  "
              f"eq-loss {g.get('mean_equity_loss', float('nan')):.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
    if oracle:
        oracle.close()


if __name__ == "__main__":
    main()
