# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Constrained decoding: the model picks among the legal turns (bgpt/constrained.py).

    uv run python scripts/eval_constrained.py --run runs/gnubg_seed0 \
        --data data/gnubg_s1_n300000 --ckpts final

Uses the SAME sampled test turns as scripts/eval_play.py (same seeds), so
free-generation and constrained results are directly comparable.
Writes results/constrained/<run>__<ckpt>__<dataset>.json.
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
from bgpt.constrained import evaluate_item, summarise_constrained  # noqa: E402
from bgpt.gnubg_oracle import GnubgOracle  # noqa: E402
from bgpt.model import load_checkpoint  # noqa: E402
from bgpt.play_eval import sample_turns  # noqa: E402
from bgpt.probe import load_games_by_index  # noqa: E402
from bgpt.train import pick_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="final")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--turns-per-game", type=int, default=5)
    ap.add_argument("--out", default=str(REPO / "results" / "constrained"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    te = load_cache(args.data, splits=("test",))["test"]
    n_test = len(te["offsets"]) - 1
    games = np.sort(np.random.default_rng(2).choice(n_test, min(args.games, n_test), replace=False))  # as eval_play
    records = load_games_by_index(args.data, te["game_index"][games])
    items = sample_turns(te, records, games, args.turns_per_game, seed=0)
    oracle = GnubgOracle(plies=0)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run, dataset = Path(args.run).name, Path(args.data).name
    for ck in args.ckpts.split(","):
        f = out_dir / f"{run}__{ck}__{dataset}.json"
        if f.exists() and not args.overwrite:
            print(f"skip {f.name} (exists)", flush=True)
            continue
        model, meta = load_checkpoint(Path(args.run) / f"ckpt_{ck}.pt", device)
        t0 = time.time()
        rows = [evaluate_item(model, it, device, oracle) for it in items]
        s = summarise_constrained(rows)
        s["by_type"] = {t: summarise_constrained([r for r in rows if r["type"] == t])
                        for t in ("ordinary", "hit", "bearoff", "pass")
                        if any(r["type"] == t for r in rows)}
        result = {"run": run, "ckpt": ck, "dataset": dataset,
                  "tokens_seen": int(meta.get("tokens_seen", 0)), "engine": "gnubg 0-ply", **s}
        f.write_text(json.dumps(result, indent=1))
        print(f"{run} {ck} on {dataset}: {s['decisions']} decisions  "
              f"gnubg-agree {s.get('matches_gnubg', float('nan')):.3f} "
              f"(random {s.get('random_agreement', float('nan')):.3f})  "
              f"eq-loss {s.get('equity_loss', float('nan')):.4f} "
              f"(random {s.get('random_equity_loss', float('nan')):.4f})  "
              f"legal-mass {s['mean_legal_mass']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    oracle.close()


if __name__ == "__main__":
    main()
