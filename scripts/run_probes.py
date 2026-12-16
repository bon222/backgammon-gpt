# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Fit linear board probes at every layer of one or more checkpoints.

    uv run python scripts/run_probes.py --run runs/random_seed0 \
        --data data/random_s1_n200000 --ckpts init,final

Writes results/probes/<run>__<ckpt>__<dataset>.json (one file per checkpoint).

* Probe TRAINING positions come from games in the model's train split;
  probe TEST positions come from held-out test games. The same games are
  used for every checkpoint, so all checkpoints are compared on equal terms.
* `init` = the model before training: the random-weight control.
  Layer 0 of any checkpoint = the embedding-only control.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bgpt.cache import load_cache  # noqa: E402
from bgpt.model import load_checkpoint  # noqa: E402
from bgpt.probe import (collect, load_games_by_index, majority_baselines,  # noqa: E402
                        probe_all_layers, train_position_keys)
from bgpt.train import pick_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="init,final", help="e.g. init,10pct,final")
    ap.add_argument("--train-games", type=int, default=2000)
    ap.add_argument("--test-games", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=1500, help="Adam steps per probe")
    ap.add_argument("--out", default=str(REPO / "results" / "probes"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--mlp", action="store_true", help="also fit the MLP backup probe (rel11)")
    ap.add_argument("--layers", default=None, help="e.g. 0,4,7 (default: all layers)")
    ap.add_argument("--anchor", default="eot", choices=("eot", "dice"),
                    help="read the board at the eot of turn t (proposal) or at turn t+1's dice")
    args = ap.parse_args()

    device = pick_device()
    data = load_cache(args.data, splits=("train", "test"))
    tr, te = data["train"], data["test"]
    tr_games = np.sort(np.random.default_rng(0).choice(len(tr["offsets"]) - 1, min(args.train_games, len(tr["offsets"]) - 1), replace=False))
    te_games = np.sort(np.random.default_rng(1).choice(len(te["offsets"]) - 1, min(args.test_games, len(te["offsets"]) - 1), replace=False))
    t0 = time.time()
    records = load_games_by_index(args.data, list(tr["game_index"][tr_games]) + list(te["game_index"][te_games]))
    print(f"loaded {len(records)} game records in {time.time() - t0:.0f}s", flush=True)
    # every position that occurs anywhere in the training games (decision 8.3)
    seen_keys = train_position_keys(args.data)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run, dataset = Path(args.run).name, Path(args.data).name
    for ck in args.ckpts.split(","):
        suffix = ("" if args.anchor == "eot" else f"__{args.anchor}") + ("__mlp" if args.mlp else "")
        f = out_dir / f"{run}__{ck}__{dataset}{suffix}.json"
        if f.exists() and not args.overwrite:
            print(f"skip {f.name} (exists; --overwrite to redo)", flush=True)
            continue
        path = Path(args.run) / f"ckpt_{ck}.pt"
        model, meta = load_checkpoint(path, device)
        t0 = time.time()
        train = collect(model, tr, tr_games, records, device, anchor=args.anchor)
        test = collect(model, te, te_games, records, device, anchor=args.anchor)
        test["seen"] = np.isin(test["key"], seen_keys)  # test position also occurs in training
        print(f"{run} {ck}: {len(train['type'])} train / {len(test['type'])} test positions "
              f"({time.time() - t0:.0f}s)", flush=True)
        chosen = [int(v) for v in args.layers.split(",")] if args.layers else None
        layers = probe_all_layers(train, test, device, layers=chosen, steps=args.steps, mlp=args.mlp)
        result = {
            "run": run, "ckpt": ck, "dataset": dataset, "anchor": args.anchor, "mlp": args.mlp,
            "tokens_seen": int(meta.get("tokens_seen", 0)),
            "train_games": args.train_games, "test_games": args.test_games,
            "train_positions": int(len(train["type"])), "test_positions": int(len(test["type"])),
            "test_seen_frac": float(test["seen"].mean()),
            "test_type_counts": {n: int((test["type"] == i).sum())
                                 for i, n in enumerate(("ordinary", "hit", "bearoff"))},
            "baselines": majority_baselines(train, test),
            "layers": layers,
        }
        f.write_text(json.dumps(result, indent=1))
        print(f"wrote {f}", flush=True)
        del train, test
        torch.mps.empty_cache() if device == "mps" else None


if __name__ == "__main__":
    main()
