# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-08, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Causal interventions on the probed board (bgpt/intervene.py).

    uv run python scripts/eval_intervene.py --run runs/gnubg_seed0 \
        --data data/gnubg_s1_n300000

1. Fit one rel11 probe per layer at the decision point ("dice" anchor), on
   the same 2000 training games as scripts/run_probes.py. The probes are
   cached in <run>/probes_dice_rel11_<ckpt>.pt.
2. Take the same test turns as scripts/eval_play.py (400 games x 5 turns;
   the first turn of a game is skipped, since it has no previous turn).
3. For each experiment (remove / add / block), mode (single / onward),
   start layer and kind (probe edit / random edit of the same size), run the
   model with the edit and record P(first hop from / to the edited point).

Writes results/intervene/<run>__<ckpt>__<dataset>.json.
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
from bgpt.intervene import (EXPERIMENTS, KINDS, MODES, anchor_probs, batches_by_length,  # noqa: E402
                            fit_probes, metric, mover_board, pad, probe_logits,
                            run_experiment, select)
from bgpt.model import load_checkpoint  # noqa: E402
from bgpt.play_eval import sample_turns  # noqa: E402
from bgpt.probe import bootstrap_ci, collect, load_games_by_index, to_classes  # noqa: E402
from bgpt.train import pick_device  # noqa: E402


SPAN_ANCHORS = ("eot", "player", "die1", "dice")  # the 4 tokens of a span-4 edit, oldest first


def get_probes(args, model, device, layers, anchor="dice"):
    path = Path(args.run) / f"probes_{anchor}_rel11_{args.ckpt}.pt"
    if path.exists():
        saved = torch.load(path, map_location=device)
        if all(layer in saved for layer in layers):
            return saved
    tr = load_cache(args.data, splits=("train",))["train"]
    games = np.sort(np.random.default_rng(0).choice(len(tr["offsets"]) - 1, min(args.train_games, len(tr["offsets"]) - 1), replace=False))
    records = load_games_by_index(args.data, tr["game_index"][games])
    t0 = time.time()
    d = collect(model, tr, games, records, device, anchor=anchor)
    print(f"collected {len(d['rel11'])} training positions ({time.time() - t0:.0f}s)", flush=True)
    probes = fit_probes(d["acts"], d["rel11"], layers, device)
    torch.save(probes, path)
    return probes


def summary(values, games):
    """Mean with a game-level bootstrap 95% CI."""
    lo, hi = bootstrap_ci(values, np.ones_like(values), games)
    return {"mean": float(values.mean()), "ci": [float(lo), float(hi)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--train-games", type=int, default=2000)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--turns-per-game", type=int, default=5)
    ap.add_argument("--layers", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--modes", default="single,onward")
    ap.add_argument("--scales", default="1,2", help="edit size as a multiple of the minimal probe edit")
    ap.add_argument("--out", default=str(REPO / "results" / "intervene"))
    ap.add_argument("--max-batch-tokens", type=int, default=65536)
    ap.add_argument("--span", type=int, choices=(1, 4), default=1,
                    help="tokens edited: 1 = the decision token; 4 = eot..low die, each with its own probes")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    run, dataset = Path(args.run).name, Path(args.data).name
    out = Path(args.out) / f"{run}__{args.ckpt}__{dataset}{'__span4' if args.span > 1 else ''}.json"
    if out.exists() and not args.overwrite:
        print(f"skip {out.name} (exists)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    layers = [int(v) for v in args.layers.split(",")]
    modes = args.modes.split(",")
    scales = [float(v) for v in args.scales.split(",")]
    assert all(m in MODES for m in modes), modes
    model, meta = load_checkpoint(Path(args.run) / f"ckpt_{args.ckpt}.pt", device)
    probes = get_probes(args, model, device, layers)
    edit_probes = probes if args.span == 1 else [get_probes(args, model, device, layers, a)
                                                 for a in SPAN_ANCHORS]

    # the test turns of scripts/eval_play.py
    te = load_cache(args.data, splits=("test",))["test"]
    games = np.sort(np.random.default_rng(2).choice(len(te["offsets"]) - 1, min(args.games, len(te["offsets"]) - 1), replace=False))
    records = load_games_by_index(args.data, te["game_index"][games])
    items = [it for it in sample_turns(te, records, games, args.turns_per_game, seed=0) if it["turn"] > 0]
    prefixes = [it["prefix"] for it in items]

    # clean pass: the model's own first-hop distribution, and how well each
    # layer's probe reads these very positions
    clean = np.zeros((len(items), model.cfg.vocab_size), dtype=np.float32)
    correct = {layer: 0 for layer in layers}
    truth = to_classes(np.stack([mover_board(it) for it in items]))
    for idx in batches_by_length(prefixes):
        x, last = pad(prefixes, idx, device)
        seen = {}
        clean[idx] = anchor_probs(model, x, last,
                                  lambda layer, a: seen.__setitem__(layer, a.float())).cpu().numpy()
        for layer in layers:
            pred = probe_logits(probes[layer], seen[layer]).argmax(-1).cpu().numpy()
            correct[layer] += int((pred == truth[idx]).sum())
    probe_acc = {layer: correct[layer] / truth.size for layer in layers}
    print(f"{run}: {len(items)} decision points; probe accuracy on them "
          + " ".join(f"L{k}:{v:.3f}" for k, v in probe_acc.items()), flush=True)

    result = {"run": run, "ckpt": args.ckpt, "dataset": dataset,
              "tokens_seen": int(meta.get("tokens_seen", 0)), "items": len(items), "span": args.span,
              "probe_acc_on_items": probe_acc, "experiments": {}}
    rng = np.random.default_rng(0)
    for exp in EXPERIMENTS:
        chosen = [(i, select(exp, items[i], clean[i], rng)) for i in range(len(items))]
        chosen = [(i, p) for i, p in chosen if p is not None]
        sub = [i for i, _ in chosen]
        points = [p for _, p in chosen]
        g = np.array([items[i]["game"] for i in sub])
        base = metric(exp, clean[sub], points)
        top_before = clean[sub].argmax(1)
        res = {"n": len(sub), "clean": summary(base, g), "configs": []}
        t0 = time.time()
        for scale in scales:
            for mode in modes:
                if mode == "single" and scale != 1:
                    continue  # the dose check is for the main (onward) mode only
                for layer in layers:
                    if mode == "onward" and layer == layers[-1] and "single" in modes:
                        continue  # identical to single at the last layer
                    for kind in KINDS:
                        probs, diag = run_experiment(model, edit_probes, [prefixes[i] for i in sub], points,
                                                     exp, layer, mode, kind, device, scale=scale,
                                                     max_batch_tokens=args.max_batch_tokens, span=args.span)
                        m = metric(exp, probs, points)
                        res["configs"].append({
                            "scale": scale, "mode": mode, "layer": layer, "kind": kind,
                            "metric": summary(m, g), "change": summary(m - base, g),
                            "top_hop_changed": float((probs.argmax(1) != top_before).mean()),
                            **{k: float(v.mean()) for k, v in diag.items()},
                        })
                    c = {r["kind"]: r for r in res["configs"][-2:]}
                    print(f"  {exp:6s} x{scale:g} {mode:6s} L{layer}: P {res['clean']['mean']:.3f} -> "
                          f"probe {c['probe']['metric']['mean']:.3f} / random {c['random']['metric']['mean']:.3f}"
                          f"  (reads target {c['probe']['reads_target']:.2f} / {c['random']['reads_target']:.2f}, "
                          f"others changed {c['probe']['others_changed']:.3f}, "
                          f"|d|/|a| {c['probe']['rel_norm']:.2f})", flush=True)
        print(f"  {exp}: n={len(sub)} ({time.time() - t0:.0f}s)", flush=True)
        result["experiments"][exp] = res
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
