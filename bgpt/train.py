# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: equal token budget per run, 2 seeds per dataset, and the 90M -> 270M training length (Aaron's decisions). Full record: AUTHORSHIP.md.
"""Train the GPT on one dataset (next-token prediction with a loss mask).

    uv run python -m bgpt.train --data data/random_s1_n200000 --seed 0 \
        --tokens 50e6 --out runs/random_seed0

The recipe (proposal §4, decisions in docs/decisions_needed.md):
  * AdamW, weight decay 0.1 on matrices, betas (0.9, 0.95)
  * learning rate: linear WARMUP, then COSINE decay down to 10% of the peak
  * gradient clipping at norm 1.0 (stops one bad batch from blowing up the weights)
  * loss = cross-entropy on move / player / eot / pass / <eos> tokens only;
    dice and result tokens are masked (they are unpredictable or trivial)
  * every run gets the SAME budget of training tokens (decision 6), so random
    and engine data are compared fairly even though random games are longer

The schedule is written in terms of TOKENS SEEN, not steps, because batches
hold a varying number of real tokens (games have different lengths).

Outputs in --out:
  config.json        everything needed to reproduce the run
  metrics.jsonl      one line per log/eval point (train loss, val loss, lr, speed)
  ckpt_init.pt       the weights BEFORE training = the random-weight control
  ckpt_XXpct.pt      snapshots part-way through (for "probe accuracy vs training")
  ckpt_final.pt      the trained model
"""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .cache import load_cache
from .model import GPT, GPTConfig, configure_optimizer, save_checkpoint
from .tokenizers import get_tokenizer

REPO = Path(__file__).resolve().parent.parent


def pick_device():
    """Use the Apple GPU (MPS) if present, else CUDA, else the CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ batching
def make_batches(offsets, rng, max_batch_tokens, group=4096):
    """One epoch of batches (lists of game numbers), with LENGTH BUCKETING.

    Every batch is padded to its longest game. If short and long games were
    mixed at random, most of each batch would be padding. So: shuffle the
    games, cut them into groups of `group`, sort each group by length, and
    fill batches greedily until (games x longest length) would exceed
    `max_batch_tokens`. Finally shuffle the batch order, so the model does
    not see all-short then all-long batches.
    """
    lengths = np.diff(offsets)
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), group):
        chunk = order[start:start + group]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        current, longest = [], 0
        for g in chunk:
            new_longest = max(longest, lengths[g])
            if current and (len(current) + 1) * new_longest > max_batch_tokens:
                batches.append(current)
                current, new_longest = [], lengths[g]
            current.append(g)
            longest = new_longest
        if current:
            batches.append(current)
    rng.shuffle(batches)
    return batches


def collate(split, games, device):
    """Stack the chosen games into padded tensors and shift by one.

    x = tokens 0..L-2 (what the model reads)
    y = tokens 1..L-1 (what it must predict at each position)
    m = loss mask for y (False on dice, result and padding)
    """
    ids, mask, off = split["ids"], split["mask"], split["offsets"]
    lengths = [off[g + 1] - off[g] for g in games]
    L = max(lengths)
    tok = np.zeros((len(games), L), dtype=np.int64)  # 0 = <pad>
    msk = np.zeros((len(games), L), dtype=bool)
    for row, g in enumerate(games):
        n = lengths[row]
        tok[row, :n] = ids[off[g]:off[g + 1]]
        msk[row, :n] = mask[off[g]:off[g + 1]]
    tok = torch.from_numpy(tok).to(device)
    msk = torch.from_numpy(msk).to(device)
    real_tokens = int(sum(lengths)) - len(games)  # input tokens that are not padding
    return tok[:, :-1], tok[:, 1:], msk[:, 1:], real_tokens


# ------------------------------------------------------------------ schedule
def learning_rate(frac, peak, warmup_frac=0.02, final_frac=0.1):
    """frac = share of the token budget used so far (0..1)."""
    if frac < warmup_frac:
        return peak * frac / warmup_frac  # linear warm-up from 0
    progress = min(1.0, (frac - warmup_frac) / (1 - warmup_frac))
    floor = peak * final_frac
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def sorted_batches(offsets, games, max_batch_tokens):
    """Batches for EVALUATION: sort the games by length (so each batch needs
    little padding) and fill each batch up to max_batch_tokens padded tokens.
    No shuffling, so results are deterministic."""
    order = sorted(games, key=lambda g: offsets[g + 1] - offsets[g])
    batches, batch, longest = [], [], 0
    for g in order:
        n = offsets[g + 1] - offsets[g]
        if batch and (len(batch) + 1) * max(longest, n) > max_batch_tokens:
            batches.append(batch)
            batch, longest = [], 0
        batch.append(g)
        longest = max(longest, n)
    if batch:
        batches.append(batch)
    return batches


@torch.no_grad()
def evaluate(model, split, games, device, max_batch_tokens):
    """Mean masked cross-entropy over the given games (no gradient)."""
    model.eval()
    total, count = 0.0, 0
    for b in sorted_batches(split["offsets"], games, max_batch_tokens):
        x, y, m, _ = collate(split, b, device)
        _, loss, _ = model(x, y, m)
        k = int(m.sum())
        total += loss.item() * k
        count += k
    model.train()
    return total / count


def git_commit():
    """The repo's current git commit (saved in each run's config), or None."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


# ------------------------------------------------------------------ main loop
def train(args):
    """Train one model and write its run folder: config, init/snapshot/final checkpoints,
    metrics.jsonl and summary.json."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = load_cache(args.data, splits=("train", "val"))
    train_split, val_split = data["train"], data["val"]
    vocab_size = get_tokenizer("hop").vocab_size
    cfg = GPTConfig(vocab_size=vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, d_model=args.d_model)
    model = GPT(cfg).to(device)
    opt = configure_optimizer(model, args.lr, args.weight_decay)

    # A fixed slice of the validation games, so every eval point is comparable.
    n_val = len(val_split["offsets"]) - 1
    val_games = list(np.random.default_rng(0).choice(n_val, min(args.val_games, n_val),
                                                     replace=False))

    config = {"args": vars(args), "model": cfg.to_dict(), "params": model.num_params(),
              "device": device, "torch": torch.__version__, "git_commit": git_commit(),
              "data_stats": data["stats"]}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    save_checkpoint(out / "ckpt_init.pt", model, {"tokens_seen": 0, "seed": args.seed})
    print(f"device={device} params={model.num_params():,} budget={args.tokens:,.0f} tokens")

    log = open(out / "metrics.jsonl", "w")
    budget = int(args.tokens)
    snapshots = sorted(float(p) for p in args.snapshots.split(",") if p)
    seen, step, epoch = 0, 0, 0
    t0 = time.time()
    last_log_t, last_log_seen = t0, 0
    next_eval = 0
    running = []
    batches = []
    while seen < budget:
        if not batches:  # start a new epoch
            batches = make_batches(train_split["offsets"], rng, args.batch_tokens)
            epoch += 1
        x, y, m, real = collate(train_split, batches.pop(), device)

        lr = learning_rate(seen / budget, args.lr, args.warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        _, loss, _ = model(x, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()

        seen += real
        step += 1
        running.append(loss.item())

        # snapshots part-way through training
        while snapshots and seen >= snapshots[0] * budget:
            pct = int(round(snapshots.pop(0) * 100))
            save_checkpoint(out / f"ckpt_{pct:02d}pct.pt", model,
                            {"tokens_seen": seen, "step": step, "seed": args.seed})

        if seen >= next_eval or seen >= budget:
            now = time.time()
            val = evaluate(model, val_split, val_games, device, args.batch_tokens)
            rec = {"step": step, "epoch": epoch, "tokens": seen, "lr": lr,
                   "train_loss": float(np.mean(running)), "val_loss": val,
                   "grad_norm": float(grad_norm),
                   "tokens_per_s": (seen - last_log_seen) / max(now - last_log_t, 1e-9),
                   "elapsed_s": now - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"step {step:6d}  tokens {seen / 1e6:7.2f}M  lr {lr:.2e}  "
                  f"train {rec['train_loss']:.4f}  val {val:.4f}  "
                  f"{rec['tokens_per_s'] / 1e3:.1f}k tok/s  {(now - t0) / 60:.1f} min", flush=True)
            running = []
            last_log_t, last_log_seen = time.time(), seen
            next_eval += budget // args.evals

    save_checkpoint(out / "ckpt_final.pt", model,
                    {"tokens_seen": seen, "step": step, "seed": args.seed})
    summary = {"tokens_seen": seen, "steps": step, "epochs": epoch,
               "minutes": (time.time() - t0) / 60}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("done", summary)


def bench(args):
    """Measure training speed (tokens/s) and memory on this machine."""
    device = pick_device()
    torch.manual_seed(0)
    data = load_cache(args.data, splits=("train",))
    split = data["train"]
    cfg = GPTConfig(vocab_size=get_tokenizer("hop").vocab_size, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head, d_model=args.d_model)
    model = GPT(cfg).to(device)
    opt = configure_optimizer(model, args.lr, args.weight_decay)
    batches = make_batches(split["offsets"], np.random.default_rng(0), args.batch_tokens)
    # include the longest batch, to check memory in the worst case
    lengths = np.diff(split["offsets"])
    longest = max(batches, key=lambda b: max(lengths[g] for g in b))
    plan = [longest] + batches[:args.bench_steps]
    seen, t_start = 0, None
    for i, b in enumerate(plan):
        if i == 3:  # skip warm-up steps
            if device == "mps":
                torch.mps.synchronize()
            t_start, seen = time.time(), 0
        x, y, m, real = collate(split, b, device)
        _, loss, _ = model(x, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        seen += real
    if device == "mps":
        torch.mps.synchronize()
    dt = time.time() - t_start
    mem = torch.mps.driver_allocated_memory() / 2**30 if device == "mps" else float("nan")
    print(json.dumps({"device": device, "params": model.num_params(),
                      "batch_tokens": args.batch_tokens, "steps_timed": len(plan) - 3,
                      "tokens_per_s": seen / dt, "loss": loss.item(),
                      "driver_memory_gb": round(mem, 2)}))


def main(argv=None):
    """Command line for train()."""
    ap = argparse.ArgumentParser(description="Train the backgammon GPT.")
    ap.add_argument("--data", required=True, help="dataset folder with a hop cache")
    ap.add_argument("--out", help="run folder, e.g. runs/random_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=float, default=50e6, help="training budget (real tokens)")
    ap.add_argument("--batch-tokens", type=int, default=24576,
                    help="max padded tokens per batch (games x longest game)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.02, help="warm-up share of the budget")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--block-size", type=int, default=1536)
    ap.add_argument("--n-layer", type=int, default=8)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--val-games", type=int, default=1000)
    ap.add_argument("--evals", type=int, default=50, help="number of val evaluations")
    ap.add_argument("--snapshots", default="0.1,0.25,0.5", help="budget shares to checkpoint at")
    ap.add_argument("--bench", action="store_true", help="only measure speed and memory")
    ap.add_argument("--bench-steps", type=int, default=20)
    args = ap.parse_args(argv)
    if args.bench:
        bench(args)
    else:
        assert args.out, "--out is required for training"
        train(args)


if __name__ == "__main__":
    main()
