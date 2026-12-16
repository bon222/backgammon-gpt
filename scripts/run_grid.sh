#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: the 2x2 grid (data type x seed) from Aaron's proposal. Full record: AUTHORSHIP.md.
# The core 2x2 grid: {random, gnubg} data x {seed 0, seed 1}, same model and
# the same token budget for every run (decision 6). ~45 min per run on an M5 Pro.
#   bash scripts/run_grid.sh            (logs to runs/grid.log)
set -euo pipefail
cd "$(dirname "$0")/.."
TOKENS=${TOKENS:-90e6}   # just under the gnubg train split (92M), so no run repeats data
for seed in 0 1; do
  for regime in random gnubg; do
    case $regime in
      random) data=data/random_s1_n200000 ;;
      gnubg)  data=data/gnubg_s1_n300000 ;;
    esac
    out=runs/${regime}_seed${seed}
    if [ -f "$out/ckpt_final.pt" ]; then echo "skip $out (done)"; continue; fi
    echo "=== $out  $(date)"
    uv run python -m bgpt.train --data "$data" --out "$out" --seed "$seed" --tokens "$TOKENS" --batch-tokens 16384
  done
done
echo "=== grid finished $(date)"
