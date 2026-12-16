#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-10, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Scale check (added 2026-12-10): is the 6.75M model just undertrained?
# One bigger model per data type (width 384, 8 layers, 14.8M params, 2.2x)
# trained on 3x the tokens (270M; the train splits repeat about 3 times),
# with every other setting as in run_grid.sh. Seed 0 only.
# Then the same analyses as the main grid, so every number is comparable.
#   bash scripts/scale_all.sh        (~3.5 h of training per data type)
# Runs are named big_<regime>_seed0 so make_figures keeps them out of the
# main 2x2 averages and reports them in their own section.
set -euo pipefail
cd "$(dirname "$0")/.."
TOKENS=${TOKENS:-270e6}
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
other() { case $1 in random) echo gnubg ;; gnubg) echo random ;; esac; }

analyse() {  # $1 = regime
  local regime=$1 run=runs/big_$1_seed0 data o
  data=$(data_for "$1"); o=$(data_for "$(other "$1")")
  echo "=== analyse $run  $(date)"
  uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init,10pct,25pct,50pct,final --anchor dice
  uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init,final
  uv run python scripts/eval_play.py --run "$run" --data "$data" --ckpts final
  uv run python scripts/eval_play.py --run "$run" --data "$o" --ckpts final
  uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts final --anchor dice
  uv run python scripts/eval_constrained.py --run "$run" --data "$data" --ckpts final
  uv run python scripts/eval_constrained.py --run "$run" --data "$o" --ckpts final
  uv run python scripts/eval_intervene.py --run "$run" --data "$data"
  echo "=== analysed $run  $(date)"
}

pids=()
for regime in gnubg random; do
  out=runs/big_${regime}_seed0
  if [ ! -f "$out/ckpt_final.pt" ]; then
    echo "=== train $out  $(date)"
    uv run python -m bgpt.train --data "$(data_for $regime)" --out "$out" --seed 0 \
      --tokens "$TOKENS" --batch-tokens 16384 --d-model 384 --n-layer 8
  fi
  analyse "$regime" > "runs/big_${regime}_analysis.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "=== scale check finished $(date)"
