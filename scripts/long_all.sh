#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-10, at Aaron's request.
# Ours: Aaron approved the 3x-training control for the scale check. Full record: AUTHORSHIP.md.
# Control for the scale check (added 2026-12-10). The big models differ from the
# main ones in two ways at once: wider (384 vs 256) AND trained 3x longer
# (270M vs 90M tokens). This trains the SMALL model (width 256, 6.75M params)
# for the same 270M tokens, every other setting as in run_grid.sh, seed 0, so
# small-90M vs small-270M isolates the extra training and small-270M vs
# big-270M isolates the extra width. Waits for scale_all.sh's training to end
# so the two never train at once.
#   bash scripts/long_all.sh                  (~2.5 h of training per data type)
#   SEED=1 ORDER="random gnubg" CKPTS=final bash scripts/long_all.sh
#       second seed (added 2026-12-11): final checkpoint only, random data first
# Runs are named long_<regime>_seed<SEED>; make_figures reports them in the scale
# section only.
set -euo pipefail
cd "$(dirname "$0")/.."
TOKENS=${TOKENS:-270e6}
SEED=${SEED:-0}
ORDER=${ORDER:-gnubg random}
CKPTS=${CKPTS:-10pct,25pct,50pct,final}
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
other() { case $1 in random) echo gnubg ;; gnubg) echo random ;; esac; }

until [ -f runs/big_random_seed0/ckpt_final.pt ]; do sleep 120; done

analyse() {  # $1 = regime
  local run=runs/long_$1_seed${SEED} data o
  data=$(data_for "$1"); o=$(data_for "$(other "$1")")
  echo "=== analyse $run  $(date)"
  uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts "$CKPTS" --anchor dice
  uv run python scripts/eval_play.py --run "$run" --data "$data" --ckpts final
  uv run python scripts/eval_play.py --run "$run" --data "$o" --ckpts final
  uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts final --anchor dice
  uv run python scripts/eval_constrained.py --run "$run" --data "$data" --ckpts final
  echo "=== analysed $run  $(date)"
}

pids=()
for regime in $ORDER; do
  out=runs/long_${regime}_seed${SEED}
  if [ ! -f "$out/ckpt_final.pt" ]; then
    echo "=== train $out  $(date)"
    uv run python -m bgpt.train --data "$(data_for $regime)" --out "$out" --seed "$SEED" \
      --tokens "$TOKENS" --batch-tokens 16384 --d-model 256 --n-layer 8
  fi
  analyse "$regime" > "runs/long_${regime}_seed${SEED}_analysis.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "=== long-training control, seed ${SEED}, finished $(date)"
