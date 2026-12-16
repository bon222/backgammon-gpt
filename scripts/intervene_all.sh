#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-08, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Causal interventions (scripts/eval_intervene.py) for every grid run, each on
# its own regime's test positions. Two runs at a time (one per regime).
#   bash scripts/intervene_all.sh      (logs to results/intervene/log_<run>.txt)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/intervene
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
for seed in 0 1; do
  for regime in random gnubg; do
    run=runs/${regime}_seed${seed}
    uv run python scripts/eval_intervene.py --run "$run" --data "$(data_for $regime)" \
      > "results/intervene/log_${regime}_seed${seed}.txt" 2>&1 &
  done
  wait
done
echo "=== interventions finished $(date)"
