#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Evaluate every grid run as soon as its training finishes (runs alongside
# scripts/run_grid.sh), then rebuild the figures. Safe to re-run: finished
# result files are skipped. (Plain bash 3.2, as shipped with macOS.)
#   bash scripts/analyse_all.sh          (logs to results/analysis.log)
set -euo pipefail
cd "$(dirname "$0")/.."
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
other() { case $1 in random) echo gnubg ;; gnubg) echo random ;; esac; }
wait_for() { while [ ! -f "$1" ]; do sleep 60; done; }

for seed in 0 1; do
  for regime in random gnubg; do
    run=runs/${regime}_seed${seed}
    wait_for "$run/ckpt_final.pt"
    echo "=== $run  $(date)"
    if [ "$seed" = 0 ]; then ckpts=init,10pct,25pct,50pct,final; else ckpts=init,final; fi
    uv run python scripts/run_probes.py --run "$run" --data "$(data_for $regime)" --ckpts "$ckpts"
    uv run python scripts/eval_play.py --run "$run" --data "$(data_for $regime)" --ckpts final
    uv run python scripts/make_figures.py
  done
done

# Extra (seed 0 only): each model tested on the OTHER regime's games.
for regime in random gnubg; do
  run=runs/${regime}_seed0
  echo "=== cross-regime $run on $(other $regime) data  $(date)"
  uv run python scripts/run_probes.py --run "$run" --data "$(data_for $(other $regime))" --ckpts final
  uv run python scripts/eval_play.py --run "$run" --data "$(data_for $(other $regime))" --ckpts final
done
uv run python scripts/make_figures.py
echo "=== analysis finished $(date)"
