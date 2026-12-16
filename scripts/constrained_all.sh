#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Constrained decoding for every grid run, on BOTH regimes' test positions
# (H2 needs both models scored on the same positions). Waits until each run
# has been analysed by scripts/analyse_all.sh, to avoid three GPU jobs at once.
#   bash scripts/constrained_all.sh      (logs to results/constrained.log)
set -euo pipefail
cd "$(dirname "$0")/.."
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
wait_for() { while [ ! -f "$1" ]; do sleep 60; done; }
for seed in 0 1; do
  for regime in random gnubg; do
    run=runs/${regime}_seed${seed}
    wait_for "results/play/${regime}_seed${seed}__final__$(basename $(data_for $regime)).json"
    if [ "$seed" = 0 ]; then ckpts=init,final; else ckpts=final; fi
    for eval_regime in random gnubg; do
      echo "=== $run on $eval_regime positions  $(date)"
      uv run python scripts/eval_constrained.py --run "$run" --data "$(data_for $eval_regime)" --ckpts "$ckpts"
    done
  done
done
echo "=== constrained finished $(date)"
