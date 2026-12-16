#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Probes at the decision point (anchor "dice": turn t+1's dice) for every run,
# once scripts/analyse_all.sh has finished that run. Seed 0 also gets the
# training snapshots and the MLP backup probe (layers 0,4,6,8).
#   bash scripts/dice_all.sh            (logs to results/dice.log)
set -euo pipefail
cd "$(dirname "$0")/.."
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
wait_for() { while [ ! -f "$1" ]; do sleep 60; done; }
for seed in 0 1; do
  for regime in random gnubg; do
    run=runs/${regime}_seed${seed}
    data=$(data_for $regime)
    wait_for "results/play/${regime}_seed${seed}__final__$(basename $data).json"
    echo "=== $run  $(date)"
    if [ "$seed" = 0 ]; then ckpts=init,10pct,25pct,50pct,final; else ckpts=init,final; fi
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts "$ckpts" --anchor dice
    if [ "$seed" = 0 ]; then
      uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init,final \
        --anchor dice --mlp --layers 0,4,6,8
    fi
    uv run python scripts/make_figures.py
  done
done
echo "=== dice finished $(date)"
