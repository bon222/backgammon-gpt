#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-10, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Causal test with the edit on 4 tokens instead of 1 (added 2026-12-10): the
# eot ending turn t and turn t+1's player, high-die and low-die tokens, each
# with its own probes. Same decision points as intervene_all.sh (400 games),
# onward edits at x1 only, seed 0 of each data type.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/intervene
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
for regime in gnubg random; do
  uv run python scripts/eval_intervene.py --run "runs/${regime}_seed0" --data "$(data_for $regime)" \
    --span 4 --modes onward --scales 1 > "results/intervene/log_${regime}_seed0_span4.txt" 2>&1
done
echo "=== span-4 interventions finished $(date)"
