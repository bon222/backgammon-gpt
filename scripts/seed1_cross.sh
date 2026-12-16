#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-10, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Seed 1 on the other data type's games (added 2026-12-10), so the
# same-positions comparison (H2 coverage) and cross-data legality rest on
# both seeds instead of seed 0 only. Same settings as analyse_all.sh/dice_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
other() { case $1 in random) echo gnubg ;; gnubg) echo random ;; esac; }
for regime in random gnubg; do
  run=runs/${regime}_seed1
  o=$(data_for "$(other $regime)")
  echo "=== $run on $(other $regime) games  $(date)"
  uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts final --anchor dice
  uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts final
  uv run python scripts/eval_play.py --run "$run" --data "$o" --ckpts final
done
echo "=== seed-1 cross-data finished $(date)"
