#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
# Cross-regime probes at the decision point (anchor "dice"): each seed-0 model
# probed on the OTHER regime's games, so the two models can be compared on the
# same positions (H2's "state coverage" question).
#   bash scripts/cross_dice.sh          (logs to results/cross_dice.log)
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/run_probes.py --run runs/random_seed0 --data data/gnubg_s1_n300000 --ckpts final,init --anchor dice
uv run python scripts/run_probes.py --run runs/gnubg_seed0 --data data/random_s1_n200000 --ckpts final,init --anchor dice
uv run python scripts/make_figures.py
echo "=== cross_dice finished $(date)"
