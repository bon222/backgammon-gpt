#!/usr/bin/env bash
# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-13, at Aaron's request.
# Ours: Aaron asked for every analysis to be re-run on the 270M runs with both seeds (13 Dec). Full record: AUTHORSHIP.md.
# Bring the 3x-training runs (runs/long_<regime>_seed<N>, from long_all.sh) up to the
# full scope of the 90M runs, on BOTH seeds (several 90M analyses were seed 0 only), so
# they can be the headline. Per run:
#   - the causal edits: one token (onward + single, x1 and x2; intervene_all.sh) and
#     four tokens (onward, x1; span4_all.sh);
#   - probes at end of turn (init, 10/25/50%, final) and at the decision point
#     (init and 10/25/50%; final comes from long_all.sh);
#   - the MLP backup probe (dice_all.sh);
#   - on the other data's games: end-of-turn probes, the untrained control at the
#     decision point, and move quality (constrained decoding);
#   - constrained decoding with the untrained model, on both data types.
# long_all.sh already gave each run: loss and legality on both data types, constrained
# decoding on its own games, and decision-point probes (final, both data types; seed 0
# also at 10/25/50%). Steps whose result files exist are skipped.
# The two data types run in parallel, one seed at a time.
#
# Usage: bash scripts/long_extra.sh >> runs/long_extra.log 2>&1   (per-run logs: runs/long_*_extra.log)
#        SEEDS=1 bash scripts/long_extra.sh   (one seed only)
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-0 1}
R=results
data_for() { case $1 in random) echo data/random_s1_n200000 ;; gnubg) echo data/gnubg_s1_n300000 ;; esac; }
other() { case $1 in random) echo gnubg ;; gnubg) echo random ;; esac; }
missing() { for f in "$@"; do [ -f "$f" ] || return 0; done; return 1; }  # true if any file is absent

extra() {  # $1 = regime, $2 = seed
  local regime=$1 seed=$2 name=long_$1_seed$2 run=runs/long_$1_seed$2 data o d od
  data=$(data_for "$regime"); o=$(data_for "$(other "$regime")")
  d=$(basename "$data"); od=$(basename "$o")
  echo "=== extra $run  $(date)"
  if missing "$R/intervene/${name}__final__${d}.json"; then
    uv run python scripts/eval_intervene.py --run "$run" --data "$data"
  fi
  if missing "$R/probes/${name}__init__${d}.json" "$R/probes/${name}__final__${d}.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init,final
  fi
  if missing "$R/probes/${name}__init__${d}__dice.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init --anchor dice
  fi
  if missing "$R/constrained/${name}__final__${od}.json"; then
    uv run python scripts/eval_constrained.py --run "$run" --data "$o" --ckpts final
  fi
  if missing "$R/probes/${name}__final__${od}.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts final
  fi
  if missing "$R/intervene/${name}__final__${d}__span4.json"; then
    uv run python scripts/eval_intervene.py --run "$run" --data "$data" --span 4 --modes onward --scales 1
  fi
  if missing "$R/probes/${name}__init__${d}__dice__mlp.json" "$R/probes/${name}__final__${d}__dice__mlp.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts init,final \
      --anchor dice --mlp --layers 0,4,6,8
  fi
  if missing "$R/probes/${name}__10pct__${d}.json" "$R/probes/${name}__25pct__${d}.json" \
             "$R/probes/${name}__50pct__${d}.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts 10pct,25pct,50pct
  fi
  if missing "$R/probes/${name}__10pct__${d}__dice.json" "$R/probes/${name}__25pct__${d}__dice.json" \
             "$R/probes/${name}__50pct__${d}__dice.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$data" --ckpts 10pct,25pct,50pct --anchor dice
  fi
  if missing "$R/probes/${name}__init__${od}__dice.json"; then
    uv run python scripts/run_probes.py --run "$run" --data "$o" --ckpts init --anchor dice
  fi
  if missing "$R/constrained/${name}__init__${d}.json" "$R/constrained/${name}__init__${od}.json"; then
    uv run python scripts/eval_constrained.py --run "$run" --data "$data" --ckpts init
    uv run python scripts/eval_constrained.py --run "$run" --data "$o" --ckpts init
  fi
  echo "=== extra done $run  $(date)"
}

for seed in $SEEDS; do
  pids=()
  for regime in gnubg random; do
    extra "$regime" "$seed" >> "runs/long_${regime}_seed${seed}_extra.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
done
echo "=== long extra finished $(date)"
