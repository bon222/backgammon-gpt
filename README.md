# Backgammon GPT

AIM 5007 final project (solo). The plan:
1. Train a small GPT on backgammon **move transcripts only** (it never sees a board).
2. Use linear probes to test whether it builds an internal board anyway.
3. Compare **random-legal** with **engine-guided** training data.

This repository contains:
- **data**: game generation (OpenSpiel, plus GNU Backgammon or a heuristic engine), with the exact board saved after every turn; tokenisation (`hop`, frozen 2026-12-07) and replay tests;
- **model and training**: a 6.75M-parameter GPT (`bgpt/model.py`) trained on 90M tokens per run, 2 data regimes × 2 seeds (`bgpt/train.py`, `scripts/run_grid.sh`);
- **probes**: linear probes on the residual stream at every layer, against a random-weight control, the embedding layer and a majority baseline (`bgpt/probe.py`);
- **behaviour**: the legal-turn rate of free generation, agreement with gnubg and equity loss (`bgpt/play_eval.py`), and constrained decoding, where the model picks among legal turns only (`bgpt/constrained.py`);
- **causal test**: edit the probed board inside the model at the decision point and check whether the predicted move changes as the edited board says, against random edits of the same size (`bgpt/intervene.py`);
- **results**: every figure and table is rebuilt from saved result files (`scripts/make_figures.py` → `results/`).

Start with [`PROGRESS.md`](PROGRESS.md). Then read [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) for the data side, [`docs/MODEL_WALKTHROUGH.md`](docs/MODEL_WALKTHROUGH.md) for the model, training and probes, and [`docs/decisions_needed.md`](docs/decisions_needed.md) for the frozen design decisions. Results are in [`results/SUMMARY.md`](results/SUMMARY.md).

## Setup (macOS, Apple silicon; tested on macOS 26.6, arm64)

You need [uv](https://docs.astral.sh/uv/) and a Python 3.12 that uv can find. The versions are pinned exactly in `pyproject.toml`/`uv.lock`: open_spiel 2.0.2, torch 2.15.0, numpy 2.5.5, matplotlib 3.11.2 and pytest 9.2.0.

```bash
uv sync
```

```bash
uv run python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

GNU Backgammon (optional, needed only for the `gnubg` regime). It builds from the official source into `~/.local/opt/gnubg`; see [`docs/engine.md`](docs/engine.md).

```bash
bash scripts/build_gnubg.sh
```

## One command per step

| step | command | writes |
|---|---|---|
| Explore OpenSpiel | `uv run python examples/01_chance_nodes.py` (also `02_…`, `03_…`) | stdout |
| Check OpenSpiel against the standard rules | `uv run python examples/04_rules_check.py 1000` | stdout (saved copy: `docs/rules_check_output.txt`) |
| Generate the random-legal pilot | `uv run python -m bgpt.generate --regime random --games 5000 --seed 0` | `data/random_s0_n5000/`, `manifests/` |
| Generate the heuristic-engine pilot | `uv run python -m bgpt.generate --regime heuristic --games 5000 --seed 0` | `data/heuristic_s0_n5000/` |
| Generate the gnubg pilot | `uv run python -m bgpt.generate --regime gnubg --games 5000 --seed 0` | `data/gnubg_s0_n5000/` |
| Run all tests | `uv run pytest` | stdout |
| Replay every pilot game from its tokens (all schemes) | `uv run python scripts/replay_all.py` | stdout (saved copy: `docs/replay_check_output.txt`) |
| Pilot measurements | `uv run python scripts/pilot_report.py` | `docs/pilot_report.md`, `docs/pilot_metrics.json` |
| Engine strength | `uv run python scripts/engine_match.py` | `docs/engine_strength.md` |
| Committed samples | `uv run python scripts/make_samples.py` | `samples/` |
| Trace one game end to end | `uv run python scripts/trace_game.py` | stdout |
| Generate the full datasets | `uv run python -m bgpt.generate --regime random --games 200000 --seed 1` and `--regime gnubg --games 300000 --seed 1` | `data/random_s1_n200000/`, `data/gnubg_s1_n300000/` |
| Tokenise once into the training cache | `uv run python -m bgpt.cache data/random_s1_n200000 data/gnubg_s1_n300000` | `data/*/cache_hop_L1536/` |
| Measure training speed and memory | `uv run python -m bgpt.train --data data/random_s1_n200000 --bench --batch-tokens 16384` | stdout |
| Train the 2×2 grid (~50 min per run) | `bash scripts/run_grid.sh` | `runs/{random,gnubg}_seed{0,1}/` |
| Probe one run (every layer) | `uv run python scripts/run_probes.py --run runs/random_seed0 --data data/random_s1_n200000 --ckpts init,final` | `results/probes/` |
| Play evaluation of one run | `uv run python scripts/eval_play.py --run runs/random_seed0 --data data/random_s1_n200000 --ckpts final` | `results/play/` |
| Evaluate every run as it finishes, then make the figures | `bash scripts/analyse_all.sh` | `results/` |
| Constrained decoding, every run on both regimes' positions | `bash scripts/constrained_all.sh` | `results/constrained/` |
| Causal interventions on the probed board, every run | `bash scripts/intervene_all.sh` | `results/intervene/` |
| Causal test, editing four tokens (90M, seed 0; the 270M runs get it from `long_extra.sh`) | `bash scripts/span4_all.sh` | `results/intervene/*span4*` |
| Seed 1 on the other data's games | `bash scripts/seed1_cross.sh` | `results/probes/`, `results/play/` |
| Best possible test loss (loss floor) | `uv run python scripts/loss_floor.py` | `results/floor/` |
| Scale check: bigger model, 270M tokens (~3–4 h per run) | `bash scripts/scale_all.sh` | `runs/big_*`, results as above |
| Scale control: small model, 270M tokens (~2–3 h per run) | `bash scripts/long_all.sh` | `runs/long_*`, results as above |
| The rest of the 90M runs' analyses on the 270M runs (causal edits, end-of-turn probes, controls, cross-data) | `bash scripts/long_extra.sh` | results as above |
| Figures and summary tables, headline = 270M runs (from saved results only) | `uv run python scripts/make_figures.py` | `results/figures/`, `results/SUMMARY.md` |
| The same for the 90M-token runs | `uv run python scripts/make_figures.py --headline 90M` | `results/figures_90M/`, `results/SUMMARY_90M.md` |

Generation options: `--workers N` (default min(8, CPUs−1)), `--gnubg-plies 0|1|2` and `--max-turns 500`. The output is identical for any number of workers.

## Using the data (the hand-off to your training code)

```python
from bgpt.dataloader import load_split

d = load_split("data/random_s0_n5000", "train", scheme="hop", max_len=1536)
d["input_ids"]   # int64 [games, 1536], right-padded with <pad> = 0
d["loss_mask"]   # bool, False on dice / result / padding / <bos>
# next-token training: inputs = ids[:, :-1], targets = ids[:, 1:], mask = loss_mask[:, 1:]
```

## Layout

```
bgpt/        board.py moves.py players.py generate.py splits.py tokenizers.py replay.py dataloader.py
             gnubg_server.py (runs inside gnubg) gnubg_oracle.py (talks to it)
             cache.py model.py train.py probe.py play_eval.py constrained.py intervene.py
scripts/     pilot_report.py engine_match.py build_gnubg.sh make_samples.py trace_game.py
             run_grid.sh run_probes.py eval_play.py eval_constrained.py eval_intervene.py make_figures.py
             analyse_all.sh constrained_all.sh dice_all.sh cross_dice.sh intervene_all.sh
             loss_floor.py seed1_cross.sh span4_all.sh scale_all.sh long_all.sh long_extra.sh
results/     probes/ play/ constrained/ intervene/ training/ floor/ scale/ figures/ SUMMARY.md (headline: 270M runs)
             figures_90M/ SUMMARY_90M.md (the 90M runs); all committed, small
runs/        checkpoints and training logs (git-ignored; logs are copied to results/training/)
examples/    01–04: small runnable OpenSpiel examples
tests/       pytest suite (round trips, replay, edge cases, generator, loader, players)
docs/        openspiel_notes.md engine.md engine_strength.md pilot_report.md decisions_needed.md WALKTHROUGH.md
manifests/   committed copies of each dataset's manifest
samples/     3 games per regime, as JSON and as tokens
data/        generated datasets (git-ignored)
```
