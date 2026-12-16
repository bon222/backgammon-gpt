# Backgammon GPT

> Author: Aaron Herbert (AIM 5007 Neural Networks and Deep Learning, final project, solo). AI-generated: the code and documents were written by Claude Code (Anthropic) under Aaron's direction. See [`AUTHORSHIP.md`](AUTHORSHIP.md) for who did what and [`PROMPTS.md`](PROMPTS.md) for the prompts.

**The report:** [`report/Final-Report-Backgammon-GPT.pdf`](report/Final-Report-Backgammon-GPT.pdf).

## Overview

When a language model predicts text well, does it understand the world behind the text? Board games let us check, because the true state is known exactly. We trained a small GPT (6.75M parameters) from scratch on backgammon game transcripts made only of dice and checker moves, such as `X d6 d4 13/7 8/4 eot`. **The model is never shown the board.** We then asked:

1. Does it build a board inside anyway? We test this with **linear probes**: simple classifiers that try to read the board from the model's internal activations, compared against an untrained copy of the model and other controls.
2. Does it **use** that board to choose moves? We edit the probed board inside the model and see whether its move changes.
3. How does the training data matter: games of **random legal moves** versus games played by the **GNU Backgammon engine (gnubg)**?

All data is generated locally: 200,000 random-legal games and 300,000 gnubg games from the OpenSpiel game library, with the exact board saved after every turn as the answer key. The method follows Othello-GPT (Li et al. 2023; Nanda et al. 2023). Our contribution is a careful extension to a game with dice, with controls, two seeds and a causal test.

## Headline results

Main model (width 256, 8 layers, 6.75M parameters) trained on **270M tokens**. Mean of **2 seeds**, all on held-out test games. Source: [`results/SUMMARY.md`](results/SUMMARY.md).

| measure | random-legal data | engine (gnubg) data | reference |
|---|---|---|---|
| legal turns when the model writes its own move | 98.7% | 98.1% | |
| picks gnubg's move (choosing among legal moves) | 11.0% | **72.5%** | random legal player 11.5% / 12.7% |
| equity lost per move (lower is better) | 0.314 | **0.020** | random legal player 0.312 / 0.244 |
| board read by a linear probe (share of the 24 points right) | **0.889** | **0.928** | untrained copy 0.494 / 0.588 |
| ... on positions never seen in training | 0.886 | 0.923 | |
| ... with black/white labels instead of mine/theirs | 0.598 | 0.668 | |
| erase the favourite move's start point inside the model: P(that move) | 0.481 → **0.278** | 0.845 → **0.572** | random edit of the same size: 0.463 / 0.767 |
| legal turns on the *other* dataset's games | **98.8%** | 76.2% | |

In plain words:

- **It plays.** Both models write legal turns about 98% of the time. The engine-data model picks the engine's move 72.5% of the time. The random-data model plays like a random player, which is the correct imitation of its data.
- **A board is inside, and a straight line reads it.** It is kept from the mover's point of view ("mine/theirs"), it is built at the moment the model must choose a move, and it works on positions never seen in training.
- **The model uses it.** Editing the probed board changes the move far more than a random edit of the same size.
- **Data decides play; long enough training equalises the board.** Engine data gives far better moves but is brittle on unusual positions. Random data, trained long enough, gives an equal or better board.

## Preliminary results (90M tokens) and what changed

Our first runs used **90M tokens** per run (the frozen design). They are kept as the "less training" comparison in [`results/SUMMARY_90M.md`](results/SUMMARY_90M.md) and `results/figures_90M/`.

| measure | random, 90M | random, 270M | engine, 90M | engine, 270M |
|---|---|---|---|---|
| move-token test loss (nats; best possible 1.067 / 0) | 1.482 | 1.124 | 0.577 | 0.344 |
| legal turns | 78.8% | 98.7% | 94.6% | 98.1% |
| picks gnubg's move | 9.4% | 11.0% | 60.0% | 72.5% |
| board, linear probe | 0.759 | 0.889 | 0.890 | 0.928 |

At 90M tokens the engine-data model seemed to have the better board. The random-data model's board was still climbing steeply when training stopped (`results/figures/fig_scale_dynamics.png`), so we trained 3× longer. That reversed the comparison in both seeds. The report's Table II lists this and every other problem we hit and fixed.

## Work and results not in the report

All of these are saved in `results/` and summarised in `results/SUMMARY.md`. Nothing needs to be re-run to see them.

- **Wider model (14.8M parameters, 270M tokens, 1 seed).** Every number improves (board 0.927 / 0.963, gnubg agreement 77.5%), but most of the gain over the 90M runs comes from training longer, not from width. See the "Scale check" section and `fig_scale.png`.
- **Loss floor.** The best loss any model could reach on random games (`scripts/loss_floor.py`, `results/floor/`). The random-data model is only 0.057 nats above it.
- **Probes at four read-out positions** (end of turn, player token, high die, low die): `fig_anchor.png`. The board is weak at `eot` (0.722) and strong two to three tokens later.
- **Probe accuracy at every layer, during training** (10%, 25%, 50%, 100% of training): `fig_dynamics*.png`.
- **Accuracy by point and by class** (blots, made points, stacks): `fig_per_point*.png`, `fig_by_type*.png`, `fig_probe_macro*.png`.
- **Other targets read by ridge regression**: pip-count difference, checkers on the bar and borne off (`fig_pip_r2*.png`).
- **Error analysis**: confusion counts for every trained model at its best layer (end of `results/SUMMARY.md`).
- **Both models on the same positions** (`fig_same_positions*.png`) and **move quality on both datasets** (`fig_h2_moves.png`).
- **Causal edit variants**: a single layer instead of onward (`fig_intervene_single.png`), a 4-token edit (`fig_intervene_span4.png`), and a double-size edit (`fig_intervene_x2.png`).
- **Data checks**: an independent rules implementation agreed with OpenSpiel on 98,953 turns (`docs/rules_check_output.txt`); replay of all 15,000 pilot games from their tokens, matching every board and every action (`docs/replay_check_output.txt`); a heuristic-engine pilot; engine strength matches (`docs/engine_strength.md`); the full pilot measurements (`docs/pilot_report.md`).
- **Design memo**: the measured options behind each frozen decision (`docs/decisions_needed.md`).
- **Code walkthroughs with exercises**: `docs/WALKTHROUGH.md` (data) and `docs/MODEL_WALKTHROUGH.md` (model, training, probes and causal test).

## Repository structure

```
report/      the final report: PDF, LaTeX source and bibliography
checkpoints/ one trained headline model (random data, seed 0, 270M tokens) and its untrained start
bgpt/        the library
  board.py moves.py          read the board from OpenSpiel; actions <-> checker hops
  players.py generate.py     random-legal and engine players; the game generator
  gnubg_server.py gnubg_oracle.py   GNU Backgammon as a move oracle (runs inside gnubg)
  tokenizers.py replay.py    game <-> tokens; replay tokens through OpenSpiel
  splits.py cache.py dataloader.py  split by game; tokenise once into flat arrays
  model.py train.py          the GPT and its training loop
  probe.py                   linear and MLP probes with controls
  play_eval.py constrained.py       legal-move rate; choosing among legal moves
  intervene.py               the causal test (editing the probed board)
scripts/     one script per step (generation checks, training grids, evaluations, figures)
results/     every saved result: JSON per run and test, logs, figures, SUMMARY.md (270M headline)
             and SUMMARY_90M.md, figures_90M/ (the 90M runs); dataset_stats.json
tests/       133 pytest tests (round trips, replay, model causality, probes, edits)
examples/    four small runnable OpenSpiel examples
docs/        notes, pilot report, decision memo, walkthroughs
manifests/   each dataset's manifest (seed, git commit, settings, timing)
samples/     3 games per data type, as JSON and as tokens
data/ runs/  generated datasets and all other checkpoints (git-ignored; regenerate with the steps below)
PROMPTS.md AUTHORSHIP.md requirements.txt pyproject.toml uv.lock
```

## How to run it

Tested on macOS 26 (Apple silicon, M5 Pro) with Python 3.12. The training code uses the Apple GPU (MPS) when it is there, else CUDA, else the CPU. The steps that need no GPU and no gnubg are marked.

### Step 1. Install (5 minutes)

Option A, with [uv](https://docs.astral.sh/uv/) (exact versions from `uv.lock`):

```bash
uv sync
```

Option B, with pip and Python 3.12:

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt && pip install -e .
```

With option B, type `python` wherever the steps below say `uv run python`.

### Step 2. Run the tests (about 15 seconds; no GPU, no gnubg)

```bash
uv run pytest
```

Expected: `133 passed`.

### Step 3. Rebuild every figure and table from the saved results (a few seconds; no GPU, no gnubg)

```bash
uv run python scripts/make_figures.py
```

```bash
uv run python scripts/make_dataset_figure.py
```

This rewrites `results/figures/`, `results/SUMMARY.md` and the dataset figure from the saved files. `git status` should then show no changed files: the saved results reproduce exactly. Every number in the report comes from these files.

### Step 4. Check the trained model on games it has never seen (about 3 minutes; no gnubg)

The repository ships one trained headline model: the random-data model, seed 0, trained on 270M tokens (`checkpoints/long_random_seed0/`, 27 MB each for the trained weights and for the untrained starting weights). These steps generate 2,000 **new** random games with a seed that was never used for training, then probe the model and test its play on them. Everything they write is git-ignored (`data/`, `runs/` and the new manifest copy in `manifests/`).

```bash
uv run python -m bgpt.generate --regime random --games 2000 --seed 7
```

```bash
uv run python -m bgpt.cache data/random_s7_n2000
```

```bash
uv run python scripts/run_probes.py --run checkpoints/long_random_seed0 --data data/random_s7_n2000 --ckpts init,final --anchor dice --train-games 1000 --test-games 99 --out runs/demo_probes
```

```bash
uv run python scripts/eval_play.py --run checkpoints/long_random_seed0 --data data/random_s7_n2000 --ckpts final --games 99 --loss-games 99 --no-gnubg --out runs/demo_play
```

What we got on an M5 Pro (your numbers should be within about 0.01):

- the probe step prints one line per layer. At layer 8, the **untrained** model (`init`) reads `rel11 0.497` of the board points, and the **trained** model (`final`) reads `rel11 0.884`. This is the report's main result, on fresh games;
- the play step prints `legal 0.988`: 98.8% of the turns the model writes are legal.

### Step 4b (optional). Train a small model yourself (about 2 minutes on an Apple GPU)

This trains a fresh model for 3M tokens on the games from step 4, to show the training loop working. 3M tokens is about 1% of a real run, so the loss falls (from 5.0 to about 2.5) but the board is not yet readable: the probe will read about 0.50, the same as the untrained model.

```bash
uv run python -m bgpt.train --data data/random_s7_n2000 --out runs/demo_random --tokens 3e6 --batch-tokens 16384 --evals 5 --snapshots ""
```

```bash
uv run python scripts/run_probes.py --run runs/demo_random --data data/random_s7_n2000 --ckpts init,final --anchor dice --train-games 1000 --test-games 99 --out runs/demo_random/probes
```

### Step 5 (optional). Full reproduction

This needs GNU Backgammon built from source (macOS script below, about 10 minutes; see `docs/engine.md`) and about 21 GPU-hours on an M5 Pro. Run the commands in order from the repository root.

| what | command | time on an M5 Pro |
|---|---|---|
| build GNU Backgammon into `~/.local/opt/gnubg` | `bash scripts/build_gnubg.sh` | ~10 min |
| generate the random-legal dataset | `uv run python -m bgpt.generate --regime random --games 200000 --seed 1` | 11 min |
| generate the engine dataset | `uv run python -m bgpt.generate --regime gnubg --games 300000 --seed 1` | 7 min |
| tokenise both once | `uv run python -m bgpt.cache data/random_s1_n200000 data/gnubg_s1_n300000` | < 1 min |
| train the 90M-token grid (2 datasets × 2 seeds) | `bash scripts/run_grid.sh` | 40–70 min per run |
| evaluate the grid as runs finish | `bash scripts/analyse_all.sh`, then `dice_all.sh`, `cross_dice.sh`, `constrained_all.sh`, `intervene_all.sh`, `seed1_cross.sh`, `span4_all.sh` | ~1 h in total |
| loss floor | `uv run python scripts/loss_floor.py` | minutes |
| headline: 270M-token runs, 2 seeds each | `bash scripts/long_all.sh` (seed 1: `SEED=1 bash scripts/long_all.sh`) | 2–3 h per run |
| every analysis on the 270M runs | `bash scripts/long_extra.sh` | ~1 h per run |
| wider-model check (14.8M parameters) | `bash scripts/scale_all.sh` | 3–4 h per run |
| figures and tables (270M headline, then 90M) | `uv run python scripts/make_figures.py` and `uv run python scripts/make_figures.py --headline 90M` | ~1 min |

Smaller pieces: `uv run python examples/01_chance_nodes.py` (also `02`–`04`) explore OpenSpiel; `uv run python scripts/replay_all.py` replays every pilot game from its tokens; `uv run python scripts/trace_game.py` traces one game from moves to tokens and back; `uv run python scripts/pilot_report.py` and `uv run python scripts/engine_match.py` rebuild the pilot measurements and engine matches (the 5,000-game pilots come from `uv run python -m bgpt.generate --regime random --games 5000 --seed 0`, and the same with `--regime gnubg` and `--regime heuristic`). Generation options: `--workers N`, `--gnubg-plies 0|1|2` and `--max-turns 500`; the output is identical for any number of workers.

## Compute

One Apple M5 Pro laptop (64 GB), PyTorch 2.15 on the Apple GPU (MPS), fp32. Training took 20.5 GPU-hours over the 10 runs. Data generation ran on 8 CPU cores.
