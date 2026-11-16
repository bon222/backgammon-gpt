# Backgammon GPT: data and tooling foundation

AIM 5007 final project (solo). The plan:
1. Train a small GPT on backgammon **move transcripts only** (it never sees a board).
2. Use linear probes to test whether it builds an internal board anyway.
3. Compare **random-legal** with **engine-guided** training data.

This repository is the **weeks 1–2 foundation**. It contains:
- game generation (OpenSpiel, plus GNU Backgammon or a heuristic engine), with the exact board saved after every turn;
- three candidate tokenisations;
- replay tests;
- a 5,000-game pilot with measurements;
- a data-loader stub.

The GPT model, training, probes and report are deliberately **not** here yet.

Start with [`PROGRESS.md`](PROGRESS.md), then [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) and [`docs/decisions_needed.md`](docs/decisions_needed.md).

## Setup (macOS, Apple silicon; tested on macOS 26.6, arm64)

You need [uv](https://docs.astral.sh/uv/) and a Python 3.12 that uv can find. The versions are pinned exactly in `pyproject.toml`/`uv.lock`: open_spiel 2.0.2, torch 2.15.0, numpy 2.5.5 and pytest 9.2.0.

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
scripts/     pilot_report.py engine_match.py build_gnubg.sh make_samples.py trace_game.py
examples/    01–04: small runnable OpenSpiel examples
tests/       pytest suite (round trips, replay, edge cases, generator, loader, players)
docs/        openspiel_notes.md engine.md engine_strength.md pilot_report.md decisions_needed.md WALKTHROUGH.md
manifests/   committed copies of each dataset's manifest
samples/     3 games per regime, as JSON and as tokens
data/        generated datasets (git-ignored)
```
