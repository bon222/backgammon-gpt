# PROGRESS

> Author: Aaron Herbert. AI-generated: progress log, written by Claude Code (Anthropic) during each work session at Aaron's request. See AUTHORSHIP.md.

## 2026-12-16: final report and submission clean-up

- **Report:** `report/Final-Report-Backgammon-GPT.pdf` (9 pages, IEEE template, built with Tectonic from `report/*.tex` and `refs.bib`). Headline = the 270M-token runs, 2 seeds; every number checked against `results/SUMMARY.md` and the run summaries.
- **New figure:** `scripts/make_dataset_figure.py` → `results/figures/fig_dataset.png` and `results/dataset_stats.json`.
- **Repository:** author/AI headers on every code and doc file; `AUTHORSHIP.md`, `PROMPTS.md`, `requirements.txt`; README rewritten with run steps the professor can follow; one trained checkpoint (`checkpoints/long_random_seed0/`) so the README can probe the real model on fresh games (0.884 board accuracy vs 0.497 untrained, 98.8% legal turns).
- **Fixes found while testing the README steps:** `run_probes.py`, `eval_play.py`, `eval_constrained.py` and `eval_intervene.py` now cap the sampled games at what a split holds, and accept a relative `--out` folder. Sampling is unchanged for the real datasets, so saved results are unaffected (`make_figures.py` rebuilds `SUMMARY.md` byte for byte).
- **Tests:** 133 passed.

## 2026-12-10/11: overnight checks that tighten the existing results (no new scope)

All tables are in `results/SUMMARY.md`. Code: `scripts/loss_floor.py`, `seed1_cross.sh`, `span4_all.sh`, `scale_all.sh`, `long_all.sh`; `--span 4` in `bgpt/intervene.py` and `scripts/eval_intervene.py`; new sections in `scripts/make_figures.py`.

1. **Loss floor, and move-token loss as the headline (Aaron's decision, 11 Dec).**
   - A perfect copy of random play still pays ln(number of legal plays) per move. Its floor is 1.067 nats per move token; the models sit at 1.48. On gnubg data the floor is 0; the models sit at 0.58.
   - Player and eot tokens are nearly free and make up about half of the graded tokens. Move-token loss is therefore reported first; the all-token loss (the training objective) comes second.
2. **Seed 1 on the other data's games.** The same-positions comparison now rests on both seeds.
   - Each model reads the board best on its own kind of games.
   - The random-data model's lead on random games (+0.030) is about the seed spread.
3. **Four-token causal edit (seed 0).** The same edit is applied to eot, player, high die and low die, each with its own probes.
   - **block** becomes clearly specific. Engine model at layer 2: 0.495 vs a random edit's 0.571; it was 0.607 vs 0.622 with one token.
   - **remove** and **add** are unchanged.
   - Reading: the landing check reads the board near the decision point, while "where to move from" is re-read from older tokens.
4. **Scale check.** Three sizes:
   - big: width 384, 14.8M params, 270M tokens (about 3 epochs; seed 0);
   - control: the small model trained on the same 270M tokens (seeds 0 and 1);
   - against the 90M-token main runs.

   Findings:
   - Every measure improves. Random-big reaches 99.6% legal turns and a move-token loss of 1.109, against a floor of 1.067.
   - Most of the gain is training length, not width:

     | measure | from length, random data | from length, engine data |
     |---|---|---|
     | move-token loss | 96% | 75% |
     | board read-out | 78% | 51% |
     | legality on the other data's games | 97% | 40% (mostly from width) |

   - **H2 board flips at 270M, in both seeds.** On the same positions the random-data model leads on random games and edges ahead on engine games:

     | | random games | engine games |
     |---|---|---|
     | small, 270M (2 seeds) | +0.125 (seed 0 +0.117, seed 1 +0.133) | +0.013 (+0.007, +0.019) |
     | big | +0.050 | +0.002 |
     | small, 90M | +0.030 | −0.042 |

     The 90M runs were undertrained for random data: its board was still climbing steeply at the end of training.
   - **Unchanged:**
     - the board is stronger at the decision point than at eot;
     - mine/theirs beats the absolute frame;
     - the random-data model's move choice stays at random level (11% agreement with gnubg);
     - not memorised: in the 270M runs, never-seen test positions score within 0.005 of all positions.
   - Caveat: the big model is one seed; 270M tokens repeats each dataset about 3 times. Validation loss tracks train loss, so it isn't overfitting.
   - **Seed 1 of the 3×-training control** (`SEED=1 ORDER="random gnubg" CKPTS=final bash scripts/long_all.sh`) finished 11 Dec 11:41 (random 3 h, engine 2 h). It matches seed 0 on every measure; the SUMMARY column is now a 2-seed mean. Logs in `results/scale/`.

**Test status:** `uv run pytest` → **133 passed**.

**Not done (deliberately, no new scope):** `split_abs`, the heuristic regime, the visualiser.

---

## 2026-12-08: causal test of the probed board (stretch goal)

Probes show the board can be *read*; this tests whether the model *uses* it. At the decision point (turn t+1's low-die token), the activation is edited so that the layer's linear probe reads one point differently, with its other 23 points unchanged. The rest of the network then runs as normal. The control is a random edit of exactly the same size. Method: `docs/MODEL_WALKTHROUGH.md` §5c. Code: `bgpt/intervene.py`, `scripts/eval_intervene.py`, `scripts/intervene_all.sh`.

**Test status:** `uv run pytest` → **130 passed** (7 new in `tests/test_intervene.py`).

**Results** (4 models; 1,250–1,640 decision points each; smallest edit the probe accepts, at layers L–8; mean over start layers and seeds; full table in `results/SUMMARY.md`, figure `results/figures/fig_intervene.png`):

| edit | random-data model | engine-data model |
|---|---|---|
| remove my checkers where the top hop starts: P(hop from there) | 0.44 → 0.30 (random edit 0.41) | 0.76 → 0.58 (random edit 0.70) |
| add 2 of mine on an empty playable point: P(hop from there) | 0.006 → 0.066 (0.010) | 0.002 → 0.023 (0.003) |
| block the top hop's landing point: P(hop lands there) | 0.46 → 0.30 (0.36) | 0.73 → 0.65 (0.66) |

- The probe reads the target after 99–100% of probe edits, with 0% of other points changed. After random edits it reads the target in only 1–21% of cases.
- Edits are 7–11% of the activation's size. Doubling the edit gives 1.5–2.7× the effect.
- The two seeds agree within about 0.01.
- **Reading:** the model *uses* where its own checkers are: change it and the move follows. The opponent-block edit is only weakly specific.
- **Partial by design:** only the decision token is edited, and earlier tokens still hold the old board.

**Engineering note:** the first full run would have taken about 2 h per model. The edit loop forced a GPU→CPU sync at every step, and the batches were small. Checking every 10 steps and using 64k-token batches brought it to about 10 min per model, with identical probe edits.

**Not done:** editing earlier tokens; whole-move (not first-hop) effects; the `split` tokenisation ablation; the slides and the paper (Aaron's).

---

## 2026-12-07: weeks 3–7 done in one day (model, training, probes, evaluation)

With one week left before the final presentation (Mon 14 Dec), Aaron froze every decision in `docs/decisions_needed.md` (all recommendations accepted) and asked Claude to **draft** the core code for him to review and own. `docs/MODEL_WALKTHROUGH.md` tours all of it and gives 13 self-check questions.

**Test status:** `uv run pytest` → **123 passed**. **All results:** `results/SUMMARY.md` (headline table first) and `results/figures/`, all generated by `scripts/make_figures.py` from saved result files.

| step | status | where |
|---|---|---|
| Private GitHub repo | ✅ `bon222/backgammon-gpt` | — |
| Full datasets (seed 1) | ✅ random 200k games, gnubg 300k games; 0 engine fallbacks; 1 game hit the turn cap | `manifests/` |
| Token cache (`hop`, 1536) | ✅ train 107.5M (random) / 92.4M (gnubg) tokens. Dropped: 0.52% of random games too long; 7 gnubg too long + 1 no result | `bgpt/cache.py` |
| GPT model + training | ✅ 6.75M params; AdamW, warm-up + cosine, clip 1.0, masked loss; ~36k tok/s on MPS | `bgpt/model.py`, `bgpt/train.py` |
| 2×2 grid | ✅ {random, gnubg} × {seed 0, 1}, 90M tokens each, 38–69 min per run | `scripts/run_grid.sh`, `results/training/` |
| Probes + controls | ✅ every layer; random-weight control, embedding layer, majority baseline; 95% CIs over games; by turn type; unseen positions; per point; confusions | `bgpt/probe.py`, `results/probes/` |
| Read-out position | ✅ `eot` (proposal) and the next turn's dice (where the model must move), same labels | `--anchor` |
| MLP backup probe | ✅ adds only +0.02–0.04 over linear | `--mlp` |
| Same positions / cross-regime | ✅ each model probed and evaluated on the other regime's games | `scripts/cross_dice.sh`, `analyse_all.sh` |
| Play evaluation | ✅ free generation legality, gnubg agreement, equity loss, loss by token kind | `bgpt/play_eval.py` |
| Constrained decoding | ✅ the model picks among legal turns; vs gnubg and a random legal player | `bgpt/constrained.py` |
| Talk plan | ✅ drafted in the vault (`Final Presentation - Plan.md`) | — |

**Headline results** (2 seeds, mean [min–max]):
- **Behaviour:**
  - test loss 0.77 (random data) / 0.29 (engine data), vs a no-context baseline ≈ 3.6;
  - legal turns 79% [76–81] / 95% [94–95].
- **H1:** probe at the next turn's dice, per-point accuracy, vs untrained:
  - 0.76 [0.75–0.77] vs 0.49 (random data); 0.89 [0.89–0.89] vs 0.59 (engine data);
  - pip R² 0.80 / 0.88 vs 0.00;
  - mine/theirs ≫ absolute (0.56 / 0.70).
  - At `eot`: 0.56 vs 0.50 (random data); 0.74 vs 0.60 (engine data).
- **H2:** constrained decoding on the same engine positions, agreement with gnubg / equity loss:
  - engine model 0.60 / 0.05; random model 0.13 / 0.24; random legal player 0.13 / 0.24.
  - Same-position probes: the engine model's board is equal or better on both regimes' games.
  - On the other regime's games, the random model stays 82% legal; the engine model drops to 70%.

**Lessons logged:**
- One edit briefly broke `bgpt/probe.py` while the pipeline ran. It was fixed within a minute and no results were affected. Core-module edits now go in through an atomic file swap.
- A "just-moved player's frame" probe was dropped: for per-point linear probes it's a fixed relabelling of mine/theirs, and it measured identical.

**Not done (deliberately):** activation editing and the visualisation (stretch goals); the `split`/`split_abs` ablation; the slides and the paper (Aaron's).

**System changes on 2026-12-07:** `matplotlib==3.11.2` added to the project environment. Nothing outside the repo was changed.

---

# PROGRESS: weeks 1–2 foundation

Session: 2026-11-16, an AI agent (Claude Code) working from `Agent Brief - Foundation (Weeks 1-2).md`. All work is in this local git repo. **No remote was created and nothing was pushed.**

**Test status:** `uv run pytest` → **91 passed** (3.4 s), including the gnubg tests (gnubg is installed on this machine).

## Done

| # | Scope item | Status | Where |
|---|---|---|---|
| 1 | Environment: uv + Python 3.12, exact pins, torch MPS confirmed | ✅ `MPS available: True` | `pyproject.toml`, `uv.lock`, `.python-version` |
| 2 | OpenSpiel exploration, with runnable examples | ✅ | `docs/openspiel_notes.md`, `examples/01–04` |
| 3 | GNU Backgammon (time-boxed ~2 h) | ✅ **working** (built from official source, under 15 min); heuristic fallback also implemented | `docs/engine.md`, `scripts/build_gnubg.sh`, `bgpt/gnubg_*.py`, `bgpt/players.py` |
| 4 | Transcript generator: exact board after every turn, manifests, game-level splits | ✅ | `bgpt/generate.py`, `bgpt/splits.py`, `manifests/` |
| 5 | 2–3 candidate tokenisations with encode/decode | ✅ 3 schemes: `hop`, `split`, `split_abs` | `bgpt/tokenizers.py` |
| 6 | Round-trip and OpenSpiel replay tests, incl. edge cases | ✅ doubles, hits, bar entry, bear-off, forced pass, one-die plays, partial doubles, plus negative tests | `tests/` |
| 7 | 5,000-game pilot per regime, measured by script | ✅ random, heuristic and gnubg (0-ply) | `docs/pilot_report.md` (by `scripts/pilot_report.py`) |
| 8 | Decision memo | ✅ 7 decisions + smaller ones; **nothing frozen** | `docs/decisions_needed.md` |
| 9 | Data-loader stub `(input_ids, loss_mask)` | ✅ dice + result masked; configurable | `bgpt/dataloader.py` |
| – | Hand-off docs | ✅ | `README.md`, `docs/WALKTHROUGH.md` (5 exercises), this file |

## Key findings (details in the docs)

- **OpenSpiel follows the standard movement rules.** An independent rules implementation agreed on **all 98,953 turns** of 1,000 random games, including 16,165 doubles (`docs/rules_check_output.txt`).
- **Quirks the code handles:**
  - a double is **two decision nodes** for the same player;
  - action ids have **duplicates** (23.6 ids vs 13.0 distinct plays per decision in random play);
  - the opening roll's **parity** decides who starts;
  - the borne-off count is not exposed;
  - there is a **500-turn cap**, never hit in the pilot (longest game 416 turns).
- **Tokens rebuild every board.** All 15,000 pilot games (1,022,632 turns) were replayed from their tokens under all 3 schemes. Every board and winner matches the saved one (`scripts/replay_all.py`, `docs/replay_check_output.txt`).
- **gnubg works** from Python: 0.05 ms/move at 0-ply after a single-threaded rebuild (the threaded build had a ~12 ms polling floor). It needed 0 fallbacks over 5,000 games and beats the heuristic 88.2% ± 2.0. The heuristic beats random 98.0% ± 0.9.
- **Context length:**
  - random-legal games are ~1.8× longer than engine games;
  - `hop` tokens per game: random mean 611, p95 1,064, max 2,610; gnubg mean 342, max 961;
  - a 1,536 context fits 99.3% of random games and 100% of engine games.
- **Data volume:** 25k games per regime is only **5–21%** of the 100–160M-token rule of thumb. Generation is cheap (5k games in 6–16 s on 8 workers), so the real limit is training compute, which can only be measured once the model exists.
- **Possible confound:** the hop *order* convention differs between regimes (highest-from-point-first in 75.5% of random turns vs 91.0% for gnubg). See decision 8.2.

## Not done / limitations (deliberate, or left for Aaron)

- **Out of scope (Aaron's work):** GPT model, training loop, probes, controls, training runs, report and slides. Only the loader was checked, by building arrays.
- **Full datasets** (25k+ per regime) were not generated: that is week 3, and the size is decision 6.
- **Canonical hop ordering** is not implemented, because it is a tokenisation decision (8.2).
- **gnubg signature:** the source tarball's GPG signature was not verified (no `gpg` here). Its SHA-256 is pinned in `scripts/build_gnubg.sh` instead.
- **PyPI `gnubg` wheel:** not installed (unvetted third-party binary). It is documented as an option in `docs/engine.md` §5.
- **Doubles rule:** the rules check uses positions from random play. It is strong evidence, not a proof, that OpenSpiel's per-half doubles rule never differs from the standard rule.

## Blockers

None.

## Suggested next steps (week 3 onward)

1. Read `docs/WALKTHROUGH.md` and do its 5 exercises (exercise 4 builds your probe-label extractor).
2. Make the decisions in `docs/decisions_needed.md` and log them with dates in `Overview.md` → "Decisions log". Settle tokenisation, context length, hop order and dataset size **before** generating the full datasets.
3. Write the GPT yourself (nanoGPT-style). Feed it `bgpt.dataloader.load_split`, and measure tokens/second on MPS at your chosen context length. That number sets the token budget (decision 6).
4. Generate the full datasets. Use a new seed if the pilots' seed-0 games should stay separate. For example:

   ```bash
   uv run python -m bgpt.generate --regime random --games 200000 --seed 1
   ```

   ```bash
   uv run python -m bgpt.generate --regime gnubg --games 300000 --seed 1
   ```

5. Week-3 milestone from the proposal: the random-weight and embedding-only controls.

## Every system change made in this session

| change | where | how to undo |
|---|---|---|
| Homebrew: installed `glib` 2.90.1 and `pkgconf` 3.0.10 (on request) and `json-c` 0.19 (as a dependency), 12:18 | `/opt/homebrew` | `brew uninstall glib pkgconf json-c` (check nothing else needs them first) |
| Built GNU Backgammon 1.08.003 from the official source (build tree) | `~/.local/opt/gnubg-src/` (54 MB) | `rm -rf ~/.local/opt/gnubg-src` |
| Installed GNU Backgammon (headless, single-threaded, embedded Python 3.12) | `~/.local/opt/gnubg/` (20 MB) | `rm -rf ~/.local/opt/gnubg` |
| gnubg created its preferences folder on first run (empty `backup/`) | `~/.gnubg/` | `rm -rf ~/.gnubg` |
| Downloaded the gnubg source tarball + `.sig`; logs of the first failed in-repo builds | `third_party/gnubg/src/` (git-ignored) | delete the folder |
| Project virtual environment (uv) | `.venv/` (git-ignored) | delete; recreate with `uv sync` |
| Repo-local git identity (`user.name`, `user.email`), because no global git identity is set | `.git/config` only | `git config --local --unset user.name` / `user.email` |

Why gnubg lives outside the repo: libtool cannot build in a path containing spaces, and this project's path has several (`docs/engine.md` §1). Nothing else was installed or changed. Already present and used without changes: Homebrew `readline` 8.3.3, `uv`, `~/.local/bin/python3.12` (3.12.13) and Xcode clang.

## Environment notes

- The machine reports **Apple M5 Pro**, macOS 26.6.2 (arm64). The proposal and brief say M2; nothing here depends on the chip.
- System `python3` is 3.9.6; everything uses the uv venv's 3.12.13.

## Commit log

`git log --oneline` lists every step: skeleton → tokenisers/replay/tests → pilot/scripts → docs.
