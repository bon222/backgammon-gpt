# Model, training, probes and evaluation: a walkthrough for Aaron

Claude drafted these files on 2026-12-07, at your request ("Claude drafts, I own it"). **You have to own them**: be able to explain every line in the talk and in the paper. This tour goes file by file, in the order the data flows. It ends with the choices that were made for you and questions to check yourself.

```
games.jsonl.gz --cache.py--> flat token arrays --train.py + model.py--> checkpoints
checkpoints --probe.py / run_probes.py--> results/probes/*.json  (is the board readable?)
checkpoints --play_eval.py / eval_play.py--> results/play/*.json (does it play legally?)
results/*  --make_figures.py--> results/figures/*.png + results/SUMMARY.md
```

Commands (all from `backgammon-gpt/`):
```bash
uv run python -m bgpt.cache data/random_s1_n200000 data/gnubg_s1_n300000   # ~20 s
bash scripts/run_grid.sh        # 4 training runs, ~50 min each
bash scripts/analyse_all.sh     # probes + play eval for each run, then figures
uv run python scripts/make_figures.py   # rebuild figures/tables from results/ only
```

---

## 1. `bgpt/cache.py`: tokenise once

Training reads every game many times. So each dataset is tokenised once (`hop` scheme) into **one flat `uint8` array** of all games back to back, plus `offsets` (where each game starts).
- Why `uint8`? The vocabulary has 151 tokens, which fits in a byte. That makes it 8× smaller than int64, and there's no padding.
- **Dropped** (counted in `cache_hop_L1536/stats.json`):
  - games longer than 1536 tokens: 0.52% of random games (decision 2);
  - games with no result because they hit the 500-turn cap: 1 gnubg game (decision 8.4).
- `mask[i]` is True when token *i* is graded: not dice, not the result, not `<bos>`. This is the same as `dataloader.load_split`, which a check confirmed is token-for-token identical.

Resulting training data:

| split | random-legal | engine-guided |
|---|---|---|
| train games / tokens | 179,049 / 107.5M | 269,993 / 92.4M |
| val / test games | 9,957 / 9,953 | 15,000 / 14,999 |

## 2. `bgpt/model.py`: the GPT

This is nanoGPT with the proposal's choices. Read it top to bottom; it's about 150 lines.

- **Embeddings.** `tok_emb` says *what* the token is; `pos_emb` says *where* it is. Both are learned and added together. The result is the start of the **residual stream**.
- **`Block`** (×8): `x = x + attn(ln1(x))`, then `x = x + mlp(ln2(x))`.
  - *Pre-LN*: normalise *before* each sub-layer, then **add** the result. The "+ x" path carries information straight through, so 8 layers train stably.
  - *Attention* moves information **between** tokens. *MLP* processes it **at** each token (4× wider, GELU).
- **Causal attention.** `scaled_dot_product_attention(..., is_causal=True)` computes softmax(QKᵀ/√D)·V and masks out the future. Position *t* only sees positions ≤ *t*. `tests/test_model.py::test_causal_no_peeking_at_future_tokens` checks this.
- **Weight tying.** The output layer reuses the token-embedding matrix, as GPT-2 does.
- **Init.** Normal(0, 0.02). Layers that write *into* the residual stream (`proj`) are scaled by 1/√(2·n_layer), so the stream doesn't grow with depth. At init the loss is about ln(151) = 5.02, which means uniform guessing; a test checks this.
- **Loss.** Per-token cross-entropy, averaged only where `loss_mask` is True.
- **`return_resid=True`** returns the residual stream after the embeddings (`resid[0]`) and after each block (`resid[1..8]`). **This is what the probes read.**
- **Size.** d_model 256, 8 layers, 8 heads, context 1536 = **6.75M parameters**, inside the proposal's 5–8M. 0.39M of them are position embeddings.

## 3. `bgpt/train.py`: the training loop

- **Batches with length bucketing** (`make_batches`).
  - Every batch is padded to its longest game, so mixing short and long games wastes compute.
  - So: shuffle, take groups of 4,096 games, sort each group by length, and fill batches up to 16,384 padded tokens. Then shuffle the batch order.
  - Short games give big batches; long games give small ones.
- **Shift by one** (`collate`): the model reads tokens 0..L−2 and predicts tokens 1..L−1. The mask is shifted the same way.
- **The budget is in tokens, not steps.**
  - Each run trains on **90M real (non-padding) tokens**. That's decision 6: equal tokens, not equal games.
  - 90M is just under the gnubg train set (92M), so **neither run repeats data**. The random run sees about 84% of its training data once.
- **Learning rate** (`learning_rate`): linear warm-up over the first 2% of tokens, then cosine decay to 10% of the peak (1e-3).
  - *Warm-up* is there because Adam's early estimates are noisy, so big early steps can wreck a fresh network.
  - *Cosine* gives large steps early and fine steps at the end.
- **AdamW** (`configure_optimizer`): betas (0.9, 0.95), weight decay 0.1 on matrices only. Biases and LayerNorm parameters are not decayed.
- **Gradient clipping at norm 1.0** caps the size of any single update.
- **Outputs.**
  - `ckpt_init.pt`: the weights before training, which is the **random-weight control**;
  - `ckpt_10pct` / `25pct` / `50pct`: snapshots part-way through;
  - `ckpt_final.pt`: the trained model;
  - `metrics.jsonl`: train and val loss, learning rate, speed, about 50 points per run;
  - `config.json`: everything needed to reproduce the run.
- **`--bench`** measures speed and memory.
  - M5 Pro, MPS, fp32: about 36k tokens/s.
  - 16k-token batches use 10.6 GB. 32k-token batches use 32 GB and are no faster.

Sanity checks done before the grid:
- The model memorised one batch (loss 5.0 → 0.008). This shows the model and loss can learn at all.
- A 3M-token smoke run got val loss 5.00 → 2.66.

## 4. `bgpt/probe.py` + `scripts/run_probes.py`: is the board readable?

1. **Collect** (`collect`). Run the model over 2,000 train games and 1,000 test games. At every `eot` token, keep the residual stream at all 9 "layers" (0 = embeddings, 1–8 = after each block).
   - One `eot` = one turn = one board.
   - That gives about 197k train and 96k test positions for random data.
2. **Labels** (`game_labels`). These come from the board saved after that turn, from the view of the **player to move next** (decision 3).
   - `rel11`: per point, 11 classes. Class = clip(signed count, −5, 5) + 5, so 0 = theirs 5+, 5 = empty, 10 = mine 5+ (decision 5).
   - `abs11`: the same, in the absolute X/O frame, for the frame comparison.
   - `rel3`: empty / mine / theirs, the Othello-style baseline.
   - Regression targets: pip difference (mine − theirs), bar mine/theirs, off mine/theirs.
3. **Fit** at each layer separately.
   - Standardise the features using train statistics only.
   - **Logistic regression** (`fit_classifier`) is one `nn.Linear(256 → 24 × K)`: a matrix and a bias, nothing else. *That is what "linear probe" means.* It's trained for 1,500 Adam steps with cosine decay. It's a convex problem, so there's one best fit.
   - **Ridge regression** (`fit_ridge`) is closed-form, for the numeric targets.
4. **Score on test games only.**
   - per-point accuracy;
   - **macro accuracy**: the mean recall over the 11 classes. About half of all points are empty, so plain accuracy flatters the probe;
   - **exact board**: all 24 points right;
   - the same accuracy split by the kind of turn just played (ordinary / hit / bear-off);
   - **95% bootstrap CIs, resampling games**: positions from one game aren't independent.
5. **Baselines** (`majority_baselines`): always predict each point's most common class. Any probe must beat this.

**The controls** (Hewitt & Liang's point: a probe can learn the task itself):
- **Random-weight control:** the *same* probes on `ckpt_init.pt`. It has the same architecture, inputs and positions; only training differs.
- **Embedding-only control:** layer 0 of the *trained* model.
- H1 says the trained model's later layers beat both by a clear margin.

Already measured, for the random-weight control on random data: per-point accuracy about 0.49 at every layer, pip R² about 0. That's the floor.

## 5. `bgpt/play_eval.py` + `scripts/eval_play.py`: does it play?

- **Sample turns.** Pick 5 turns from each of 400 test games (2,000 turns). Rebuild the exact OpenSpiel state before each one by replaying the stored actions.
- **Generate.** Feed the model the true prefix up to and including that turn's dice (`… eot X d6 d4`) and let it write tokens until `eot`.
  - *Greedy* takes the most likely token; *sampled* draws from the distribution at temperature 1.
  - Batched, with right-padding. A test confirms that batching doesn't change the output; causal attention is why padding *after* a row is harmless.
- **Legal** (`check_turn`). The generated hops must be **one complete legal turn**, played in that order through OpenSpiel's legal actions.
  - That enforces every rule: both dice when possible, the larger die, bar first, bearing off.
  - A turn that stops early, has a hop too many, or says `pass` when a move exists is **illegal**. Tests cover each case.
- **Engine agreement.** The model's resulting board equals gnubg 0-ply's best move.
- **Equity loss.** In gnubg's evaluation, how much worse the model's position is than gnubg's choice (legal moves only).
  - Equity after a move = −(the opponent's equity, now on roll).
  - Bearing off the last checker counts as +1. That's cubeless, and ignores gammons.
- **Loss by token kind** (`loss_by_kind`): held-out cross-entropy on move, eot, pass and player tokens separately.
- **No-context baseline** (`unigram_baseline`): predict each graded token from its overall frequency. It measures 3.64 nats on random data; the untrained model measures 5.00.

## 6. `scripts/make_figures.py`: figures only from saved results

It reads `results/probes`, `results/play` and the training logs, which it copies to `results/training/` so the figures rebuild without the large checkpoints. It writes `results/figures/*.png` and `results/SUMMARY.md`.

| figure | shows |
|---|---|
| `fig_probe_acc.png` | **The headline (H1).** Per-point accuracy by layer: trained (band = seed range) vs random-weight control vs majority baseline, one panel per data regime |
| `fig_probe_macro.png` | The same, macro accuracy |
| `fig_pip_r2.png` | Pip-difference R² by layer |
| `fig_frames.png` | Mine/theirs vs absolute frame (Nanda's question) |
| `fig_by_type.png` | Best-layer accuracy after ordinary / hit / bear-off turns, 95% CIs |
| `fig_loss.png` | Validation loss curves, with the no-context baseline |

## 7. Choices made for you (change them if you disagree)

| choice | value | why / how to defend it |
|---|---|---|
| model size | d 256, 8 layers, 8 heads | 6.75M parameters, inside the proposal's 5–8M; one fixed architecture for all runs |
| context | 1536 | decision 2 |
| token budget per run | 90M | about 50 min per run; no data repeated; equal across regimes (decision 6). Near the ~100M "20 tokens/param" heuristic |
| batch | ≤16,384 padded tokens | the fastest size measured, at 10.6 GB |
| learning rate | 1e-3 peak, 2% warm-up, cosine to 1e-4 | standard for ~10M-parameter GPTs (nanoGPT's small configs) |
| AdamW | β (0.9, 0.95), wd 0.1, clip 1.0 | nanoGPT / GPT-2 defaults |
| dropout | 0 | far more data than parameters; no repeats, so no overfitting risk |
| precision | fp32 | MPS mixed precision was not tested; fp32 avoids numerical surprises |
| probe data | 2,000 train / 1,000 test games | about 200k / 100k positions: plenty for 256-dimensional linear probes |
| probe optimiser | 1,500 Adam steps, lr 1e-2 → 0, wd 1e-4 | converges; checked on synthetic data |
| play eval | 400 test games × 5 turns, greedy + T=1 | about 2,000 turns gives CIs of roughly ±2 points |
| seeds | model seeds 0 and 1, the same seed-1 datasets | the 2×2 grid varies the training data and the initialisation |

## 8. Questions to check you own it (answer them out loud before the talk)

1. In `Block.forward`, what would break if you wrote `x = self.attn(self.ln1(x))` (no `x +`)?
2. Why can the probe read anything from `resid[0]` at an `eot` token? What information does the embedding layer have there? (Hint: position.)
3. `tests/test_model.py::test_causal_no_peeking_at_future_tokens` changes token 10. Why must positions 0–9 be unchanged, but not 10 onward?
4. Why is the training budget counted in *tokens*, and what would go wrong for H2 if both regimes got 25k games each?
5. The random-weight control gets about 0.49 per-point accuracy. Why isn't that 1/11? (Hint: the majority baseline.)
6. Why is the bootstrap over **games**, not positions?
7. A model writes `13/8 eot` with dice 6-5. Name two ways that could be illegal.
8. Why might the probe read the board better in the mine/theirs frame than the absolute frame, given how the tokens are written?
9. If the trained model's probe accuracy peaks at layer 5 and drops at layer 8, what story would you tell?
10. What would it mean if the random-weight control were *as good* as the trained model?

## 9. What AI wrote, for the paper's AI-use statement

- **2026-11-16 (Claude Code):** the weeks 1–2 foundation. That's game generation, the gnubg build and oracle, the tokenisers, replay tests, the pilot report and the decision memo. See `PROGRESS.md`.
- **2026-12-07 (Claude Code, at Aaron's request, given one week left):**
  - `bgpt/cache.py`, `model.py`, `train.py`, `probe.py`, `play_eval.py`;
  - `scripts/run_grid.sh`, `run_probes.py`, `eval_play.py`, `make_figures.py`, `analyse_all.sh`;
  - `tests/test_model.py`, `test_probe.py`, `test_play_eval.py`;
  - this document.
- **Aaron:** the research question, the proposal and its design; freezing all decisions (2026-12-07); reviewing and owning the code; interpreting the results; the paper and the talk.
