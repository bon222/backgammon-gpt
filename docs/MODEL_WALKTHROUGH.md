# Model, training, probes and evaluation: a walkthrough for Aaron

> Author: Aaron Herbert. AI-generated: explainer written by Claude Code (Anthropic) for Aaron, 2026-12-07 onward; §9 is the AI-use log. See AUTHORSHIP.md.

Claude drafted these files on 2026-12-07, at your request ("Claude drafts, I own it"). **You have to own them**: be able to explain every line in the talk and in the paper. This tour goes file by file, in the order the data flows. It ends with the choices that were made for you and questions to check yourself. (§5c, the causal test, was added on 2026-12-08.)

```
games.jsonl.gz --cache.py--> flat token arrays --train.py + model.py--> checkpoints
checkpoints --probe.py / run_probes.py--> results/probes/*.json  (is the board readable?)
checkpoints --play_eval.py / eval_play.py--> results/play/*.json (does it play legally?)
checkpoints --intervene.py / eval_intervene.py--> results/intervene/*.json (does it USE the board?)
results/*  --make_figures.py--> results/figures/*.png + results/SUMMARY.md
```

Commands (all from `backgammon-gpt/`):
```bash
uv run python -m bgpt.cache data/random_s1_n200000 data/gnubg_s1_n300000   # ~20 s
bash scripts/run_grid.sh        # 4 training runs, ~50 min each
bash scripts/analyse_all.sh     # probes + play eval for each run, then figures
bash scripts/intervene_all.sh   # causal edits of the probed board, 2 runs at a time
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

**Where to read the board** (`--anchor`, added after the first results):
- **`eot`** reads the board at the eot token that ends turn *t*. That's the proposal's choice, and the default.
- **`dice`** reads the same board (same labels) at the low-die token of turn *t*+1, three tokens later (`eot X d6 d4`). The last turn of a game has no next turn, so it's dropped.
- Why it matters: at `eot` the next token is just X or O, which alternates, so the model doesn't *need* the board there. At the dice token, the next token is the first hop of a move, which needs the board.
- First result (random data, seed 0, best layer):

  | | dice | eot | untrained (dice) |
  |---|---|---|---|
  | per-point accuracy | 0.745 | 0.550 | 0.494 |
  | pip R² | 0.78 | 0.19 | 0.00 |

  The board is **computed where it's used**, in the late layers (5–8), and in the **mine/theirs** frame: 0.745, against 0.558 in the absolute frame.
- `tests/test_probe.py::test_dice_anchor_reads_the_next_turns_low_die` checks the positions with a fake model whose "activations" are the token ids.

**Which relative frame?** Decision 3 left open whether "mine" should be the player to move next or the player who just moved.
- For per-point linear probes this **doesn't matter**. One frame is a fixed relabelling of the other: point *k* ↔ 25−*k*, sign flipped. It's the same for every position, and a separate linear probe per point is blind to it.
- Measured once to confirm: identical accuracies (0.550 = 0.550 at eot, 0.745 = 0.745 at dice).
- Only **relative vs absolute** is a real test, because that mapping depends on who is to move. So `prev11` was dropped as a probe target.

**The MLP backup probe** (`--mlp`, `fit_mlp_classifier`):
- One hidden layer (256 → 512 → GELU → 24 × 11), for the main target only.
- It exists because "not linearly decodable" ≠ "not represented".
- It's more powerful, so it also learns more from the controls. **Only the gap between trained model and control counts.**
- A test shows it solves an XOR target that the linear probe can't.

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

## 5b. `bgpt/constrained.py` + `scripts/eval_constrained.py`: move quality with legality guaranteed

Free generation mixes two skills: knowing the rules and choosing well. Constrained decoding removes the first.
1. **List every distinct legal full turn** (`enumerate_turns`).
   - On a double it recurses through OpenSpiel's second decision node.
   - It keeps every playable hop order of each turn.
2. **Score each turn** by the model's probability of writing it: `log P(hops…, eot | game so far)`, summed over hop orders (`logsumexp`). Done in `sequence_logprobs`.
3. **The model picks the most probable legal turn.** Compare that pick with gnubg 0-ply's best move (agreement) and its equity loss.
4. **Reference: a uniform-random legal player.** Its agreement is the mean of 1/(number of legal turns); its equity loss is the mean loss over all legal turns.

Only real decisions (at least 2 distinct legal turns) are counted. Every model is scored on **both** regimes' test positions (`scripts/constrained_all.sh`), so H2 compares the two models on the same positions.

Also reported: `legal_mass`, the model's total probability on legal turns.

## 5c. `bgpt/intervene.py` + `scripts/eval_intervene.py`: does the model *use* the board?

A probe shows the board can be **read**. It doesn't show the model **uses** it: the information could be a by-product. So this step **writes** to the board and watches the move.

1. **Fit one rel11 probe per layer** at the decision point (the low-die token), on the same 2,000 training games as §4 (`fit_probes`). They're cached in `runs/<run>/probes_dice_rel11_final.pt`.
2. **Take the §5 test turns.** Run the model cleanly to get its first-hop distribution (`anchor_probs`, which is `GPT.forward` written out so one token's residual stream can be replaced after any block).
3. **Pick one point to edit** (`select`). Points are mover-relative, so probe point *p* is the *p* in a hop token such as `13/8`.
   - **remove:** the start of the model's favourite first hop, set mine → empty. Hops from there should drop.
   - **add:** an empty point from which both dice could be played, set empty → mine 2. Hops from there should appear.
   - **block:** where the favourite hop lands, set → theirs 2. Two enemy checkers block a point, so hops landing there should drop.
4. **Edit** (`probe_edit`, after Li et al. 2023). Nudge the activation by gradient descent on the probe's own loss until the probe reads the target class at *p* (≥ 90%) **and its old reading at the other 23 points**. Stop at the first step that works, so the edit is as small as this method finds.
   - **onward** mode repeats this at every layer from L to 8, with each layer's probe, so later layers can't rebuild the old board from the move history. **single** edits one layer.
   - **x2** doubles the edit (a dose check).
5. **Control: a random edit of exactly the same size** (`random_like`), at the same token and layers. If the probe edit moves the prediction as the edited board says and the random edit doesn't, the probe found a direction the model uses.
6. **Measure** P(first hop starts at / lands on *p*), before and after (`metric`). Also logged: whether the probe reads the target after the edit, how many *other* points its reading changed, and the edit's size relative to the activation.

Only the decision token is edited, and earlier tokens still carry the old board. The model can read it from them by attention, so these effects are a **lower bound** on how much the model relies on the board.

**Four-token edit (`--span 4`, added 2026-12-10).** The same edit is also made at the three tokens before the low die: the eot that ends turn *t*, and turn *t+1*'s player and high-die tokens. All four follow the same board. Each token gets its own probes, fitted at that offset (`OFFSETS` in `bgpt/probe.py`). This tests whether the model rebuilds the old board from those nearby tokens. At 90M (seed 0), one-token block was barely more specific than a random edit, and four tokens made it clearly specific at the best start layer; remove and add didn't change. At 270M (headline, 2 seeds), one token is already specific for all three edits: four tokens move the means by at most 0.05, and the gap to the random edit stays about the same. So the better-trained model reads the board for its move mostly at the decision point. Run: `scripts/span4_all.sh` (90M, seed 0); `scripts/long_extra.sh` (270M, both seeds).

## 5d. Checks added 2026-12-10/11 (no new scope)

- **`scripts/loss_floor.py`: the best possible test loss.** A perfect model of the data-generating player pays ln(number of distinct legal plays) at each decision, plus ln 2 per game for who starts. gnubg 0-ply is deterministic, so its move floor is 0. The script reports the floor per move token and per graded token, on the same 3,000 test games as the test loss. Move-token loss is the headline: player and eot tokens are nearly free and make up about half of the graded tokens.
- **`scripts/seed1_cross.sh`:** seed 1 probed and played on the other data's games, so the same-positions comparison has two seeds.
- **`scripts/scale_all.sh` and `scripts/long_all.sh`: the scale check.**
  - `big_<regime>_seed0`: width 384, 14.8M params, 270M tokens (one seed).
  - `long_<regime>_seed{0,1}`: the same small model as the main runs, trained on 270M tokens (a control that separates training length from width). Seed 1 (`SEED=1 CKPTS=final`) is analysed at the final checkpoint only.
  - Both repeat the training data about 3 times. Validation loss tracks train loss, and never-seen test positions score the same as all positions, so neither overfits.
  - **Headline (Aaron's decision, 13 Dec):** the `long_*` runs are the headline, because they are the better-trained models and have 2 seeds. `scripts/long_extra.sh` gave them the full scope of the 90M runs, on both seeds (several 90M analyses were seed 0 only): the one- and four-token causal edits, probes at end of turn and at the decision point through training (init, 10/25/50%, final), the MLP probe, the untrained controls, end-of-turn probes and move quality on the other data's games, and the untrained model's move quality.
  - `make_figures.py` fills the main tables and figures from the headline runs (`--headline 270M`, the default). `--headline 90M` writes the same for the 90M runs to `results/SUMMARY_90M.md` and `results/figures_90M/`. Both include the scale section, which compares 90M, 270M and the bigger model.

## 6. `scripts/make_figures.py`: figures only from saved results

It reads `results/probes`, `results/play` and the training logs, which it copies to `results/training/` so the figures rebuild without the large checkpoints. It writes `results/figures/*.png` and `results/SUMMARY.md` for the headline runs (270M tokens); `--headline 90M` writes `results/figures_90M/` and `results/SUMMARY_90M.md`.

| figure | shows |
|---|---|
| `fig_probe_acc.png` | **The headline (H1).** Per-point accuracy by layer: trained (band = seed range) vs random-weight control vs majority baseline, one panel per data regime |
| `fig_probe_macro.png` | The same, macro accuracy |
| `fig_pip_r2.png` | Pip-difference R² by layer |
| `fig_frames.png` | Mine/theirs vs absolute frame (Nanda's question) |
| `fig_by_type.png` | Best-layer accuracy after ordinary / hit / bear-off turns, 95% CIs |
| `fig_loss.png` | Validation loss curves, with the no-context baseline |
| `fig_anchor.png` | **Where the board is readable:** eot vs the next turn's dice, trained vs control |
| `fig_h2_moves.png` | **H2:** constrained-decoding agreement with gnubg and equity loss, both models on both regimes' positions, vs a random legal player |
| `fig_per_point.png` | Accuracy for each of the 24 points (seed 0) |
| `fig_dynamics.png` | Probe accuracy at 0/10/25/50/100% of training, next to the loss curve |
| `*_dice.png` | Every probe figure again, read at the next turn's dice |
| `fig_intervene.png` | **Causal test:** P(first hop from / to the edited point) by start layer; probe edit vs a random edit of the same size vs no edit |
| `fig_intervene_single.png`, `fig_intervene_x2.png` | The same, editing one layer only, and with edits twice as large |
| `fig_intervene_span4.png` | The causal test editing four tokens instead of one (both seeds at 270M; seed 0 at 90M) |
| `fig_same_positions_dice.png` | **H2 board, fair comparison:** both models probed on the same test games, both seeds |
| `fig_scale.png` | **Scale check:** small 90M vs small 270M vs big 270M on four headline numbers, with the loss floor |
| `fig_scale_dynamics.png` | Board read-out and validation loss during training, all six scale-check runs |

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
| intervention edit | Adam, lr 0.02 in the probe's standardised space, ≤300 steps, stop at ≥90% on the target with the other 23 points unchanged | the smallest change this method finds that makes the probe read the edited board; the random control has the same size |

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
11. The same board is much more readable at the next turn's dice token than at `eot`. Why might a next-token predictor build the board *there* and not earlier? What does that say about "the model has a world model"?
12. Why is constrained decoding a fairer test of H2 than the free-generation legal rate? What does the random legal player's number tell you?
13. Why do the two relative frames (next mover vs just moved) give exactly the same probe accuracy, while relative vs absolute differ?
14. Why is a random edit *of the same size* the right control for a probe edit? What would a bigger random edit fail to rule out?
15. The intervention only edits the decision token. Why does that make the measured effect a lower bound? What else would you edit?

## 9. What AI wrote, for the paper's AI-use statement

- **2026-11-16 (Claude Code):** the weeks 1–2 foundation. That's game generation, the gnubg build and oracle, the tokenisers, replay tests, the pilot report and the decision memo. See `PROGRESS.md`.
- **2026-12-07 (Claude Code, at Aaron's request, given one week left):**
  - `bgpt/cache.py`, `model.py`, `train.py`, `probe.py`, `play_eval.py`;
  - `scripts/run_grid.sh`, `run_probes.py`, `eval_play.py`, `make_figures.py`, `analyse_all.sh`;
  - later the same day: `bgpt/constrained.py`, `scripts/eval_constrained.py`, `constrained_all.sh`, `dice_all.sh`, the `--anchor` and `--mlp` options, and the seen/unseen and per-point metrics;
  - `tests/test_model.py`, `test_probe.py`, `test_play_eval.py`, `test_constrained.py`;
  - this document.
- **2026-12-08 (Claude Code):** the causal-intervention stretch goal: `bgpt/intervene.py`, `scripts/eval_intervene.py`, `intervene_all.sh`, `tests/test_intervene.py`, and its figures and SUMMARY section.
- **2026-12-10/11 (Claude Code, overnight, at Aaron's request to tighten the existing results without new scope):**
  - `scripts/loss_floor.py`, `seed1_cross.sh`, `span4_all.sh`, `scale_all.sh`, `long_all.sh`;
  - the `--span 4` option in `bgpt/intervene.py` and `scripts/eval_intervene.py`, `OFFSETS` in `bgpt/probe.py`, and their tests;
  - the new `make_figures.py` sections: the loss floor, the move-token headline loss, the four-token table, the scale tables and figures;
  - running every job (including seed 1 of the 3×-training control, 11 Dec), and drafting the results write-ups.
  - Aaron decided to make move-token loss the headline loss (11 Dec).
- **2026-12-13 (Claude Code, at Aaron's request):** `scripts/long_extra.sh` (the missing analyses on the 270M runs) and the `--headline` option in `make_figures.py`. Aaron decided the 270M runs are the headline (13 Dec). Claude also wrote a talk-prep page (a private web page, not in this repo) whose numbers are all filled in from the files in `results/`.
- **2026-12-13/14 (Claude Code, at Aaron's request):** a narrated explainer video (`Backgammon GPT - explainer video.mp4`, outside this repo) following one test position from tokens to probe to causal edit. Then the final talk deck, `Backgammon GPT - Final Presentation.pptx` (outside this repo, 14 Dec): Aaron set the story and what each slide shows; Claude drew the slides, pictures and charts and wrote the speaker notes, with every number taken from `results/`.
- **2026-12-16 (Claude Code, at Aaron's request):** the final report (`report/`, from the course's IEEE LaTeX template), `scripts/make_dataset_figure.py`, the author headers on every file, `AUTHORSHIP.md`, `PROMPTS.md`, `requirements.txt`, the rewritten README, and two small robustness fixes found while testing the README steps (the evaluation scripts now cap the number of sampled games at what a split holds, and accept a relative `--out` folder; results are unchanged). It also added one trained checkpoint (`checkpoints/long_random_seed0/`) so the README can show the model working on fresh games.
- **Aaron:** the research question, the proposal and its design; freezing all decisions (2026-12-07); reviewing and owning the code; interpreting the results; the talk; the content and final check of the report.
