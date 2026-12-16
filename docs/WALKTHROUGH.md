# Walkthrough: how the data side of Backgammon GPT works

> Author: Aaron Herbert. AI-generated: explainer written by Claude Code (Anthropic) for Aaron on 2026-11-16. See AUTHORSHIP.md.

This is a plain-English tour for the person who has to own this code: you. Read it with the code open. At the end there are exercises to check you really understand it. **Do them before building the model on top.**

Contents:
1. The big picture
2. Three ideas you need first
3. File by file (what each does and why)
4. One game traced into tokens and back
5. How the tests protect you
6. Exercises

---

## 1. The big picture

```
OpenSpiel game engine ──► players choose moves ──► generate.py writes one record per game
   (rules, dice)            (random / heuristic /        {turns: [player, dice, hops, board-after], winner}
                             gnubg)                              │
                                                                 ▼
                                          tokenizers.py: record ──► tokens ──► ids  (what the GPT sees)
                                                                 │
                     replay.py: ids ──► decode ──► replay in OpenSpiel ──► boards == saved boards?  (tests)
                                                                 │
                                          dataloader.py: split ──► (input_ids, loss_mask)  ──► YOUR training code
                                          saved boards           ──► YOUR probe labels
```

- The model only ever sees **tokens**: player, dice and checker moves.
- The **boards** are saved separately. They are only *answer keys* for the probes.
- The replay test proves that the tokens contain enough information to rebuild every board exactly. That is what makes "can the model recover the board?" a fair question.

## 2. Three ideas you need first

### 2a. Two ways to number the points

OpenSpiel numbers the 24 points **0..23**, the same for both players ("absolute").
- X (player 0) moves 0 → 23.
- O (player 1) moves 23 → 0.

Backgammon players instead use **mover-relative** numbers: each player counts **24 → 1** towards their own home (home = 1..6). The same physical point therefore has two names:

| OpenSpiel index | X calls it | O calls it |
|---|---|---|
| 0 | 24 | 1 |
| 5 | 19 | 6 |
| 23 | 1 | 24 |

The formulas are X: point = 24 − index; O: point = index + 1 (`bgpt/board.py: index_to_point`). We also use **25 = bar** and **0 = off**.

### 2b. A "hop" and a "turn"

- **Hop:** one checker moving by one die, written `[from, to]` in mover-relative numbers. `[13, 8]` is an ordinary move, `[25, 20]` enters from the bar, `[3, 0]` bears off.
- **Turn:** one dice roll. That is **0 hops** (pass: nothing is legal), 1 hop (only one die playable), 2 hops (normal), or up to 4 hops (a double).

OpenSpiel splits a double into **two decisions** by the same player, two hops each. So one turn = 1 or 2 OpenSpiel actions. This is the single most important quirk; `generate.py` and `replay.py` both loop `while the same player is still to move`.

### 2c. Seeds make everything reproducible

Game *i* of a dataset with seed *S* uses the game seed `S*1,000,000 + i`. That seed feeds **two separate random generators**:
- one for the dice;
- one for the players' choices.

So:
- the same command always writes byte-identical data, whatever the number of workers (a test checks this);
- changing the player does not change the dice sequence of game *i*.

## 3. File by file

### `bgpt/` (the package)

| file | what it does | why it exists |
|---|---|---|
| `board.py` | `read_board(state)`: the exact board as `{"x":[24], "o":[24], "bar":[x,o], "off":[x,o]}`. `to_relative(board, p)`: the same board as mine/theirs from `p`'s view. Also `signed_counts`, `pip_count`, `check_board` | Boards are stored in ONE absolute format, so both probe frames (decision 3) can be derived later without regenerating anything |
| `moves.py` | `action_to_hops`: OpenSpiel action → hops. `find_action_for_hops`: hops → the legal action that plays them (used by replay and gnubg). `apply_hop`: moves a checker on a Python board and reports hits. Also the dice table (`CHANCE_OUTCOME_DICE`) | OpenSpiel's action ids are an internal code (`docs/openspiel_notes.md` §2); hops are the human/backgammon view. This file is the translator between the two |
| `players.py` | `RandomPlayer`, `HeuristicPlayer`, `GnubgPlayer`, all with `choose(state, board, dice, rng) -> action`. `distinct_plays` removes OpenSpiel's duplicate action ids | The data regimes. The heuristic is the documented fallback engine (`docs/engine.md`) |
| `gnubg_server.py` | Runs **inside** GNU Backgammon; answers "best move for this board and dice?" over stdin/stdout | gnubg's Python only exists inside the gnubg program, so we talk to it as a separate process |
| `gnubg_oracle.py` | Starts that process and converts our board to gnubg's format | Keeps all gnubg details in one place |
| `generate.py` | `play_game` plays one game and records each turn plus the board after it. `generate` runs many games in parallel and writes `games.jsonl.gz`, `manifest.json` and `splits.json` | The dataset. Every turn's board is **cross-checked** between our Python bookkeeping and OpenSpiel; any mismatch stops generation |
| `splits.py` | Shuffles game indices with a seed and cuts 90/5/5 | Splitting by **game** means no game is split across train and test |
| `tokenizers.py` | Three candidate schemes (`hop`, `split`, `split_abs`) with `encode`/`decode`. Shared tokens: `X O d1..d6 pass eot win_x win_o no_result <pad> <bos> <eos>` | You choose the scheme (decision 1). They share one turn layout, so only the hop spelling differs |
| `replay.py` | `replay(decoded)` re-plays decoded turns in OpenSpiel and returns every board; it raises `ReplayError` on anything illegal | The proof that tokens → boards is exact |
| `dataloader.py` | `load_split(dataset, "train", scheme, max_len)` returns padded `input_ids` and `loss_mask` (dice + result masked) | The hand-off point to your training code. Read its docstring for the one-position shift |

### `scripts/`
- `pilot_report.py` → `docs/pilot_report.md`: **every** number in that report is computed by this script.
- `engine_match.py` → `docs/engine_strength.md`.
- `build_gnubg.sh`: builds gnubg.
- `make_samples.py` → `samples/`.
- `trace_game.py`: §4 below.

### `examples/`
Four small scripts that show OpenSpiel's behaviour directly. `04_rules_check.py` compares OpenSpiel against an independent implementation of the rules.

### `tests/`
91 tests (see §5).

### Data on disk
- `data/<regime>_s<seed>_n<games>/` holds `games.jsonl.gz` (one JSON per game per line), `manifest.json` and `splits.json`. It is git-ignored; regenerate it with the README commands.
- `manifests/` holds the committed copies of the manifests.
- `samples/` holds 3 games per regime, as JSON and as tokens.

## 4. One game traced into tokens and back

Output of `uv run python scripts/trace_game.py` (the first game of `samples/gnubg_games.json`, scheme `hop`):

```
STEP 1  stored record: gnubg_s0_n5000-000000, 41 turns, winner o
  o rolls [4, 2]: hops [[8, 4], [6, 4]] hits [False, False] (OpenSpiel actions [137])
     board after: X[0:2 11:5 16:3 18:5] O[3:2 5:4 7:2 12:5 23:2] bar=[0, 0] off=[0, 0]
  x rolls [6, 3]: hops [[24, 18], [18, 15]] hits [False, False] (OpenSpiel actions [156])
     board after: X[0:1 9:1 11:5 16:3 18:5] O[3:2 5:4 7:2 12:5 23:2] bar=[0, 0] off=[0, 0]
  o rolls [5, 2]: hops [[13, 8], [24, 22]] hits [False, False] (OpenSpiel actions [610])
     board after: X[0:1 9:1 11:5 16:3 18:5] O[3:2 5:4 7:3 12:4 21:1 23:1] bar=[0, 0] off=[0, 0]
  x rolls [3, 3]: hops [[8, 5], [8, 5], [6, 3], [6, 3]] hits [False, False, True, False] (OpenSpiel actions [432, 486])
     board after: X[0:1 9:1 11:5 16:1 18:3 19:2 21:2] O[3:2 5:4 7:3 12:4 23:1] bar=[0, 1] off=[0, 0]

STEP 2  tokens (scheme 'hop', 263 tokens in the whole game; first 4 turns):
  <bos> O d4 d2 8/4 6/4 eot X d6 d3 24/18 18/15 eot O d5 d2 13/8 24/22 eot X d3 d3 8/5 8/5 6/3 6/3 eot ...
  ... O d6 d3 1/off 1/off eot win_o <eos>

STEP 3  token ids (what the model sees), vocab size 151:
  1 4 8 6 121 131 12 3 10 7 27 60 12 4 9 6 92 23 12 3 7 7 120 120 132 132 12 ...

STEP 4  decode(ids) gives back the turns (player, dice, hops):
  {'player': 'o', 'dice': [4, 2], 'hops': [[8, 4], [6, 4]]}
  {'player': 'x', 'dice': [6, 3], 'hops': [[24, 18], [18, 15]]}
  {'player': 'o', 'dice': [5, 2], 'hops': [[13, 8], [24, 22]]}
  {'player': 'x', 'dice': [3, 3], 'hops': [[8, 5], [8, 5], [6, 3], [6, 3]]}
  identical to the stored turns for ALL 41 turns: True

STEP 5  replay the decoded hops through OpenSpiel and compare every board:
  turn 0: replayed == saved: True
  turn 1: replayed == saved: True
  turn 2: replayed == saved: True
  turn 3: replayed == saved: True
  all 41 boards identical: True; winner o

STEP 6  the probe label after turn 3, seen by the player to move next (o):
  mine   (my points 1..24): [0, 0, 0, 2, 0, 4, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
  theirs (same points)    : [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 5, 0, 0, 0, 0, 1, 0, 3, 2, 0, 2, 0, 0]
  bar [1, 0] off [0, 0]  pip counts X=146 O=157
```

How to read it:

- **Step 1, the stored record.**
  - O won the opening roll with 4-2 and played gnubg's standard `8/4 6/4` (making its 4-point). O's 4-point is OpenSpiel index 3, so the board shows `O[3:2 …]`.
  - X answered 6-3 by running one back checker `24/18/15`, i.e. two hops by the same checker.
  - O played `13/8 24/22`. That left a single O checker (a *blot*) on O's 22-point = index 21.
  - X rolled **3-3**: four hops in **two** OpenSpiel actions (`[432, 486]`). The third hop `6/3` lands on X's 3-point. That is index 24 − 3 = 21, exactly O's blot, so `hits` is `True` for that hop and O now has a checker on the bar (`bar=[0, 1]`).
- **Step 2, the tokens.**
  - Each turn is `player d_high d_low hops… eot`.
  - Nothing in the tokens says "hit". The model has to work out that `6/3` hit, because it remembers that O left a blot on that exact point two turns earlier. **That is the board-tracking ability the probes test.**
  - The last turn is O bearing off (`1/off 1/off`), then the result token `win_o`.
- **Step 3, the ids.** These are just positions in the vocabulary list (`<pad>`=0, `<bos>`=1, `X`=3, `O`=4, `d1`…`d6`=5…10, `eot`=12, then the 135 hop tokens). This is all the GPT sees.
- **Step 4, decoding.** It reverses step 2 exactly, for all 41 turns.
- **Step 5, replay.**
  - **Why it exists.** Step 4 only shows that ids → turns loses nothing. Step 5 shows that the turns *alone* fix every board. If that were false, the probes would be asking the model for information it never received.
  - **What it is given.** Only the decoded turns (player, dice, hops) and the winner. It never sees the saved boards, the hit flags or the stored OpenSpiel action ids, and OpenSpiel, not our own Python code, applies the rules.
  - **The loop** (`bgpt/replay.py`), starting from a fresh game, for each turn:
    1. *Dice.* OpenSpiel's dice are a chance node, so replay chooses the outcome with these dice (`dice_to_outcome`). On turn 0 the outcome's parity also decides who starts, so it picks one that makes the recorded player the starter.
    2. *Whose turn.* It checks that OpenSpiel agrees the recorded player is to move.
    3. *Hops to actions.* `find_action_for_hops` searches the legal actions for one that plays the next hops and returns `(action, k)`, where k is how many hops it used. Replay applies it and drops those k hops. While the same player is still to move, it repeats.
    4. *Compare.* It reads OpenSpiel's board and compares it with the saved one: an exact dict match on all 24 points for both sides, plus bar and off.
  - **Turn 3 (X, 3-3), worked through.** The hops are `8/5 8/5 6/3 6/3`. The first decision node matches `8/5 8/5` (action 432, k = 2). OpenSpiel asks X again, which matches `6/3 6/3` (action 486, k = 2). No hops are left. Nobody told OpenSpiel about the hit: its own rules sent O's blot to the bar. That is the point: the hit is not written in the tokens, but the tokens decide it.
  - **Could replay play the game differently?** It makes no choices of its own: the dice and hops are given. The only freedom is which action id to use when several play the same hops, and those duplicates have identical effects. The board comparison after every turn would catch the first divergence anyway. `scripts/replay_all.py` replays all 15,000 pilot games under all 3 schemes. Every board and winner matches, and replay even picks the original action id at all 1,164,783 decision nodes (`docs/replay_check_output.txt`).
  - **The end checks.** The game must be over exactly when the transcript ends, and the winner must match. Any mismatch raises `ReplayError`: a hop with no legal action, the wrong player, hops left over, or the game ending early or late. The "teeth" tests in `tests/test_replay.py` show each of these failures firing.
- **Step 6, one probe label.**
  - **What it is.** Later, your model reads the tokens up to the 4th `eot`, and you record its hidden vector there. The probe's job is to predict this board from that vector. One `(activation at eot, label)` pair per turn is the probe's training data. Exercise 4 builds the extractor.
  - **Whose view.** After X's turn, O moves next, so the label is drawn from O's view: "mine" = O and "theirs" = X. Decision 3 explains why the player to move next is the headline frame.
  - **How to read it.** List position i is O's point i + 1. The first entry is O's 1-point, deepest in O's home board, and the last is O's 24-point, where O's back checkers start. O's point p is the same physical point as X's point 25 − p.
    - `mine`: 2 on O's 4-point, 4 on the 6, 3 on the 8, 4 on the 13 and 1 on the 24, which is 14 checkers. The 15th is on the bar.
    - `theirs`: X's checkers, but numbered from O's side. For example, `theirs[21] = 2` is O's 22-point = X's 3-point, the point X just made by hitting with `6/3 6/3`.
    - `bar [1, 0]` and `off [0, 0]` are `[mine, theirs]`, so they are swapped relative to the absolute board's `[x, o]` order: the saved board says `bar=[0, 1]`.
    - Pip counts: O = 4×2 + 6×4 + 8×3 + 13×4 + 24×1 + 25×1 (bar) = 157.
  - **Other frames.** `to_relative(board, 0)` gives X's view of the same position, and `signed_counts(board)` gives the absolute frame (decision 3).

Try `--scheme split_abs` or `--turns 10` to see the other schemes and more of the game.

## 5. How the tests protect you

Run `uv run pytest` (91 tests, about 4 s). What each file guards:

| test file | guards against |
|---|---|
| `test_openspiel_facts.py` | An OpenSpiel upgrade silently changing the dice table, the opening-roll parity, the action encoding, pass = 1351 or doubles = 2 actions |
| `test_board.py` | Mixing up the two numbering systems (the classic off-by-one / mirror-image bug) |
| `test_tokenizers.py` | encode/decode not being exact inverses; malformed sequences being accepted; vocab gaps. Includes a hand-written "golden" example per scheme |
| `test_replay.py` | Tokens that lose board information; edge cases (4-hop doubles, hits, bar entry, bear-off, forced pass, one-die plays, partial doubles). Also "teeth" tests showing replay **does** fail on an illegal hop, a wrong player, a missing hop, a truncated game or a corrupted board label |
| `test_generate.py` | Non-reproducible data; files and manifests missing fields; splits leaking games |
| `test_players.py` | Players making illegal moves; the gnubg board conversion being mirrored (skipped if gnubg isn't installed) |
| `test_dataloader.py` | Wrong masks (dice/result must be masked, moves not); padding mistakes; games silently cut short |

## 6. Exercises

Do these yourself, without AI; they are what a marker might ask you about. Each says how you will know you got it right.

1. **Explain why a test exists.**
   - Open `tests/test_replay.py::test_hit_flags_match_bar_counts`. In two or three sentences, explain why "the opponent's bar can only grow by my hits *during my turn*" is true, and what bug in `apply_hop` it would catch.
   - Then do the same for `test_generate.py::test_generate_is_reproducible_and_worker_independent`: why could using more workers change the output if the code were written differently? (Hint: where do the seeds come from, and what does `pool.imap` guarantee about order?)
2. **Break it on purpose.**
   - In `bgpt/moves.py: apply_hop`, comment out the line `board["bar"][1 - player] += 1`.
   - **Predict** which tests fail and why, *before* running `uv run pytest`. Then run them and compare with your prediction.
   - Undo the change and check that all 91 pass again.
3. **Add a token: a hit marker.**
   - Make a fourth scheme `hop_hit` that writes a hit as `13/8*` (the standard notation).
   - You will need to subclass `HopTokenizer`, extend `move_vocab`, and look at how `encode` would get the hit flags (they are in `turn["hits"]`, but `hop_to_tokens` only receives the hop). Register it in `SCHEMES` and get the round-trip tests passing.
   - Then **argue in one paragraph** whether this scheme should be used for the research question. (Hint: what would the `*` tell the model that it is supposed to work out for itself?)
4. **Write the probe-label extractor.**
   - Write `eot_positions_and_labels(game, scheme)`. It returns the index of every `eot` token in `encode(game)`, together with the matching board label in the mine/theirs frame of the player to move next (use `to_relative`).
   - Check that the number of `eot` tokens equals `len(game["turns"])`, and that for the trace game above, the label at the 4th `eot` matches Step 6.
   - This function is the bridge between your model's activations and your probes.
5. **Follow the loss mask by hand.**
   - Run `load_split("data/gnubg_s0_n5000", "val", scheme="hop", max_len=1024)` and print the first 30 tokens of one game next to `loss_mask`.
   - Explain:
     - (a) why `<bos>` is never a target;
     - (b) why your training code must use `loss_mask[:, 1:]` with `targets = input_ids[:, 1:]`;
     - (c) which of the unmasked tokens actually require knowing the board (look at `eot` after a single hop, and `pass`).
   - Compare your answer to (c) with decision 4 in `docs/decisions_needed.md`.
