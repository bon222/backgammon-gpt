# OpenSpiel backgammon: what we need to know

> Author: Aaron Herbert. AI-generated: notes written by Claude Code (Anthropic) on 2026-11-16 from OpenSpiel's source and test runs. See AUTHORSHIP.md.

OpenSpiel **2.0.2** (pip wheel). The wheel ships the C++ source, so every claim below was checked one of two ways:

- **[source]**: read in `.venv/lib/python3.12/site-packages/open_spiel/games/backgammon/backgammon.cc` (and `.h`);
- **[ran]**: executed. The runnable examples are in `examples/`, and the facts the code depends on are pinned by `tests/test_openspiel_facts.py`.

```bash
uv run python examples/01_chance_nodes.py     # dice
uv run python examples/02_action_encoding.py  # how an action id encodes a move
uv run python examples/03_read_board.py       # exact board out of a state
uv run python examples/04_rules_check.py 1000 # OpenSpiel vs an independent rules implementation
```

## 0. The game object

- `pyspiel.load_game("backgammon")` **[ran]**. It has three parameters **[source]**:
  - `scoring_type`: `"winloss_scoring"` (default), `"enable_gammons"` or `"full_scoring"`;
  - `hyper_backgammon`: `False`;
  - `max_player_turns`: `500`.
- There is **no doubling cube**, so every game is cubeless, as the proposal wants **[source]**: "does not support the doubling cube".
- Player 0 is **X** (`'x'`) and player 1 is **O** (`'o'`). The chance "player" is -1 **[source]**.

## 1. Chance nodes: how the dice work (`examples/01_chance_nodes.py`)

- The game **starts at a chance node** with **30 outcomes**, each with probability 1/30 (no doubles) **[ran]**.
  - Outcome `k` gives the dice `kChanceOutcomeValues[k]`.
  - **Even `k` means X starts, odd `k` means O starts**, and the starter plays those dice.
  - This matches the real opening (each side rolls one die and the higher one plays both, so the opening roll is never a double).
  - The source comment says "0-14: X, 15-29: O", but **the code uses parity** (`move % 2 == 0`) **[source]**. I ran it and parity is what happens **[ran]**: outcome 0 → X, 1 → O, 28 → X, 29 → O (`test_opening_roll_decides_starter`).
- Every later chance node has **36 outcomes, each 1/36** **[ran]**.
  - Ids 0..29 are the ordered non-doubles, so `(1,2)` and `(2,1)` both exist and an unordered non-double has probability 2/36.
  - Ids 30..35 are the doubles `11`..`66` **[source]**.
  - The table is copied into `bgpt/moves.py: CHANCE_OUTCOME_DICE` and checked against `action_to_string` by a test.
- OpenSpiel stores the dice sorted low→high internally (`SetDice`), so outcomes `(1,2)` and `(2,1)` produce identical states **[source]**. We always write the dice **high die first**.
- After a chance node the player to move is the **opponent of the previous mover** **[source]**.

## 2. Actions: how a move is encoded (`examples/02_action_encoding.py`)

- An action id is in **0..1351**. It packs **up to two checker moves**, written as two base-26 "digits" **[source]** (`CheckerMovesToSpielMove`):
  - `digit0 = id % 26` is the first checker's start, and `digit1 = id // 26` is the second checker's start;
  - each digit is `0..23` (board index), `24` (bar) or `25` (no move, i.e. pass);
  - **ids < 676 use the high die first, ids ≥ 676 the low die first** (676 = 26² is subtracted before decoding);
  - the action stores no destination: it is the start point + die **[source]**, checked in `test_action_encoding_high_die_first` **[ran]**.
- **Bar entry**: the start digit is 24, which is `pos = 100 = kBarPos` in a `CheckerMove` **[source]**.
- **Bear-off**: an ordinary start index whose destination runs past the end of the board (X: index + die > 23; O: index − die < 0). There is no special digit **[source]**.
- **Pass**: when no checker can move, the only legal action is **1351** = (pass, pass) **[ran]** (`test_pass_is_action_1351`).
  - If only one die can be played, the action is (move, pass).
- **Doubles = two decision nodes.** After an action that used both dice of a double, OpenSpiel sets `double_turn_` and asks the **same player again** with the same dice **[source]** (`DoApplyAction`).
  - So one turn is 1 or 2 actions, with 0..4 hops.
  - If the first half used fewer than 2 dice, the turn ends there **[source]**.
  - In the data, every 4-hop double is stored as 2 actions **[ran]** (`test_double_gives_two_decision_nodes`).
- **Hits are not part of the action.** `ApplyCheckerMove` detects them from the board **[source]**. We record a per-hop hit flag ourselves by replaying hops on a Python copy of the board, cross-checked against OpenSpiel every turn.
- **Duplicate ids.** Different ids can have the same effect, e.g. `13/8 6/5` and `6/5 13/8`, or the high/low-die-first variants. The source has a TODO acknowledging this **[source]**.
  - Measured in the random pilot: 23.6 legal ids vs 13.0 distinct plays per decision on average, and 72% of decisions have duplicates (`docs/pilot_report.md`) **[ran]**.
  - So the random player samples uniformly over **distinct resulting positions** (`RandomPlayer(mode="play")`), not over raw ids.
- **Display order ≠ play order.** `action_to_string` sorts hops high-first and merges chains (`24/22/21`). Our hops keep the **order OpenSpiel applies them** (`examples/02` shows `8/4* 6/2` displayed but `[[6,2],[8,4]]` applied) **[ran]**.
- **Python bindings** (`python/pybind11/games_backgammon.cc`) **[source]**:
  - exposed: `spiel_move_to_checker_moves`, `checker_moves_to_spiel_move`, `augment_with_hit_info`, `translate_action` and `board(player, pos)`;
  - **not** exposed: `SetState`, `bar()`, `score()` and the dice. You cannot set up an arbitrary position from Python; you can only reach it by playing.

## 3. Reading the exact board (`examples/03_read_board.py`)

- `state.board(p, i)` gives player `p`'s checkers on index `i` (0..23), and `state.board(p, 100)` gives the bar **[ran]**.
- The number borne off is not exposed. `bgpt/board.py: read_board` computes it as `15 − on board − on bar`.
  - This is safe because OpenSpiel checks that each player has exactly 15 checkers in `LegalActions` **[source]**.
  - It is cross-checked against `observation_tensor` entries 193/196 (the "scores") **[ran]**.
- **Orientation** **[source]**:
  - X moves index 0 → 23 (home = 18..23) and O moves 23 → 0 (home = 0..5).
  - In standard mover-relative notation, X's point *p* = index 24−*p* and O's point *p* = index *p*−1.
  - The start position is X {0:2, 11:5, 16:3, 18:5} and O {23:2, 12:5, 7:3, 5:5}. `test_initial_board` checks this; the pip count is 167 each.
- We store every board as `{"x": [24], "o": [24], "bar": [x, o], "off": [x, o]}` in OpenSpiel index order (absolute).
  - `to_relative(board, p)` turns it into the mine/theirs frame for player `p`, so **both probe conventions can be derived** from one stored board.
- `observation_tensor` is a 200-float Tesauro-style encoding of the board plus the dice. **We never feed it to the model** (the model never sees a board); it is only used for the cross-check above.

## 4. Does it follow the standard rules?

**Read [source]** (`LegalCheckerMoves`, `RecLegalMoves`, `ProcessLegalMoves`). The generator implements:

- checkers on the bar must enter first;
- a point with 2+ opposing checkers is blocked;
- bearing off is allowed only with all 15 home or off; a larger die than needed may bear off only from the furthest-back checker;
- **must use both dice if possible**: when any 2-move sequence exists, only 2-move actions are legal;
- **larger-die rule**: when only one die can be used, only actions that use the largest playable die are kept;
- doubles: as many as possible, but enforced **per decision node** (2 hops at a time).

**Ran [ran]**: `examples/04_rules_check.py` is an *independent* pure-Python implementation of the standard (USBGF) movement rules.
- For each turn of random games it compares the set of **final positions reachable in one whole turn**, expanding both halves of a double on the OpenSpiel side.
- Result over 1,000 games (`docs/rules_check_output.txt`): **all 98,953 turns identical, including 16,165 double turns.**
- I suspected the 2+2 split of doubles might let a player make a first-half play that wastes later moves. That never happened in practice.
- **Caveat:** these are positions from *random* play, not an exhaustive proof.

**Differences from tournament backgammon** (all harmless for this project, but know them):

1. **No doubling cube.** This is intended: the proposal says cubeless.
2. **Turn cap.** After `max_player_turns` = 500 turns the game is terminal with returns (0, 0), i.e. no winner **[source]** (`IsTerminal`).
   - The longest random-pilot game was 416 turns, so the cap was never hit (0 / 15,000 games).
   - With 10× more random games it could happen occasionally. The generator writes `winner: null` and the token `no_result`, and `--max-turns` raises the cap.
3. **Scoring is win/loss by default.** Gammons are not scored. This only affects the returned utility, not the moves; gnubg still plays as if gammons count (see `docs/engine.md`).

## 5. Gotchas the code handles (and why)

| Gotcha | Where it is handled |
|---|---|
| Same player moves twice in a row on a double | `generate.play_game` loops `while current_player() == mover`; `replay.replay` does the same |
| Opening outcome decides the starter | `moves.dice_to_outcome(dice, opening_player=...)` picks an outcome with the right parity |
| Duplicate action ids | `players.distinct_plays` keeps one id (the smallest) per distinct result |
| Hops displayed in a different order than played | hops are taken from `spiel_move_to_checker_moves` (play order), not from `action_to_string` |
| Borne-off count not exposed | `board.read_board` (15 − rest), cross-checked against the observation tensor |
| Hits not in the action | `moves.apply_hop` on a Python board copy; the copy must equal OpenSpiel's board after every turn, or generation stops |
