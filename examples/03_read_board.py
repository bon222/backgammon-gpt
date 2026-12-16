# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Reading the exact board out of an OpenSpiel state.

Run:  uv run python examples/03_read_board.py
"""

import random

import pyspiel

from bgpt.board import BAR_POS, read_board, signed_counts, to_relative

game = pyspiel.load_game("backgammon")
rng = random.Random(1)
state = game.new_initial_state()
for _ in range(40):  # play some random moves to get an interesting position
    if state.is_terminal():
        break
    if state.is_chance_node():
        state.apply_action(rng.choice([o for o, _ in state.chance_outcomes()]))
    else:
        state.apply_action(rng.choice(state.legal_actions()))

# 1) OpenSpiel's own picture (x = player 0, o = player 1). Index 0 is X's start
#    (bottom right in this drawing), index 23 is O's start.
print(state)

# 2) The Python bindings expose board(player, index) for index 0..23 and
#    board(player, 100) for the bar. Borne-off counts are not exposed, so
#    read_board computes them as 15 - (on board + on bar).
print("X on index 0..23:", [state.board(0, i) for i in range(24)], " X bar:", state.board(0, BAR_POS))
b = read_board(state)
print("read_board:", b)

# 3) Cross-check borne-off counts with the observation tensor, which stores
#    'scores' (checkers borne off): entries 193 (current player) and 196 (opponent).
obs = state.observation_tensor(0)  # from X's point of view
print("borne off from obs tensor: X", obs[193], " O", obs[196])

# 4) The same board in the two candidate probe frames:
print("absolute signed (X+, O-, index order):", signed_counts(b))
print("mine/theirs from O's view (O's points 1..24):", signed_counts(b, perspective=1))
print("relative dict for X:", to_relative(b, 0))
