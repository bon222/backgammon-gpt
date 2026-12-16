# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""How OpenSpiel rolls the dice (chance nodes).

Run:  uv run python examples/01_chance_nodes.py
"""

import pyspiel

game = pyspiel.load_game("backgammon")
state = game.new_initial_state()

# 1) The game starts at a CHANCE node: current_player() is -1 (PlayerId.CHANCE).
print("is_chance_node:", state.is_chance_node(), " current_player:", state.current_player())

# 2) The opening roll has 30 outcomes (no doubles), each with probability 1/30.
#    Even outcome id -> X starts, odd -> O starts, and the starter plays that roll.
outcomes = state.chance_outcomes()
print("opening outcomes:", len(outcomes), " prob of each:", outcomes[0][1])
for a, _ in outcomes[:4]:
    print("  ", state.action_to_string(pyspiel.PlayerId.CHANCE, a))

# 3) Apply outcome 3 = "O starts, roll 31". Now O (player 1) must move.
state.apply_action(3)
print("after outcome 3, current_player =", state.current_player(), "(1 = O)")

# 4) After any move we are back at a chance node, now with 36 outcomes, 1/36 each.
#    Non-doubles appear twice ((1,2) and (2,1)), so P(1-2 in any order) = 2/36,
#    and each double appears once: P(double) = 6/36 = 1/6.
state.apply_action(state.legal_actions()[0])
outcomes = state.chance_outcomes()
print("normal outcomes:", len(outcomes), " prob of each:", round(outcomes[0][1], 5))
print("  doubles are ids 30..35:", [state.action_to_string(-1, a)[-9:] for a in range(30, 36)])
