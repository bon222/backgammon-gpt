# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""How an OpenSpiel action id encodes a backgammon move.

Run:  uv run python examples/02_action_encoding.py
"""

import random

import pyspiel

from bgpt.moves import action_to_hops, hop_to_string

game = pyspiel.load_game("backgammon")
state = game.new_initial_state()
state.apply_action(2)  # X starts with a 3-1
X = 0

# 1) An action id (0..1351) packs up to TWO checker moves. Decode it with
#    spiel_move_to_checker_moves: each part is (pos, num) = (board index, die).
a = state.legal_actions()[0]
print("action", a, "=", [(cm.pos, cm.num) for cm in state.spiel_move_to_checker_moves(X, a)],
      "=", state.action_to_string(X, a))

# 2) Ids < 676 play the HIGH die first; ids >= 676 play the LOW die first.
for a in (432, 432 + 676):
    if a in state.legal_actions():
        cms = state.spiel_move_to_checker_moves(X, a)
        print(f"action {a}: dice used in order", [cm.num for cm in cms], "->", action_to_hops(state, a))

# 3) Duplicates: different ids, same resulting position.
seen = {}
for a in state.legal_actions():
    c = state.clone()
    c.apply_action(a)
    seen.setdefault(str(c), []).append(a)
dups = [ids for ids in seen.values() if len(ids) > 1]
print(len(state.legal_actions()), "legal ids but only", len(seen), "distinct results; e.g. ids",
      dups[0], "->", [" ".join(map(hop_to_string, action_to_hops(state, i))) for i in dups[0]])

# 4) Walk a random game and show a double (two decision nodes), a bar entry,
#    a bear-off and a pass (action 1351 = no legal move).
rng = random.Random(4)
state = game.new_initial_state()
shown = set()
while not state.is_terminal() and len(shown) < 4:
    if state.is_chance_node():
        state.apply_action(rng.choice([o for o, _ in state.chance_outcomes()]))
        continue
    p, a = state.current_player(), rng.choice(state.legal_actions())
    hops = action_to_hops(state, a)
    text = state.action_to_string(p, a)
    kind = None
    if a == 1351 and "pass" not in shown:
        kind = "pass"
    elif any(h[0] == 25 for h in hops) and "bar" not in shown:
        kind = "bar"
    elif any(h[1] == 0 for h in hops) and "off" not in shown:
        kind = "off"
    state.apply_action(a)
    if not state.is_terminal() and state.current_player() == p and "double" not in shown:
        kind = "double"  # same player again: this was the 1st half of a double
    if kind:
        shown.add(kind)
        print(f"{kind:7s} player {'XO'[p]}: id {a:4d}  {text:22s} hops {hops}")
