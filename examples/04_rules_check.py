# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Does OpenSpiel follow the standard movement rules? Check it empirically.

We write an independent, pure-Python version of the standard rules (USBGF):
  * checkers on the bar must enter first;
  * you may not land on a point holding 2+ opposing checkers;
  * bearing off only when all 15 are home; a die larger than needed may bear
    off only from the highest occupied point;
  * use both dice if at all possible (all four numbers on a double, or as
    many as possible);
  * if only one die can be used, you must use the larger one if possible.
Then, for many positions taken from random games, we compare the set of
*final positions* reachable in one whole turn under (a) our reference rules
and (b) OpenSpiel's legal actions (on a double OpenSpiel splits the turn into
two decision nodes, so we expand both).

Run:  uv run python examples/04_rules_check.py [num_games]
"""

import random
import sys
from collections import Counter

import pyspiel

from bgpt.board import read_board, to_relative

BAR, OFF = 25, 0


# ---------------------------------------------------------------- reference rules
def rel_position(state, player):
    """(mine, theirs) as tuples of length 26 in the mover's numbering:
    index 1..24 = my points, 25 = bar, 0 = borne off."""
    rel = to_relative(read_board(state), player)
    mine = [rel["off"][0]] + rel["mine"] + [rel["bar"][0]]
    theirs = [rel["off"][1]] + rel["theirs"] + [rel["bar"][1]]
    return tuple(mine), tuple(theirs)


def single_moves(mine, theirs, die):
    """All legal single-checker moves (frm, to) with one die."""
    moves = []
    if mine[BAR] > 0:  # must enter from the bar first
        to = BAR - die
        if theirs[to] <= 1:
            moves.append((BAR, to))
        return moves
    all_home = sum(mine[7:26]) == 0
    for frm in range(1, 25):
        if mine[frm] == 0:
            continue
        to = frm - die
        if to >= 1:
            if theirs[to] <= 1:
                moves.append((frm, to))
        elif all_home:
            # exact bear-off, or overshoot only from the highest occupied point
            if to == 0 or sum(mine[frm + 1:7]) == 0:
                moves.append((frm, OFF))
    return moves


def apply(mine, theirs, frm, to):
    mine, theirs = list(mine), list(theirs)
    mine[frm] -= 1
    mine[to] += 1  # to == 0 means borne off
    if to != OFF and theirs[to] == 1:  # hit: their checker goes to their bar
        theirs[to] = 0
        theirs[BAR] += 1
    return tuple(mine), tuple(theirs)


def reference_final_positions(mine, theirs, d1, d2):
    """Set of final positions allowed by the standard rules for roll (d1, d2)."""
    orders = [[d1] * 4] if d1 == d2 else [[d1, d2], [d2, d1]]
    results = []  # (num_dice_used, first_die_used, final_position)

    def rec(pos, dice_left, used, first_die):
        moves = single_moves(pos[0], pos[1], dice_left[0]) if dice_left else []
        if not moves:
            results.append((used, first_die, pos))
            return
        for frm, to in moves:
            rec(apply(pos[0], pos[1], frm, to), dice_left[1:], used + 1,
                first_die if first_die else dice_left[0])

    for order in orders:
        rec((mine, theirs), order, 0, None)
    best = max(r[0] for r in results)
    kept = [r for r in results if r[0] == best]
    if d1 != d2 and best == 1:  # only one die playable: must use the larger
        high = max(d1, d2)
        if any(r[1] == high for r in kept):
            kept = [r for r in kept if r[1] == high]
    return {r[2] for r in kept}


# ---------------------------------------------------------------- OpenSpiel side
def openspiel_final_positions(state):
    """Expand one whole turn (1 or 2 decision nodes) and collect final positions."""
    player = state.current_player()
    finals = set()
    for a in state.legal_actions():
        s1 = state.clone()
        s1.apply_action(a)
        if not s1.is_terminal() and s1.current_player() == player:  # 2nd half of a double
            for a2 in s1.legal_actions():
                s2 = s1.clone()
                s2.apply_action(a2)
                finals.add(rel_position(s2, player))
        else:
            finals.add(rel_position(s1, player))
    return finals


def main(num_games=200, seed=0):
    game = pyspiel.load_game("backgammon")
    rng = random.Random(seed)
    stats = Counter()
    examples = []
    for _ in range(num_games):
        state = game.new_initial_state()
        while not state.is_terminal():
            if state.is_chance_node():
                outcome = rng.choice([a for a, _ in state.chance_outcomes()])
                roll = state.action_to_string(pyspiel.PlayerId.CHANCE, outcome)
                d1, d2 = int(roll[-3]), int(roll[-2])  # "... (roll: 64)"
                state.apply_action(outcome)
                # compare the whole turn that starts here
                player = state.current_player()
                mine, theirs = rel_position(state, player)
                ref = reference_final_positions(mine, theirs, d1, d2)
                osp = openspiel_final_positions(state)
                kind = "double" if d1 == d2 else "non-double"
                stats[f"{kind} turns checked"] += 1
                if ref == osp:
                    stats[f"{kind} identical"] += 1
                else:
                    stats[f"{kind} DIFFERENT"] += 1
                    if len(examples) < 3:
                        examples.append((str(state), d1, d2, len(osp - ref), len(ref - osp)))
            else:
                state.apply_action(rng.choice(state.legal_actions()))
    for k in sorted(stats):
        print(f"{k:28s} {stats[k]}")
    for board, d1, d2, extra, missing in examples:
        print(f"\nExample difference, roll {d1}{d2}: OpenSpiel allows {extra} final "
              f"position(s) the reference forbids and lacks {missing}.\n{board}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
