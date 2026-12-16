# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Turning OpenSpiel actions into checker "hops" and back.

A *hop* is one checker moving by one die, written in mover-relative standard
notation as a pair [from_point, to_point]:
    [13, 8]  ordinary move          [25, 20]  bar entry (25 = bar)
    [3, 0]   bear-off (0 = off)

How OpenSpiel encodes a move (read from games/backgammon/backgammon.cc):
* One action id in 0..1351 encodes up to TWO checker moves (two "digits" in
  base 26: 0..23 = board index, 24 = bar, 25 = pass/no move).
* Ids < 676 mean "the higher die is used first"; ids >= 676 mean the lower
  die is used first (676 is subtracted before decoding).
* Action 1351 = (pass, pass) = the player cannot move at all.
* On a double, the mover gets TWO consecutive decision nodes (each moves up
  to two checkers), so one turn = 1 or 2 actions = 0..4 hops.
* Different action ids can have the same effect (e.g. play 13/8 then 6/5, or
  6/5 then 13/8), so legal_actions() can contain duplicates.
"""

from .board import BAR, BAR_POS, NUM_POINTS, OFF, index_to_point, point_to_index, PLAYERS

PASS_ACTION = 1351  # (pass, pass): no legal move at all


def action_to_hops(state, action):
    """Hops (mover-relative [from, to]) for one decision-node action, in the
    order OpenSpiel applies them. A pass part produces no hop."""
    player = state.current_player()
    hops = []
    for cm in state.spiel_move_to_checker_moves(player, action):
        if cm.pos < 0:  # -1 = pass part
            continue
        frm = index_to_point(player, cm.pos)  # 25 for the bar
        to = frm - cm.num
        hops.append([frm, max(to, OFF)])  # anything <= 0 is borne off
    return hops


def find_action_for_hops(state, hops):
    """Find a legal action at this decision node whose hops are exactly the
    first k entries of `hops` (k = 0, 1 or 2; every legal action at a node
    moves the same number of checkers). Returns (action, k).

    Several actions may match (duplicates); they have identical effects, so we
    return the smallest id to stay deterministic. Raises ValueError if the
    hops are illegal here.
    """
    matches = []
    k_seen = None
    for a in state.legal_actions():
        a_hops = action_to_hops(state, a)
        k_seen = len(a_hops)
        if a_hops == [list(h) for h in hops[: len(a_hops)]] and len(hops) >= len(a_hops):
            matches.append((a, len(a_hops)))
    if not matches:
        raise ValueError(
            f"no legal action matches hops {hops[:2]} (legal actions move {k_seen} checkers)"
        )
    return min(matches)


def apply_hop(board, player, hop):
    """Apply one hop to a board dict IN PLACE (pure Python, no OpenSpiel).

    Returns True if the hop hit an opponent blot. We use this to record which
    hops were hits; the result is always cross-checked against OpenSpiel.
    """
    me, opp = PLAYERS[player], PLAYERS[1 - player]
    frm, to = hop
    if frm == BAR:
        assert board["bar"][player] > 0, "no checker on the bar"
        board["bar"][player] -= 1
    else:
        idx = point_to_index(player, frm)
        assert board[me][idx] > 0, f"no checker on point {frm}"
        board[me][idx] -= 1
    if to == OFF:
        board["off"][player] += 1
        return False
    idx = point_to_index(player, to)
    hit = False
    if board[opp][idx] == 1:  # a blot: send it to the bar
        board[opp][idx] = 0
        board["bar"][1 - player] += 1
        hit = True
    assert board[opp][idx] == 0, f"point {to} is blocked"
    board[me][idx] += 1
    return hit


def hop_to_string(hop):
    """[13, 8] -> '13/8', [25, 20] -> 'bar/20', [3, 0] -> '3/off'."""
    frm, to = hop
    f = "bar" if frm == BAR else str(frm)
    t = "off" if to == OFF else str(to)
    return f"{f}/{t}"


def all_possible_hops():
    """Every hop that is geometrically possible for some die 1..6.

    from 25 (bar) -> 24..19; from p in 7..24 -> p-1..p-6; from p in 1..6 ->
    1..p-1 or off. (Overshooting bear-offs like 2/off with a 6 are the same
    hop as 2/off with a 2.) Used to build the one-token-per-hop vocabulary.
    """
    hops = []
    for frm in range(BAR, 0, -1):
        targets = set()
        for die in range(1, 7):
            to = frm - die
            if frm == BAR and to < 1:
                continue
            targets.add(max(to, OFF))
        for to in sorted(targets, reverse=True):
            hops.append([frm, to])
    return hops


def hop_to_absolute(player, hop):
    """Mover-relative hop -> absolute hop for scheme C (tokens 'a1'..'a24').

    Absolute point number = OpenSpiel index + 1 (1..24). bar/off stay as
    BAR (25) / OFF (0) because which side's bar/off it is follows from the
    player token.
    """
    def conv(p):
        if p in (BAR, OFF):
            return p
        return point_to_index(player, p) + 1
    return [conv(hop[0]), conv(hop[1])]


def hop_from_absolute(player, hop):
    """Inverse of hop_to_absolute."""
    def conv(p):
        if p in (BAR, OFF):
            return p
        assert 1 <= p <= NUM_POINTS
        idx = p - 1
        return NUM_POINTS - idx if player == 0 else idx + 1
    return [conv(hop[0]), conv(hop[1])]


# The chance outcomes, copied from kChanceOutcomeValues in
# open_spiel/games/backgammon/backgammon.cc (tests/test_openspiel_facts.py
# checks this table against OpenSpiel's own action_to_string).
# * Normal turns: outcome 0..35, each with probability 1/36.
# * The opening roll: outcome 0..29 (no doubles), each 1/30. An EVEN outcome
#   means X starts, an ODD outcome means O starts, and the starter plays
#   these dice. E.g. outcome 2 = (1, 3) X starts; outcome 3 = (3, 1) O starts.
CHANCE_OUTCOME_DICE = [
    (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1),
    (1, 5), (5, 1), (1, 6), (6, 1), (2, 3), (3, 2),
    (2, 4), (4, 2), (2, 5), (5, 2), (2, 6), (6, 2),
    (3, 4), (4, 3), (3, 5), (5, 3), (3, 6), (6, 3),
    (4, 5), (5, 4), (4, 6), (6, 4), (5, 6), (6, 5),
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6),
]


def outcome_to_dice(outcome):
    """Chance outcome id -> dice as (high, low)."""
    a, b = CHANCE_OUTCOME_DICE[outcome]
    return (max(a, b), min(a, b))


def dice_to_outcome(dice, opening_player=None):
    """Inverse of outcome_to_dice, used when replaying a transcript.

    For a normal turn any outcome with these dice will do (OpenSpiel sorts the
    dice internally, so (1,2) and (2,1) lead to identical states). For the
    opening roll pass `opening_player` (0 = X, 1 = O): the outcome's parity
    must say who starts.
    """
    want = (max(dice), min(dice))
    for outcome, d in enumerate(CHANCE_OUTCOME_DICE):
        if (max(d), min(d)) != want:
            continue
        if opening_player is None or (outcome < 30 and outcome % 2 == opening_player):
            return outcome
    raise ValueError(f"no chance outcome for dice {dice} (opening_player={opening_player})")
