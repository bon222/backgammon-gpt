# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: the two data regimes (random-legal vs gnubg) from Aaron's proposal. Full record: AUTHORSHIP.md.
"""Move-choosing policies ("players") used to generate games.

Every player has one method:
    choose(state, board, dice, rng) -> OpenSpiel action id
called at every decision node. `board` is the exact board dict of `state`
(bgpt.board.read_board), `dice` is (high, low) for this turn and `rng` is a
random.Random owned by the generator, so every game is reproducible from its
seed.

Remember that on a double OpenSpiel asks the same player TWICE in a row
(each decision moves up to two checkers).
"""

import itertools

from .board import BAR, NUM_POINTS, pip_count, to_relative
from .moves import action_to_hops, apply_hop, find_action_for_hops


def distinct_plays(state, board):
    """Legal actions grouped by their effect.

    OpenSpiel's action ids contain duplicates (e.g. '13/8 6/5' and '6/5 13/8'
    are different ids with the same result). We apply each action's hops to a
    copy of the board in pure Python and keep ONE action per distinct
    resulting board: the smallest id, so the choice is deterministic.

    Returns a list of (action, hops, board_after), sorted by action id.
    """
    player = state.current_player()
    seen = {}
    for action in state.legal_actions():  # already sorted ascending
        hops = action_to_hops(state, action)
        after = {k: list(v) for k, v in board.items()}
        for hop in hops:
            apply_hop(after, player, hop)
        key = (tuple(after["x"]), tuple(after["o"]), tuple(after["bar"]), tuple(after["off"]))
        if key not in seen:
            seen[key] = (action, hops, after)
    return sorted(seen.values(), key=lambda t: t[0])


class RandomPlayer:
    """Random-legal play.

    mode="play"   (default) uniform over distinct resulting positions, so a
                  play is not more likely just because OpenSpiel has several
                  ids for it.
    mode="action" uniform over OpenSpiel's raw legal action ids.
    """

    name = "random"

    def __init__(self, mode="play"):
        assert mode in ("play", "action")
        self.mode = mode

    def choose(self, state, board, dice, rng):
        if self.mode == "action":
            return rng.choice(state.legal_actions())
        return rng.choice(distinct_plays(state, board))[0]


# ----------------------------------------------------------------- heuristic
# Weights of the hand-written evaluation. They were picked by common-sense
# backgammon principles, not tuned; docs/engine.md reports how strong the
# result is (vs random and vs gnubg).
WEIGHTS = {
    "hit": 2.0,  # each opposing checker sent to the bar by this play
    "exposed_blot": -1.5,  # my single checkers that a direct shot (1-6 pips) can hit
    "safe_blot": -0.3,  # my other single checkers
    "made_point": 1.0,  # points I hold with 2+ checkers
    "home_point": 0.5,  # extra for made points in my home board (1-6)
    "prime": 0.5,  # length of my longest run of consecutive made points
    "back_checker": -0.3,  # my checkers still in the opponent's home (19-24) or on the bar
    "borne_off": 1.5,  # checkers I have borne off
    "pips": -0.05,  # my pip count (fewer = further along)
}


def features(board, me, bar_before_opp):
    """Hand-made features of `board` from the point of view of player `me`."""
    rel = to_relative(board, me)
    mine, theirs = rel["mine"], rel["theirs"]  # index k = my point k+1
    f = dict.fromkeys(WEIGHTS, 0.0)
    f["hit"] = rel["bar"][1] - bar_before_opp
    f["borne_off"] = rel["off"][0]
    f["pips"] = pip_count(board, me)

    # Contact: is any opposing checker still ahead of my rearmost checker?
    # Opponent checkers move up my numbering (their 24-point is my 1-point).
    my_rear = max([k + 1 for k in range(NUM_POINTS) if mine[k]] + [BAR if rel["bar"][0] else 0])
    their_rear = min([k + 1 for k in range(NUM_POINTS) if theirs[k]] + [0 if rel["bar"][1] else 25])
    contact = my_rear > their_rear
    if not contact:  # pure race: only bearing off and pips matter
        return {k: (v if k in ("borne_off", "pips") else 0.0) for k, v in f.items()}

    # Opponent "shooters": their checkers on my points q (and on the bar,
    # which acts like my point 0) can hit my blot on point p if 1 <= p-q <= 6.
    shooters = [k + 1 for k in range(NUM_POINTS) if theirs[k]] + ([0] if rel["bar"][1] else [])
    made = [mine[k] >= 2 for k in range(NUM_POINTS)]
    for k in range(NUM_POINTS):
        p = k + 1
        if mine[k] == 1:
            exposed = any(1 <= p - q <= 6 for q in shooters)
            f["exposed_blot" if exposed else "safe_blot"] += 1
        if made[k]:
            f["made_point"] += 1
            if p <= 6:
                f["home_point"] += 1
        if p >= 19:
            f["back_checker"] += mine[k]
    f["back_checker"] += rel["bar"][0]
    longest = run = 0
    for m in made:
        run = run + 1 if m else 0
        longest = max(longest, run)
    f["prime"] = longest
    return f


def heuristic_score(board, me, bar_before_opp):
    """Score a board for player `me` as a weighted sum of simple features (higher is better)."""
    f = features(board, me, bar_before_opp)
    return sum(WEIGHTS[k] * f[k] for k in WEIGHTS)


class HeuristicPlayer:
    """The documented fallback engine: score every distinct play with
    `heuristic_score` and pick the best (ties broken at random).

    On a double the two halves are chosen greedily one after the other.
    """

    name = "heuristic"

    def choose(self, state, board, dice, rng):
        me = state.current_player()
        bar_before = board["bar"][1 - me]
        best, best_score = [], None
        for action, _hops, after in distinct_plays(state, board):
            s = heuristic_score(after, me, bar_before)
            if best_score is None or s > best_score + 1e-9:
                best, best_score = [action], s
            elif abs(s - best_score) <= 1e-9:
                best.append(action)
        return rng.choice(best)


# ----------------------------------------------------------------- gnubg
class GnubgPlayer:
    """Plays gnubg's best move (needs the gnubg build, see docs/engine.md).

    gnubg returns the WHOLE turn (up to 4 hops); OpenSpiel wants 2 hops per
    decision node. At the first node of a turn we ask gnubg, find an order of
    its hops whose first part is a legal OpenSpiel action, play that part and
    keep the rest for the second node of a double.

    If gnubg's play cannot be matched (it never happened in our tests, but we
    do not want a long run to crash) we fall back to the heuristic and count
    it in `self.mismatches`, which ends up in the dataset manifest.
    """

    name = "gnubg"

    def __init__(self, plies=0):
        from .gnubg_oracle import GnubgOracle  # starts a gnubg process
        self.oracle = GnubgOracle(plies=plies)
        self.plies = plies
        self.fallback = HeuristicPlayer()
        self.pending = None  # (history_length, remaining hops) for a double's 2nd node
        self.mismatches = 0
        self.calls = 0

    def choose(self, state, board, dice, rng):
        me = state.current_player()
        hl = len(state.history())
        if self.pending and self.pending[0] == hl:
            hops = self.pending[1]
        else:
            hops = self.oracle.best_move(board, me, dice)
            self.calls += 1
        self.pending = None
        for order in unique_permutations(hops):
            try:
                action, k = find_action_for_hops(state, order)
            except ValueError:
                continue
            if k < len(order):
                self.pending = (hl + 1, order[k:])
            return action
        self.mismatches += 1
        return self.fallback.choose(state, board, dice, rng)

    def close(self):
        self.oracle.close()


def unique_permutations(hops):
    """The hops in their given order first, then every other distinct order."""
    yield [list(h) for h in hops]
    seen = {tuple(map(tuple, hops))}
    for perm in itertools.permutations(hops):
        key = tuple(map(tuple, perm))
        if key not in seen:
            seen.add(key)
            yield [list(h) for h in perm]
