# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Reading the exact board out of an OpenSpiel backgammon state.

Coordinate systems used in this project (see docs/openspiel_notes.md):

* OpenSpiel index ("absolute"): points 0..23. Player X (player 0) moves
  0 -> 23 and bears off past 23. Player O (player 1) moves 23 -> 0 and bears
  off past 0. The bar is position 100 (kBarPos in the C++ source).

* Mover-relative point number ("standard backgammon notation"): each player
  numbers the points 24 -> 1 in the direction they move, so their own home
  board is points 1..6. We also use 25 for "on the bar" and 0 for "borne off".
      X: point = 24 - index        O: point = index + 1

A *board* in this project is a plain dict that stores everything needed to
derive BOTH the absolute view and the mine/theirs view:

    {"x":   [24 ints],   # X's checkers on OpenSpiel index 0..23
     "o":   [24 ints],   # O's checkers on OpenSpiel index 0..23
     "bar": [x, o],      # checkers on the bar
     "off": [x, o]}      # checkers borne off
"""

NUM_POINTS = 24
NUM_CHECKERS = 15
BAR_POS = 100  # OpenSpiel's kBarPos
PLAYERS = ("x", "o")  # index 0 = X = OpenSpiel player 0, index 1 = O

BAR = 25  # mover-relative "point number" of the bar
OFF = 0  # mover-relative "point number" of borne-off checkers


def player_name(player_id):
    """OpenSpiel player id (0 or 1) -> 'x' or 'o'."""
    return PLAYERS[player_id]


def player_id(name):
    """'x' or 'o' -> OpenSpiel player id (0 or 1)."""
    return PLAYERS.index(name)


def index_to_point(player, index):
    """OpenSpiel index (0..23, or BAR_POS) -> mover-relative point (1..24, 25=bar)."""
    if index == BAR_POS:
        return BAR
    return NUM_POINTS - index if player == 0 else index + 1


def point_to_index(player, point):
    """Mover-relative point (1..24) -> OpenSpiel index (0..23). Not for bar/off."""
    assert 1 <= point <= NUM_POINTS, point
    return NUM_POINTS - point if player == 0 else point - 1


def read_board(state):
    """Return the exact board of an OpenSpiel BackgammonState as a dict.

    `state.board(player, index)` and `state.board(player, BAR_POS)` are exposed
    by OpenSpiel's Python bindings. The number of borne-off checkers is not
    exposed directly, so we compute it as 15 minus everything still in play
    (OpenSpiel itself checks that each player always has exactly 15 checkers).
    """
    board = {"x": [], "o": [], "bar": [0, 0], "off": [0, 0]}
    for p, name in enumerate(PLAYERS):
        board[name] = [state.board(p, i) for i in range(NUM_POINTS)]
        board["bar"][p] = state.board(p, BAR_POS)
        board["off"][p] = NUM_CHECKERS - sum(board[name]) - board["bar"][p]
    return board


def initial_board():
    """The standard starting position, written out by hand (OpenSpiel's
    SetupInitialBoard). Used in tests as a sanity check of read_board."""
    x = [0] * NUM_POINTS
    o = [0] * NUM_POINTS
    x[0], x[11], x[16], x[18] = 2, 5, 3, 5
    o[23], o[12], o[7], o[5] = 2, 5, 3, 5
    return {"x": x, "o": o, "bar": [0, 0], "off": [0, 0]}


def to_relative(board, perspective):
    """Absolute board -> mine/theirs board from `perspective`'s point of view.

    `perspective` is 0 (X) or 1 (O). Returns
        {"mine":   [24 ints],  # my checkers on MY points 1..24 (list index 0 = my 1-point)
         "theirs": [24 ints],  # opponent checkers on the SAME physical points
         "bar": [mine, theirs], "off": [mine, theirs]}
    so the board always looks as if `perspective` moves from point 24 to 1.
    """
    me, opp = PLAYERS[perspective], PLAYERS[1 - perspective]
    mine, theirs = [], []
    for point in range(1, NUM_POINTS + 1):
        idx = point_to_index(perspective, point)
        mine.append(board[me][idx])
        theirs.append(board[opp][idx])
    return {
        "mine": mine,
        "theirs": theirs,
        "bar": [board["bar"][perspective], board["bar"][1 - perspective]],
        "off": [board["off"][perspective], board["off"][1 - perspective]],
    }


def signed_counts(board, perspective=None):
    """One signed number per point: +n if (my / X's) checkers, -n if theirs.

    With perspective=None the frame is absolute (X positive, OpenSpiel index
    order). With perspective=0/1 it is mine(+)/theirs(-) in my point order.
    A point can never hold checkers of both players, so this loses nothing.
    """
    if perspective is None:
        return [board["x"][i] - board["o"][i] for i in range(NUM_POINTS)]
    rel = to_relative(board, perspective)
    return [m - t for m, t in zip(rel["mine"], rel["theirs"])]


def pip_count(board, player):
    """Pips `player` (0/1) still needs to bear everything off. Bar = 25 pips."""
    name = PLAYERS[player]
    pips = BAR * board["bar"][player]
    for idx, n in enumerate(board[name]):
        pips += n * index_to_point(player, idx)
    return pips


def check_board(board):
    """Raise AssertionError if the board is not a legal-looking backgammon board."""
    for p, name in enumerate(PLAYERS):
        assert len(board[name]) == NUM_POINTS
        assert all(n >= 0 for n in board[name])
        total = sum(board[name]) + board["bar"][p] + board["off"][p]
        assert total == NUM_CHECKERS, (name, total)
    for i in range(NUM_POINTS):
        assert board["x"][i] == 0 or board["o"][i] == 0, f"both players on index {i}"
