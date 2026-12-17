# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""A tiny "move oracle" that runs INSIDE GNU Backgammon's embedded Python.

gnubg's Python API (`import gnubg`) only exists inside the gnubg program, so
we cannot import it from our own venv. Instead bgpt/gnubg_oracle.py starts
    gnubg -t -q -r -p bgpt/gnubg_server.py
as a child process and talks to it over stdin/stdout, one JSON object per
line. gnubg prints its own banner and messages on stdout too, so every reply
we send starts with the marker "@@BGPT " and the client ignores other lines.

Request:  {"board": [[25 ints], [25 ints]], "dice": [d1, d2],
           "plies": 0, "evaluate": false}
          board[1] = player on roll, board[0] = opponent; each list is
          points 1..24 from THAT player's own point of view, index 24 = bar
          (this is gnubg's own "TanBoard" layout).
Reply:    {"move": [[from, to], ...], "equity": [6 floats] or null}
          from/to are 1-based points of the player on roll (25 = bar,
          0 = off), i.e. the same notation as our hops.

This file deliberately imports nothing from bgpt (gnubg's Python does not
have our venv on its path).
"""

import json
import sys

import gnubg  # only importable inside gnubg

MARK = "@@BGPT "

# Cubeless money play. Jacoby off, so gammons count as in normal money play
# (gnubg's cube info with Jacoby on and a centred cube gives gammons 0 value).
gnubg.command("set jacoby off")
CUBEINFO = gnubg.cubeinfo(1, -1, 1, 0, (0, 0), 0, 0)


def evalcontext(plies):
    # positional args: cubeful, plies, deterministic, prune, noise
    """gnubg evaluation settings: cubeless, deterministic, searching `plies` moves ahead."""
    return gnubg.evalcontext(0, plies, 1, 1, 0.0)


def handle(req):
    """Answer one request: gnubg's best move for a board and dice, plus the position's equity
    if asked."""
    board = tuple(tuple(side) for side in req["board"])
    dice = tuple(req["dice"])
    ec = evalcontext(int(req.get("plies", 0)))
    flat = gnubg.findbestmove(board, CUBEINFO, ec, dice)
    move = [[flat[i], flat[i + 1]] for i in range(0, len(flat), 2)]
    equity = None
    if req.get("evaluate"):
        # Cubeless evaluation of the position BEFORE the move, from the point
        # of view of the player on roll: P(win), P(win gammon), P(win bg),
        # P(lose gammon), P(lose bg), cubeless equity.
        equity = list(gnubg.evaluate(board, CUBEINFO, ec))
    return {"move": move, "equity": equity}


def main():
    """Read JSON requests from stdin, one per line, and write the answers to stdout until QUIT."""
    sys.stdout.write(MARK + json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        try:
            reply = handle(json.loads(line))
        except Exception as exc:  # report errors instead of dying silently
            reply = {"error": repr(exc)}
        sys.stdout.write(MARK + json.dumps(reply) + "\n")
        sys.stdout.flush()


main()
