# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Client side of the gnubg move oracle (see bgpt/gnubg_server.py).

Usage:
    with GnubgOracle() as g:
        hops = g.best_move(board, player, dice)       # [[from, to], ...]
        probs = g.evaluate(board, player, dice)       # 6 floats

The gnubg binary is looked up in $GNUBG, then ~/.local/opt/gnubg/bin/gnubg
(where docs/engine.md builds it), then on $PATH.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from .board import NUM_POINTS, PLAYERS, point_to_index

SERVER = Path(__file__).with_name("gnubg_server.py")
MARK = "@@BGPT "


def find_gnubg():
    """Return the path to the gnubg executable, or None if it is not installed."""
    candidates = [os.environ.get("GNUBG"), str(Path.home() / ".local/opt/gnubg/bin/gnubg"),
                  shutil.which("gnubg")]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


def to_gnubg_board(board, player):
    """Our board dict -> gnubg's TanBoard: (opponent side, side on roll).

    Each side is 25 ints: index k = that player's OWN point k+1, index 24 = bar.
    """
    def side(p):
        name = PLAYERS[p]
        counts = [board[name][point_to_index(p, k + 1)] for k in range(NUM_POINTS)]
        return counts + [board["bar"][p]]
    return [side(1 - player), side(player)]


class GnubgOracle:
    """Runs GNU Backgammon in a subprocess (with gnubg_server.py) and asks it for best moves
    and position equities."""
    def __init__(self, plies=0, gnubg_path=None):
        self.plies = plies
        self.path = gnubg_path or find_gnubg()
        if self.path is None:
            raise FileNotFoundError("gnubg not found; see docs/engine.md")
        self.proc = subprocess.Popen(
            [self.path, "-t", "-q", "-r", "-p", str(SERVER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        hello = self._read_reply()
        assert hello.get("ready"), hello

    def _read_reply(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("gnubg oracle exited unexpectedly")
            if line.startswith(MARK):
                return json.loads(line[len(MARK):])

    def _ask(self, req):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        reply = self._read_reply()
        if "error" in reply:
            raise RuntimeError(f"gnubg error: {reply['error']}")
        return reply

    def best_move(self, board, player, dice):
        """gnubg's best full-turn play as a list of hops (may be empty)."""
        reply = self._ask({"board": to_gnubg_board(board, player), "dice": list(dice),
                           "plies": self.plies})
        return [[int(f), int(t)] for f, t in reply["move"]]

    def evaluate(self, board, player, dice=(1, 2)):
        """Cubeless probabilities for the player on roll *before* rolling:
        [P(win), P(win gammon), P(win bg), P(lose gammon), P(lose bg), equity].
        (`dice` is unused by gnubg here but the request format needs it.)"""
        reply = self._ask({"board": to_gnubg_board(board, player), "dice": list(dice),
                           "plies": self.plies, "evaluate": True})
        return reply["equity"]

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

