# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Trace one game from the stored record -> tokens -> ids -> decoded -> replayed boards.

    uv run python scripts/trace_game.py                 # first gnubg sample game, 4 turns
    uv run python scripts/trace_game.py --turns 10 --scheme split

Uses samples/gnubg_games.json (committed), so it works without data/.
docs/WALKTHROUGH.md shows this script's output.
"""

import argparse
import json
from pathlib import Path

from bgpt.board import pip_count, to_relative
from bgpt.replay import replay
from bgpt.tokenizers import get_tokenizer

REPO = Path(__file__).resolve().parent.parent


def show_board(b):
    """A compact one-line view: points with checkers, as index:count."""
    x = " ".join(f"{i}:{n}" for i, n in enumerate(b["x"]) if n)
    o = " ".join(f"{i}:{n}" for i, n in enumerate(b["o"]) if n)
    return f"X[{x}] O[{o}] bar={b['bar']} off={b['off']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="samples/gnubg_games.json")
    ap.add_argument("--game", type=int, default=0)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--scheme", default="hop")
    a = ap.parse_args()
    game = json.loads((REPO / a.sample).read_text())[a.game]
    tok = get_tokenizer(a.scheme)

    print(f"STEP 1  stored record: {game['game_id']}, {len(game['turns'])} turns, winner {game['winner']}")
    for t in game["turns"][: a.turns]:
        print(f"  {t['player']} rolls {t['dice']}: hops {t['hops']} hits {t['hits']} (OpenSpiel actions {t['actions']})")
        print(f"     board after: {show_board(t['board'])}")

    tokens = tok.encode(game)
    cut = [i for i, t in enumerate(tokens) if t == "eot"][a.turns - 1] + 1
    print(f"\nSTEP 2  tokens (scheme '{a.scheme}', {len(tokens)} tokens in the whole game; first {a.turns} turns):")
    print("  " + " ".join(tokens[:cut]) + " ...")
    print("  ... " + " ".join(tokens[-8:]))

    ids = tok.encode_ids(game)
    print(f"\nSTEP 3  token ids (what the model sees), vocab size {tok.vocab_size}:")
    print("  " + " ".join(map(str, ids[:cut])) + " ...")

    decoded = tok.decode_ids(ids)
    print("\nSTEP 4  decode(ids) gives back the turns (player, dice, hops):")
    for t in decoded["turns"][: a.turns]:
        print(f"  {t}")
    same = decoded["turns"] == [{k: t[k] for k in ("player", "dice", "hops")} for t in game["turns"]]
    print(f"  identical to the stored turns for ALL {len(game['turns'])} turns: {same}")

    boards, winner = replay(decoded)
    print("\nSTEP 5  replay the decoded hops through OpenSpiel and compare every board:")
    for i in range(a.turns):
        print(f"  turn {i}: replayed == saved: {boards[i] == game['turns'][i]['board']}")
    all_same = boards == [t["board"] for t in game["turns"]]
    print(f"  all {len(boards)} boards identical: {all_same}; winner {winner}")

    last = game["turns"][a.turns - 1]
    mover = 0 if last["player"] == "x" else 1
    nxt = 1 - mover
    rel = to_relative(last["board"], nxt)
    print(f"\nSTEP 6  the probe label after turn {a.turns - 1}, seen by the player to move next ({'xo'[nxt]}):")
    print(f"  mine   (my points 1..24): {rel['mine']}")
    print(f"  theirs (same points)    : {rel['theirs']}")
    print(f"  bar {rel['bar']} off {rel['off']}  pip counts X={pip_count(last['board'], 0)} O={pip_count(last['board'], 1)}")


if __name__ == "__main__":
    main()
