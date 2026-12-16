# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: split by game, so no test position leaks into training (Aaron's brief). Full record: AUTHORSHIP.md.
"""Train/val/test split BY GAME.

Every turn of a game goes to the same split, so no position (or near-copy of
it) from a test game can leak into training. We shuffle the game indices with
a fixed seed and cut the shuffled list into consecutive blocks.
"""

import random


def make_splits(num_games, seed, fracs=(0.90, 0.05, 0.05)):
    """Return {"train": [game indices], "val": [...], "test": [...]}.

    Deterministic for a given (num_games, seed, fracs). Indices inside each
    split are sorted so the split files are easy to read and diff.
    """
    assert abs(sum(fracs) - 1.0) < 1e-9, fracs
    order = list(range(num_games))
    random.Random(f"split:{seed}").shuffle(order)
    n_train = round(fracs[0] * num_games)
    n_val = round(fracs[1] * num_games)
    return {
        "train": sorted(order[:n_train]),
        "val": sorted(order[n_train:n_train + n_val]),
        "test": sorted(order[n_train + n_val:]),
    }
