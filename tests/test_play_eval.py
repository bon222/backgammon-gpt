# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Checks on the legality checker and the generation loop."""

import numpy as np
import torch

from bgpt.model import GPT, GPTConfig
from bgpt.play_eval import (EOT_ID, check_turn, generate_turns, parse_generated,
                            sample_turns)
from bgpt.tokenizers import get_tokenizer

TOK = get_tokenizer("hop")


def as_split(games):
    seqs = [np.array(TOK.encode_ids(g), dtype=np.uint8) for g in games]
    return {"ids": np.concatenate(seqs),
            "offsets": np.concatenate([[0], np.cumsum([len(s) for s in seqs])]),
            "game_index": np.array([g["index"] for g in games])}


def all_turn_items(games):
    split = as_split(games)
    records = {g["index"]: g for g in games}
    return sample_turns(split, records, list(range(len(games))), turns_per_game=10_000)


def test_true_moves_are_legal_and_reproduce_the_board(random_games):
    items = all_turn_items(random_games[:5])
    games = {g["index"]: g for g in random_games[:5]}
    for it in items:
        game = random_games[it["game"]]
        hops = game["turns"][it["turn"]]["hops"]
        after = check_turn(it["state"], hops)
        assert after == it["true_after"], (it["game"], it["turn"])
    assert len(items) == sum(len(g["turns"]) for g in games.values())


def test_wrong_moves_are_illegal(random_games):
    items = all_turn_items(random_games[:5])
    n_checked = 0
    for it in items:
        hops = random_games[it["game"]]["turns"][it["turn"]]["hops"]
        if len(hops) >= 2:
            # dropping the last hop leaves the turn unfinished
            assert check_turn(it["state"], hops[:-1]) is None
            n_checked += 1
        if hops:
            # one hop too many
            assert check_turn(it["state"], hops + [hops[-1]]) is None
            # passing when a move exists
            assert check_turn(it["state"], []) is None
    assert n_checked > 50


def test_forced_pass_is_legal(random_games):
    items = all_turn_items(random_games)
    passes = [it for it in items if it["type"] == "pass"]
    assert passes, "the fixture games should contain forced passes"
    for it in passes:
        assert check_turn(it["state"], []) == it["true_after"]


def test_parse_generated():
    ids = [TOK.token_to_id[t] for t in ["13/8", "6/5", "eot"]]
    assert parse_generated(ids) == [[13, 8], [6, 5]]
    assert parse_generated([TOK.token_to_id["pass"], EOT_ID]) == []
    assert parse_generated([TOK.token_to_id["d3"], EOT_ID]) is None  # not a move
    assert parse_generated([TOK.token_to_id["13/8"]]) is None  # never wrote eot
    assert parse_generated([EOT_ID]) is None  # empty turn without 'pass'


def test_prefix_ends_with_the_dice(random_games):
    items = all_turn_items(random_games[:2])
    for it in items:
        toks = [TOK.id_to_token[i] for i in it["prefix"][-3:]]
        assert toks[0] in ("X", "O")
        assert toks[1].startswith("d") and toks[2].startswith("d")


def test_batched_generation_equals_one_at_a_time(random_games):
    """Right-padding in a batch must not change what the model generates."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=2048, n_layer=2, n_head=2, d_model=32)).eval()
    items = all_turn_items(random_games[:2])[:12]
    prefixes = [it["prefix"] for it in items]
    batched = generate_turns(model, prefixes, "cpu", batch=12)
    single = [generate_turns(model, [p], "cpu", batch=1)[0] for p in prefixes]
    assert batched == single
    assert all(len(g) <= 6 for g in batched)
