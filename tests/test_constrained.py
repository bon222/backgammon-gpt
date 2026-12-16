# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Checks on constrained decoding: enumeration of legal turns and scoring."""

import numpy as np
import torch
from torch.nn import functional as F

from bgpt.constrained import (enumerate_turns, evaluate_item, sequence_logprobs,
                              summarise_constrained, turn_tokens)
from bgpt.model import GPT, GPTConfig
from bgpt.play_eval import EOT_ID, check_turn, sample_turns
from bgpt.tokenizers import get_tokenizer

TOK = get_tokenizer("hop")


def items_for(games):
    seqs = [np.array(TOK.encode_ids(g), dtype=np.uint8) for g in games]
    split = {"ids": np.concatenate(seqs),
             "offsets": np.concatenate([[0], np.cumsum([len(s) for s in seqs])]),
             "game_index": np.array([g["index"] for g in games])}
    return sample_turns(split, {g["index"]: g for g in games}, list(range(len(games))), 10_000)


def test_true_move_is_among_the_legal_turns(random_games):
    items = items_for(random_games[:4])
    for it in items:
        boards = [b for b, _ in enumerate_turns(it["state"])]
        assert it["true_after"] in boards


def test_every_listed_order_is_legal_and_distinct(random_games):
    items = items_for(random_games[:2])[:60]
    for it in items:
        turns = enumerate_turns(it["state"])
        keys = [str(b) for b, _ in turns]
        assert len(keys) == len(set(keys)), "turns must be distinct boards"
        for board, orders in turns:
            assert orders
            for o in orders:
                assert check_turn(it["state"], o) == board


def test_forced_pass_has_one_option(random_games):
    items = [it for it in items_for(random_games) if it["type"] == "pass"]
    assert items
    for it in items:
        turns = enumerate_turns(it["state"])
        assert len(turns) == 1 and turns[0][1] == [[]]


def test_turn_tokens():
    assert turn_tokens([]) == [TOK.token_to_id["pass"], EOT_ID]
    assert turn_tokens([[13, 8], [6, 5]]) == [TOK.token_to_id["13/8"], TOK.token_to_id["6/5"], EOT_ID]


def test_sequence_logprobs_match_one_at_a_time():
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=128, n_layer=2, n_head=2, d_model=32)).eval()
    prefix = np.array([1, 3, 6, 9], dtype=np.int64)
    conts = [[20, 30, EOT_ID], [40, EOT_ID], [TOK.token_to_id["pass"], EOT_ID]]
    got = sequence_logprobs(model, prefix, conts, "cpu", max_batch_tokens=10)  # forces small batches
    for c, g in zip(conts, got):
        seq = torch.tensor([list(prefix) + c])
        with torch.no_grad():
            logits, _, _ = model(seq[:, :-1])
        lp = F.log_softmax(logits, -1)[0]
        want = sum(float(lp[len(prefix) - 1 + j, t]) for j, t in enumerate(c))
        assert abs(g - want) < 1e-4


def test_evaluate_item_without_engine(random_games):
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=2048, n_layer=2, n_head=2, d_model=32)).eval()
    items = items_for(random_games[:1])[:8]
    rows = [evaluate_item(model, it, "cpu") for it in items]
    for r in rows:
        assert 0.0 < r["legal_mass"] <= 1.0
        assert r["n_turns"] >= 1
    s = summarise_constrained(rows)
    assert s["turns"] == len(rows)
