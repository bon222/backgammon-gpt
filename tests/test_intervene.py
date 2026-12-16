# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-08, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Checks on the causal-intervention code (bgpt/intervene.py)."""

import numpy as np
import torch
from torch.nn import functional as F

from bgpt.board import initial_board, signed_counts
from bgpt.intervene import (EMPTY, HOP_FROM, HOP_TO, N_CLASSES, anchor_probs, batches_by_length,
                            metric, pad, probe_edit, probe_logits, random_like, select)
from bgpt.model import GPT, GPTConfig
from bgpt.play_eval import TOK


def tiny_model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=TOK.vocab_size, block_size=64, n_layer=2, n_head=2, d_model=16)).eval()


def random_probe(C=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"mu": torch.zeros(C), "sd": torch.ones(C),
            "W": torch.randn(24 * N_CLASSES, C, generator=g), "b": torch.zeros(24 * N_CLASSES)}


def test_clean_anchor_probs_match_the_model():
    model = tiny_model()
    rng = np.random.default_rng(0)
    prefixes = [rng.integers(1, TOK.vocab_size, n) for n in (5, 12, 9)]
    x, last = pad(prefixes, [0, 1, 2], "cpu")
    got = anchor_probs(model, x, last)
    for r, p in enumerate(prefixes):  # each row on its own, no padding
        logits, _, _ = model(torch.from_numpy(p).long()[None])
        assert torch.allclose(got[r], F.softmax(logits[0, -1], -1), atol=1e-5)


def test_edit_that_changes_nothing_is_a_clean_run():
    model = tiny_model()
    x, last = pad([np.arange(1, 11)], [0], "cpu")
    clean = anchor_probs(model, x, last)
    assert torch.allclose(anchor_probs(model, x, last, lambda layer, a: a.clone()), clean)
    assert torch.allclose(anchor_probs(model, x, last, lambda layer, a: None), clean)
    shift = torch.randn(16, generator=torch.Generator().manual_seed(0))
    assert not torch.allclose(anchor_probs(model, x, last, lambda layer, a: a + 3 * shift), clean)


def test_probe_edit_changes_only_the_chosen_point():
    probe = random_probe(C=256)  # the real width: 24 x 11 readings from 256 numbers
    a = torch.randn(64, 256, generator=torch.Generator().manual_seed(1))
    point = torch.randint(0, 24, (64,), generator=torch.Generator().manual_seed(2))
    target = torch.full((64,), EMPTY)
    before = probe_logits(probe, a).argmax(-1)
    delta, ok = probe_edit(probe, a, point, target, steps=500)
    after = probe_logits(probe, a + delta).argmax(-1)
    assert ok.float().mean() > 0.9
    rows = torch.arange(64)[ok]
    assert (after[rows, point[ok]] == EMPTY).all()
    keep = torch.ones_like(before, dtype=torch.bool)
    keep[torch.arange(64), point] = False
    assert (after[ok][keep[ok]] == before[ok][keep[ok]]).all()


def test_random_edit_has_the_same_size():
    d = torch.randn(10, 16)
    r = random_like(d, torch.Generator().manual_seed(0))
    assert torch.allclose(r.norm(dim=1), d.norm(dim=1), atol=1e-5)
    assert not torch.allclose(r, d)


def test_hop_tables():
    assert (HOP_FROM[TOK.token_to_id["13/8"]], HOP_TO[TOK.token_to_id["13/8"]]) == (13, 8)
    assert (HOP_FROM[TOK.token_to_id["bar/20"]], HOP_TO[TOK.token_to_id["bar/20"]]) == (25, 20)
    assert (HOP_FROM[TOK.token_to_id["3/off"]], HOP_TO[TOK.token_to_id["3/off"]]) == (3, 0)
    assert HOP_FROM[TOK.token_to_id["eot"]] == -1


def one_hot(token):
    p = np.zeros(TOK.vocab_size, dtype=np.float32)
    p[TOK.token_to_id[token]] = 1.0
    return p


def test_select_and_metric():
    item = {"board": initial_board(), "player": 0, "dice": (6, 4)}
    rel = np.array(signed_counts(item["board"], 0))
    assert rel[13 - 1] > 0 and rel[7 - 1] == 0 and rel[12 - 1] < -1  # the start position
    rng = np.random.default_rng(0)
    assert select("remove", item, one_hot("13/7"), rng) == 13
    assert select("remove", item, one_hot("10/4"), rng) is None  # no checker on 10
    assert select("block", item, one_hot("13/7"), rng) == 7
    assert select("block", item, one_hot("18/12"), rng) is None  # 12 is already blocked
    for _ in range(20):
        q = select("add", item, one_hot("13/7"), rng)
        assert rel[q - 1] == 0 and rel[q - 7] >= -1 and rel[q - 5] >= -1
    probs = (0.5 * one_hot("13/7") + 0.3 * one_hot("13/9") + 0.2 * one_hot("8/4"))[None]
    assert np.isclose(metric("remove", probs, [13])[0], 0.8)
    assert np.isclose(metric("block", probs, [7])[0], 0.5)


def test_batches_cover_everything_once():
    prefixes = [np.zeros(n) for n in np.random.default_rng(0).integers(5, 300, 200)]
    batches = batches_by_length(prefixes, max_batch_tokens=1000)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(200))
    assert all(len(b) * max(len(prefixes[i]) for i in b) <= 1000 or len(b) == 1 for b in batches)


# ------------------------------------------------- multi-token (span) edits
def test_span_edit_that_changes_nothing_is_a_clean_run():
    model = tiny_model()
    prefixes = [np.arange(1, 11), np.arange(3, 20)]
    x, last = pad(prefixes, [0, 1], "cpu")
    clean = anchor_probs(model, x, last)
    assert torch.allclose(anchor_probs(model, x, last, lambda layer, a: a.clone(), span=4), clean)


def test_span_edit_of_only_the_last_token_equals_a_one_token_edit():
    model = tiny_model()
    x, last = pad([np.arange(1, 11), np.arange(3, 20)], [0, 1], "cpu")
    shift = torch.randn(16, generator=torch.Generator().manual_seed(0))

    def last_only(layer, a):
        a = a.clone()
        a[:, -1] += 3 * shift
        return a
    one = anchor_probs(model, x, last, lambda layer, a: a + 3 * shift)
    assert torch.allclose(anchor_probs(model, x, last, last_only, span=4), one, atol=1e-6)


def test_span_edit_of_an_earlier_token_reaches_the_anchor():
    """Editing the oldest token of the span after layer 1 must change the
    anchor's prediction through attention in layer 2."""
    model = tiny_model()
    x, last = pad([np.arange(1, 11)], [0], "cpu")
    clean = anchor_probs(model, x, last)
    shift = torch.randn(16, generator=torch.Generator().manual_seed(0))

    def first_only(layer, a):
        if layer != 1:
            return None
        a = a.clone()
        a[:, 0] += 5 * shift
        return a
    assert not torch.allclose(anchor_probs(model, x, last, first_only, span=4), clean)
