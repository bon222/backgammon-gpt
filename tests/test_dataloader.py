# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""The (input_ids, loss_mask) stub."""

import pytest

from bgpt.dataloader import load_split
from bgpt.generate import generate, load_games
from bgpt.tokenizers import get_tokenizer, token_kind


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return generate("random", 60, seed=11, out_root=tmp_path_factory.mktemp("d"), workers=2)


@pytest.mark.parametrize("scheme", ["hop", "split", "split_abs"])
def test_arrays_and_masks(dataset, scheme):
    d = load_split(dataset, "train", scheme=scheme)
    tok = get_tokenizer(scheme)
    n, L = d["input_ids"].shape
    assert n == 54 and d["loss_mask"].shape == (n, L) and d["dropped"] == 0
    for row in range(n):
        length = d["lengths"][row]
        tokens = [tok.id_to_token[i] for i in d["input_ids"][row]]
        mask = d["loss_mask"][row]
        assert tokens[0] == "<bos>" and tokens[length - 1] == "<eos>"
        assert all(t == "<pad>" for t in tokens[length:]) and not mask[length:].any()
        assert not mask[0]
        for t, m in zip(tokens[:length], mask[:length]):
            if token_kind(t) in ("dice", "result"):
                assert not m, t
            elif t != "<bos>":
                assert m, t


def test_split_membership(dataset):
    import json
    splits = json.loads((dataset / "splits.json").read_text())
    ids = {g["game_id"]: g["index"] for g in load_games(dataset)}
    for split in ("train", "val", "test"):
        d = load_split(dataset, split)
        assert sorted(ids[g] for g in d["game_ids"]) == splits[split]


def test_too_long_games(dataset):
    d = load_split(dataset, "train", scheme="hop", max_len=400)
    assert d["input_ids"].shape[1] == 400 and d["dropped"] > 0
    assert (d["lengths"] <= 400).all()
    t = load_split(dataset, "train", scheme="hop", max_len=400, too_long="truncate")
    assert t["dropped"] == 0 and t["input_ids"].shape == (54, 400)


def test_custom_mask_kinds(dataset):
    d = load_split(dataset, "val", scheme="hop", mask_kinds=("dice", "result", "player"))
    tok = get_tokenizer("hop")
    for row, ids in enumerate(d["input_ids"]):
        for i, m in zip(ids, d["loss_mask"][row]):
            if tok.id_to_token[i] in ("X", "O"):
                assert not m
