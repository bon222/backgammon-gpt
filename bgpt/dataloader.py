# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Minimal data-loader stub: one split -> (input_ids, loss_mask) arrays.

This is the hand-off point to Aaron's own training code. It does NOT batch,
shuffle, or build a model; it only turns games into padded integer arrays.

    data = load_split("data/random_s0_n5000", "train", scheme="hop", max_len=1024)
    data["input_ids"]   int64 [num_games, max_len]   token ids, right-padded with <pad> (id 0)
    data["loss_mask"]   bool  [num_games, max_len]   True where token i should be PREDICTED
    data["lengths"]     int64 [num_games]            real (unpadded) length of each game
    data["game_ids"]    list of str

How to use the mask in next-token training (the usual one-position shift):
    inputs  = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    mask    = loss_mask[:, 1:]          # only these targets count in the loss
    loss = (cross_entropy(logits, targets, reduction="none") * mask).sum() / mask.sum()

Masked by default (loss_mask False): dice tokens and the result token (the
proposal masks "random dice and result tokens"), plus padding and <bos>.
Which kinds to mask is an open decision, hence the `mask_kinds` argument.
"""

import json
from pathlib import Path

import numpy as np

from .generate import load_games
from .tokenizers import PAD, get_tokenizer, token_kind

DEFAULT_MASK_KINDS = ("dice", "result")


def load_split(dataset_dir, split, scheme="hop", max_len=None,
               mask_kinds=DEFAULT_MASK_KINDS, too_long="drop"):
    """Tokenise every game of `split` ("train"/"val"/"test") in `dataset_dir`.

    max_len   pad/cut every game to this many tokens (None = longest game).
    too_long  "drop" games longer than max_len (default, so no game is ever
              cut short) or "truncate" them to the first max_len tokens.
    Returns a dict of numpy arrays (see module docstring) plus "dropped",
    the number of games that did not fit.
    """
    assert too_long in ("drop", "truncate")
    tok = get_tokenizer(scheme)
    split_ids = set(json.loads((Path(dataset_dir) / "splits.json").read_text())[split])

    sequences, masks, game_ids = [], [], []
    for game in load_games(dataset_dir):
        if game["index"] not in split_ids:
            continue
        tokens = tok.encode(game)
        mask = [token_kind(t) not in mask_kinds for t in tokens]
        mask[0] = False  # <bos> is never a prediction target
        sequences.append([tok.token_to_id[t] for t in tokens])
        masks.append(mask)
        game_ids.append(game["game_id"])

    if max_len is None:
        max_len = max(len(s) for s in sequences)
    keep = [i for i, s in enumerate(sequences) if len(s) <= max_len or too_long == "truncate"]
    dropped = len(sequences) - len(keep)

    pad_id = tok.token_to_id[PAD]
    input_ids = np.full((len(keep), max_len), pad_id, dtype=np.int64)
    loss_mask = np.zeros((len(keep), max_len), dtype=bool)
    lengths = np.zeros(len(keep), dtype=np.int64)
    for row, i in enumerate(keep):
        n = min(len(sequences[i]), max_len)
        input_ids[row, :n] = sequences[i][:n]
        loss_mask[row, :n] = masks[i][:n]
        lengths[row] = n
    return {"input_ids": input_ids, "loss_mask": loss_mask, "lengths": lengths,
            "game_ids": [game_ids[i] for i in keep], "dropped": dropped,
            "vocab": tok.vocab, "scheme": scheme, "max_len": max_len}
