# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Tokenise a dataset ONCE and store it as flat numpy arrays (the training cache).

Why a cache? Training reads the same 200k+ games many times. Re-parsing the
JSON each time would be slow, and a padded [games, 1536] int64 array would be
2+ GB. Instead every game's tokens are concatenated into ONE flat uint8 array
(the hop vocabulary has 151 tokens, which fits in a byte), plus an `offsets`
array that says where each game starts:

    c = load_cache("data/random_s1_n200000")["train"]
    c["ids"]         uint8 [total tokens]       all games back to back
    c["mask"]        bool  [total tokens]       True = predict this token (loss counts)
    c["offsets"]     int64 [games + 1]          game g = ids[offsets[g] : offsets[g + 1]]
    c["game_index"]  int64 [games]              the game's index in games.jsonl.gz

Games are dropped (and counted in stats.json) if they are longer than the
context length, or if they hit OpenSpiel's turn cap and have no result
(decisions 2 and 8.4 in docs/decisions_needed.md).

    uv run python -m bgpt.cache data/random_s1_n200000 data/gnubg_s1_n300000
"""

import argparse
import gzip
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .dataloader import DEFAULT_MASK_KINDS
from .tokenizers import get_tokenizer, token_kind

SPLITS = ("train", "val", "test")
_W = {}  # per-worker state (tokenizer, split lookup)


def cache_dir(dataset_dir, scheme="hop", max_len=1536):
    """Folder that holds the tokenised cache of one dataset."""
    return Path(dataset_dir) / f"cache_{scheme}_L{max_len}"


def _init(scheme, split_of, max_len, mask_kinds):
    tok = get_tokenizer(scheme)
    _W.update(tok=tok, split_of=split_of, max_len=max_len, mask_kinds=set(mask_kinds))


def _encode_line(line):
    """One JSON line -> (split, game index, ids, mask) or (split, index, reason, None)."""
    game = json.loads(line)
    split = _W["split_of"][game["index"]]
    if game["winner"] is None:
        return split, game["index"], "no_result", None
    tok = _W["tok"]
    tokens = tok.encode(game)
    if len(tokens) > _W["max_len"]:
        return split, game["index"], "too_long", None
    ids = np.array([tok.token_to_id[t] for t in tokens], dtype=np.uint8)
    mask = np.array([token_kind(t) not in _W["mask_kinds"] for t in tokens], dtype=bool)
    mask[0] = False  # <bos> is never a prediction target
    return split, game["index"], ids, mask


def build_cache(dataset_dir, scheme="hop", max_len=1536, mask_kinds=DEFAULT_MASK_KINDS,
                workers=8):
    """Tokenise every game once and save each split as flat arrays; games longer than max_len
    are dropped and counted in stats.json."""
    dataset_dir = Path(dataset_dir)
    splits = json.loads((dataset_dir / "splits.json").read_text())
    split_of = {i: s for s in SPLITS for i in splits[s]}
    parts = {s: {"ids": [], "mask": [], "game_index": []} for s in SPLITS}
    dropped = {s: {"too_long": 0, "no_result": 0} for s in SPLITS}

    t0 = time.time()
    with gzip.open(dataset_dir / "games.jsonl.gz", "rt", encoding="utf-8") as f, \
            Pool(workers, initializer=_init,
                 initargs=(scheme, split_of, max_len, mask_kinds)) as pool:
        for split, index, ids, mask in pool.imap(_encode_line, f, chunksize=256):
            if mask is None:  # `ids` holds the reason the game was dropped
                dropped[split][ids] += 1
                continue
            parts[split]["ids"].append(ids)
            parts[split]["mask"].append(mask)
            parts[split]["game_index"].append(index)

    out = cache_dir(dataset_dir, scheme, max_len)
    out.mkdir(exist_ok=True)
    stats = {"dataset": dataset_dir.name, "scheme": scheme, "max_len": max_len,
             "mask_kinds": list(mask_kinds), "dropped": dropped, "splits": {}}
    for s in SPLITS:
        lengths = np.array([len(x) for x in parts[s]["ids"]], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        np.savez(out / f"{s}.npz",
                 ids=np.concatenate(parts[s]["ids"]),
                 mask=np.concatenate(parts[s]["mask"]),
                 offsets=offsets,
                 game_index=np.array(parts[s]["game_index"], dtype=np.int64))
        stats["splits"][s] = {
            "games": int(len(lengths)),
            "tokens": int(lengths.sum()),
            "loss_tokens": int(sum(m.sum() for m in parts[s]["mask"])),
            "mean_len": float(lengths.mean()),
            "max_len": int(lengths.max()),
        }
    stats["seconds"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_cache(dataset_dir, scheme="hop", max_len=1536, splits=SPLITS):
    """Load the cached splits (and their stats) written by build_cache."""
    out = cache_dir(dataset_dir, scheme, max_len)
    result = {}
    for s in splits:
        with np.load(out / f"{s}.npz") as z:
            result[s] = {k: z[k] for k in z.files}
    result["stats"] = json.loads((out / "stats.json").read_text())
    return result


def main(argv=None):
    """Command line: build the cache for one or more dataset folders."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("datasets", nargs="+", help="dataset folders under data/")
    ap.add_argument("--scheme", default="hop")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    for d in args.datasets:
        stats = build_cache(d, args.scheme, args.max_len, workers=args.workers)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
