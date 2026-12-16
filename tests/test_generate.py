# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""The generator: reproducibility, file format, manifest and game-level splits."""

import gzip
import json

from bgpt.board import check_board
from bgpt.generate import generate, load_games
from bgpt.splits import make_splits


def _read(path):
    with gzip.open(path, "rt") as f:
        return f.read()


def test_generate_is_reproducible_and_worker_independent(tmp_path):
    a = generate("random", 30, seed=7, out_root=tmp_path / "a", workers=1)
    b = generate("random", 30, seed=7, out_root=tmp_path / "b", workers=3)
    assert _read(a / "games.jsonl.gz") == _read(b / "games.jsonl.gz")
    assert (a / "splits.json").read_text() == (b / "splits.json").read_text()
    c = generate("random", 30, seed=8, out_root=tmp_path / "c", workers=2)
    assert _read(a / "games.jsonl.gz") != _read(c / "games.jsonl.gz")


def test_dataset_files_and_manifest(tmp_path):
    out = generate("heuristic", 40, seed=3, out_root=tmp_path, workers=2)
    m = json.loads((out / "manifest.json").read_text())
    for key in ("regime", "seed", "num_games", "git", "settings", "created", "timing", "split"):
        assert key in m
    assert m["regime"] == "heuristic" and m["seed"] == 3 and m["num_games"] == 40
    games = list(load_games(out))
    assert [g["index"] for g in games] == list(range(40))
    for g in games:
        assert g["winner"] in ("x", "o")
        for t in g["turns"]:
            check_board(t["board"])
            assert len(t["hops"]) == len(t["hits"])
        # the winner has borne off all 15 checkers on the last turn
        side = 0 if g["winner"] == "x" else 1
        assert g["turns"][-1]["board"]["off"][side] == 15
        assert g["turns"][-1]["player"] == g["winner"]
    assert m["stats"]["total_turns"] == sum(len(g["turns"]) for g in games)


def test_splits_are_by_game_and_disjoint():
    s = make_splits(1000, seed=0)
    train, val, test = set(s["train"]), set(s["val"]), set(s["test"])
    assert len(train) == 900 and len(val) == 50 and len(test) == 50
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(range(1000))
    assert make_splits(1000, seed=0) == s  # deterministic
    assert make_splits(1000, seed=1) != s
