# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Checks on the probe labels and the probe fitting code."""

import numpy as np
import torch

from bgpt.board import initial_board
from bgpt.model import GPT, GPTConfig
from bgpt.probe import (bootstrap_ci, collect, fit_classifier, fit_ridge, game_labels,
                        predict_classes, predict_ridge, to_classes, turn_type)
from bgpt.tokenizers import get_tokenizer


def test_class_mapping_caps_at_five():
    assert list(to_classes([-15, -5, -4, -1, 0, 1, 2, 5, 9])) == [0, 0, 1, 4, 5, 6, 7, 10, 10]


def test_labels_use_the_player_to_move_next(random_games):
    """After X's turn, 'mine' must be O's checkers (O moves next), and vice versa."""
    game = random_games[0]
    lab = game_labels(game)
    assert lab["rel_signed"].shape == (len(game["turns"]), 24)
    for t, turn in enumerate(game["turns"]):
        board = turn["board"]
        nxt = "o" if turn["player"] == "x" else "x"
        # mine (positive) total on the board == next player's checkers on points
        mine_total = int(lab["rel_signed"][t][lab["rel_signed"][t] > 0].sum())
        assert mine_total == sum(board[nxt])
        # regression row: pip diff, bar mine/theirs, off mine/theirs
        _, bar_m, bar_t, off_m, off_t = lab["reg"][t]
        p = 0 if nxt == "x" else 1
        assert (bar_m, bar_t, off_m, off_t) == (board["bar"][p], board["bar"][1 - p],
                                                 board["off"][p], board["off"][1 - p])


def test_absolute_labels_are_x_positive():
    b = initial_board()
    game = {"turns": [{"player": "x", "board": b, "hits": [], "hops": [[13, 8]]}]}
    lab = game_labels(game)
    assert lab["abs_signed"][0][0] == 2  # X has 2 checkers on OpenSpiel index 0
    assert lab["abs_signed"][0][23] == -2  # O has 2 on index 23


def test_turn_types():
    assert turn_type({"hits": [False, True], "hops": [[6, 0], [5, 2]]}) == "hit"
    assert turn_type({"hits": [False], "hops": [[3, 0]]}) == "bearoff"
    assert turn_type({"hits": [], "hops": []}) == "ordinary"  # a pass


def test_collect_one_position_per_turn(random_games):
    """collect() must return exactly one activation per turn, with labels in
    the same order as the turns."""
    tok = get_tokenizer("hop")
    games = random_games[:3]
    seqs = [np.array(tok.encode_ids(g), dtype=np.uint8) for g in games]
    split = {"ids": np.concatenate(seqs),
             "offsets": np.concatenate([[0], np.cumsum([len(s) for s in seqs])]),
             "game_index": np.array([g["index"] for g in games])}
    records = {g["index"]: g for g in games}
    model = GPT(GPTConfig(block_size=2048, n_layer=2, n_head=2, d_model=16))
    out = collect(model, split, [0, 1, 2], records, "cpu")
    n_turns = sum(len(g["turns"]) for g in games)
    assert out["acts"].shape == (n_turns, 3, 16)
    assert out["rel11"].shape == (n_turns, 24)
    # labels of a game appear in turn order
    first = [i for i in range(3) if out["game"][0] == i][0]
    expected = to_classes(game_labels(games[first])["rel_signed"][0])
    assert (out["rel11"][0] == expected).all()


def test_linear_probe_learns_a_linear_rule():
    """On data where the class IS a linear function of x, the probe must
    nearly always be right; this checks the fitting code, not the model."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 8)).astype(np.float32)
    y = np.stack([(x[:, 0] > 0).astype(np.int64), (x[:, 1] + x[:, 2] > 0).astype(np.int64)], 1)
    lin = fit_classifier(x, y, 2, "cpu", steps=1000)
    acc = (predict_classes(lin, x, 2, "cpu") == y).mean()
    assert acc > 0.97, acc


def test_ridge_recovers_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 5))
    y = x @ np.array([[1.0], [-2.0], [0.0], [0.5], [3.0]]) + 4.0
    w = fit_ridge(x, y, lam=1e-6)
    assert np.allclose(predict_ridge(w, x), y, atol=1e-3)


def test_bootstrap_ci_contains_the_estimate():
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(200), 10)
    num = rng.integers(0, 25, size=2000).astype(float)
    den = np.full(2000, 24.0)
    lo, hi = bootstrap_ci(num, den, games)
    assert lo <= num.sum() / den.sum() <= hi


def test_load_games_by_index_reads_generator_format(tmp_path, random_games):
    """Records are written exactly as bgpt/generate.py writes them (compact
    JSON); load_games_by_index must find the wanted ones and only those."""
    import gzip
    import json

    from bgpt.probe import load_games_by_index

    with gzip.open(tmp_path / "games.jsonl.gz", "wt", encoding="utf-8") as f:
        for g in random_games[:12]:
            f.write(json.dumps(g, separators=(",", ":")) + "\n")
    wanted = [random_games[3]["index"], random_games[10]["index"]]
    found = load_games_by_index(tmp_path, wanted, workers=2)
    assert sorted(found) == sorted(wanted)
    assert found[wanted[0]]["turns"] == random_games[3]["turns"]


def test_board_key_identifies_positions(random_games):
    from bgpt.probe import board_key
    b = random_games[0]["turns"][5]["board"]
    copy = {k: list(v) for k, v in b.items()}
    assert board_key(b, 0) == board_key(copy, 0)
    assert board_key(b, 0) != board_key(b, 1)  # who moves next is part of the position
    copy["x"][0] += 1
    assert board_key(b, 0) != board_key(copy, 0)


def test_metrics_confusion_and_unseen():
    from bgpt.probe import classification_metrics
    rng = np.random.default_rng(0)
    true = rng.integers(0, 3, size=(50, 24))
    pred = true.copy()
    pred[:10, 0] = (pred[:10, 0] + 1) % 3  # 10 wrong cells, all on point 1
    seen = np.zeros(50, dtype=bool)
    seen[:10] = True  # the wrong ones are all "seen"
    m = classification_metrics(pred, true, 3, np.zeros(50, dtype=int), np.arange(50), seen=seen)
    assert np.array(m["confusion"]).sum() == 50 * 24
    assert np.trace(np.array(m["confusion"])) == 50 * 24 - 10
    assert m["per_point_acc"][0] == 0.8 and m["per_point_acc"][1] == 1.0
    assert m["seen_frac"] == 0.2 and m["unseen"]["acc"] == 1.0


def test_dice_anchor_reads_the_next_turns_low_die(random_games):
    """anchor='dice' must read the low-die token of turn t+1 and keep the
    labels of turn t; the last turn (no next turn) is dropped."""
    tok = get_tokenizer("hop")
    games = random_games[:2]
    seqs = [np.array(tok.encode_ids(g), dtype=np.uint8) for g in games]
    split = {"ids": np.concatenate(seqs),
             "offsets": np.concatenate([[0], np.cumsum([len(s) for s in seqs])]),
             "game_index": np.array([g["index"] for g in games])}
    records = {g["index"]: g for g in games}

    class TokenEcho(torch.nn.Module):
        """Fake model whose 'residual stream' is just the token id, so we can
        see which token each position was read at."""
        def forward(self, x, return_resid=False):
            r = x.float().unsqueeze(-1)
            return None, None, [r, r]

    out_eot = collect(TokenEcho(), split, [0, 1], records, "cpu", anchor="eot")
    out_dice = collect(TokenEcho(), split, [0, 1], records, "cpu", anchor="dice")
    n_turns = sum(len(g["turns"]) for g in games)
    assert len(out_dice["type"]) == n_turns - 2  # one dropped per game
    read = {tok.id_to_token[int(v)] for v in out_dice["acts"][:, 0, 0]}
    assert read <= {f"d{i}" for i in range(1, 7)}  # always a die
    assert {tok.id_to_token[int(v)] for v in out_eot["acts"][:, 0, 0]} == {"eot"}
    # labels of the first game's first turn are the same under both anchors
    assert (out_dice["rel11"][0] == out_eot["rel11"][0]).all()
    # the two in-between positions used by the span-4 causal edit
    out_player = collect(TokenEcho(), split, [0, 1], records, "cpu", anchor="player")
    out_die1 = collect(TokenEcho(), split, [0, 1], records, "cpu", anchor="die1")
    assert {tok.id_to_token[int(v)] for v in out_player["acts"][:, 0, 0]} <= {"X", "O"}
    assert {tok.id_to_token[int(v)] for v in out_die1["acts"][:, 0, 0]} <= {f"d{i}" for i in range(1, 7)}
    assert (out_player["acts"][:, 0, 0] != out_dice["acts"][:, 0, 0]).any()
    for k in ("rel11", "type", "game"):
        assert (out_player[k] == out_dice[k]).all() and (out_die1[k] == out_dice[k]).all()


def test_mlp_probe_learns_a_nonlinear_rule():
    """XOR-like target: no linear probe can do it, a one-hidden-layer MLP can."""
    from bgpt.probe import fit_mlp_classifier
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 4)).astype(np.float32)
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(np.int64)[:, None]
    lin = fit_classifier(x, y, 2, "cpu", steps=800)
    mlp = fit_mlp_classifier(x, y, 2, "cpu", hidden=32, steps=800)
    lin_acc = (predict_classes(lin, x, 2, "cpu") == y).mean()
    mlp_acc = (predict_classes(mlp, x, 2, "cpu") == y).mean()
    assert lin_acc < 0.7 and mlp_acc > 0.9, (lin_acc, mlp_acc)


def test_prev_frame_is_the_player_who_just_moved(random_games):
    """prev_signed is the board from the view of the turn's own player:
    their checkers positive."""
    game = random_games[1]
    lab = game_labels(game)
    for t, turn in enumerate(game["turns"]):
        mine_total = int(lab["prev_signed"][t][lab["prev_signed"][t] > 0].sum())
        assert mine_total == sum(turn["board"][turn["player"]])
