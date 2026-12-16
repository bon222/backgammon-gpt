# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Replay tests: tokens -> decode -> OpenSpiel must rebuild EVERY saved board.

Why this matters: the saved boards are the probe labels. If replaying the
tokens did not reproduce them exactly, either the tokens lose information
(the model could not know the board even in principle) or the labels are
wrong. Both would make the probing results meaningless.
"""

import copy

import pyspiel
import pytest

from bgpt.generate import play_game
from bgpt.players import RandomPlayer
from bgpt.replay import ReplayError, replay, replay_actions
from bgpt.tokenizers import SCHEMES, get_tokenizer

SCHEME_NAMES = sorted(SCHEMES)


def saved_boards(game):
    return [t["board"] for t in game["turns"]]


def is_double(t):
    return t["dice"][0] == t["dice"][1]


# Each edge case is a test on a turn record.
EDGE_CASES = {
    "double_all_four_hops": lambda t: is_double(t) and len(t["hops"]) == 4,
    "hit": lambda t: any(t["hits"]),
    "bar_entry": lambda t: any(h[0] == 25 for h in t["hops"]),
    "bear_off": lambda t: any(h[1] == 0 for h in t["hops"]),
    "forced_pass": lambda t: len(t["hops"]) == 0,
    "partial_play_one_die": lambda t: not is_double(t) and len(t["hops"]) == 1,
    "partial_double": lambda t: is_double(t) and 0 < len(t["hops"]) < 4,
}
# Which token(s) each edge case must show up as, per scheme (for 'hop').
EDGE_TOKEN_CHECK = {
    "forced_pass": lambda toks: "pass" in toks,
    "bar_entry": lambda toks: any(t.startswith("bar/") for t in toks),
    "bear_off": lambda toks: any(t.endswith("/off") for t in toks),
}


def find_game_with(case, max_seed=2000):
    """First random-play game (seed 0, 1, 2, ...) that contains `case`.
    Deterministic, so the same game is tested every time."""
    game = pyspiel.load_game("backgammon")
    player = RandomPlayer()
    for seed in range(max_seed):
        turns, winner = play_game(game, (player, player), seed)
        hits = [i for i, t in enumerate(turns) if EDGE_CASES[case](t)]
        if hits:
            return {"game_id": f"edge-{case}-{seed}", "turns": turns, "winner": winner}, hits
    raise AssertionError(f"no game with {case} in {max_seed} seeds")


@pytest.mark.parametrize("scheme", SCHEME_NAMES)
def test_replay_reproduces_every_board(scheme, all_games):
    tok = get_tokenizer(scheme)
    for g in all_games:
        boards, winner = replay(tok.decode(tok.encode(g)))
        assert boards == saved_boards(g), g["game_id"]
        assert winner == g["winner"]


@pytest.mark.parametrize("case", sorted(EDGE_CASES))
@pytest.mark.parametrize("scheme", SCHEME_NAMES)
def test_edge_case(case, scheme):
    game, turn_ids = find_game_with(case)
    tok = get_tokenizer(scheme)
    tokens = tok.encode(game)
    if scheme == "hop" and case in EDGE_TOKEN_CHECK:
        assert EDGE_TOKEN_CHECK[case](tokens)
    decoded = tok.decode(tokens)
    for i in turn_ids:  # the edge-case turns survive the round trip unchanged
        assert decoded["turns"][i]["hops"] == game["turns"][i]["hops"]
    boards, _ = replay(decoded)
    assert boards == saved_boards(game)


def test_hit_flags_match_bar_counts(all_games):
    """During X's turn O's bar can only grow by X's hits (and vice versa)."""
    for g in all_games:
        prev_bar = [0, 0]
        for t in g["turns"]:
            opp = 1 if t["player"] == "x" else 0
            assert t["board"]["bar"][opp] - prev_bar[opp] == sum(t["hits"])
            prev_bar = t["board"]["bar"]


def test_stored_actions_replay_too(all_games):
    for g in all_games:
        assert replay_actions(g) == saved_boards(g)


# ---------------------------------------------------------------- the test has teeth
def test_replay_rejects_illegal_hop(random_games):
    g = random_games[0]
    decoded = get_tokenizer("hop").decode(get_tokenizer("hop").encode(g))
    bad = copy.deepcopy(decoded)
    frm, to = bad["turns"][0]["hops"][0]
    bad["turns"][0]["hops"][0] = [frm, to - 1 if to > 1 else to + 1]  # wrong landing point
    with pytest.raises(ReplayError):
        replay(bad)


def test_replay_rejects_wrong_player(random_games):
    decoded = get_tokenizer("hop").decode(get_tokenizer("hop").encode(random_games[0]))
    bad = copy.deepcopy(decoded)
    bad["turns"][1]["player"] = bad["turns"][0]["player"]  # same player twice in a row
    with pytest.raises(ReplayError):
        replay(bad)


def test_replay_rejects_missing_hop(random_games):
    decoded = get_tokenizer("hop").decode(get_tokenizer("hop").encode(random_games[0]))
    bad = copy.deepcopy(decoded)
    t = next(t for t in bad["turns"] if len(t["hops"]) == 2)
    t["hops"] = t["hops"][:1]  # the rules force both dice to be used here
    with pytest.raises(ReplayError):
        replay(bad)


def test_replay_rejects_truncated_game(random_games):
    decoded = get_tokenizer("hop").decode(get_tokenizer("hop").encode(random_games[0]))
    decoded["turns"] = decoded["turns"][:-1]
    with pytest.raises(ReplayError):
        replay(decoded)


def test_wrong_board_label_is_detected(random_games):
    """If a saved label were wrong, the replay comparison would catch it."""
    g = copy.deepcopy(random_games[0])
    g["turns"][3]["board"]["x"][5] += 1
    boards, _ = replay(get_tokenizer("split").decode(get_tokenizer("split").encode(g)))
    assert boards != saved_boards(g)
