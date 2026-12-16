# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""encode/decode round trips for every candidate tokenisation."""

import pytest

from bgpt.moves import all_possible_hops
from bgpt.tokenizers import SCHEMES, SPECIAL_TOKENS, TokenizeError, get_tokenizer, token_kind

SCHEME_NAMES = sorted(SCHEMES)

# A tiny hand-made "game" (it does not need to be legal to test the format):
# X plays 31 as 8/5 6/5, O enters from the bar with 64 and bears off... and
# then O passes with 66. Expected tokens were written out by hand.
TOY = {"turns": [
    {"player": "x", "dice": [3, 1], "hops": [[8, 5], [6, 5]]},
    {"player": "o", "dice": [6, 4], "hops": [[25, 19], [4, 0]]},
    {"player": "o", "dice": [6, 6], "hops": []},
], "winner": "o"}

TOY_EXPECTED = {
    "hop": "<bos> X d3 d1 8/5 6/5 eot O d6 d4 bar/19 4/off eot O d6 d6 pass eot win_o <eos>",
    "split": "<bos> X d3 d1 8 5 6 5 eot O d6 d4 bar 19 4 off eot O d6 d6 pass eot win_o <eos>",
    # X's point p is OpenSpiel index 24-p, i.e. absolute a(25-p): 8->a17, 5->a20, 6->a19.
    # O's point p is index p-1, i.e. absolute a(p): 19->a19.
    "split_abs": "<bos> X d3 d1 a17 a20 a19 a20 eot O d6 d4 bar a19 a4 off eot O d6 d6 pass eot win_o <eos>",
}


@pytest.mark.parametrize("scheme", SCHEME_NAMES)
def test_toy_game_exact_tokens(scheme):
    tok = get_tokenizer(scheme)
    assert " ".join(tok.encode(TOY)) == TOY_EXPECTED[scheme]
    assert tok.decode(tok.encode(TOY)) == TOY


@pytest.mark.parametrize("scheme", SCHEME_NAMES)
def test_roundtrip_on_generated_games(scheme, all_games):
    """decode(encode(game)) reproduces every turn (player, dice, hops) and the winner."""
    tok = get_tokenizer(scheme)
    for g in all_games:
        decoded = tok.decode(tok.encode(g))
        expected = [{"player": t["player"], "dice": t["dice"], "hops": t["hops"]} for t in g["turns"]]
        assert decoded["turns"] == expected, g["game_id"]
        assert decoded["winner"] == g["winner"]
        assert tok.decode_ids(tok.encode_ids(g)) == decoded


@pytest.mark.parametrize("scheme", SCHEME_NAMES)
def test_vocab(scheme):
    tok = get_tokenizer(scheme)
    assert tok.vocab[0] == "<pad>" and tok.token_to_id["<pad>"] == 0
    assert tok.vocab[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
    # every geometrically possible hop can be written
    for player in (0, 1):
        for hop in all_possible_hops():
            for t in tok.hop_to_tokens(player, hop):
                assert t in tok.token_to_id, (scheme, hop, t)


def test_vocab_sizes():
    # 16 shared tokens; 135 possible hops; 24 points + bar + off = 26
    assert len(SPECIAL_TOKENS) == 16
    assert len(all_possible_hops()) == 135
    assert {n: get_tokenizer(n).vocab_size for n in SCHEMES} == {"hop": 151, "split": 42, "split_abs": 42}


@pytest.mark.parametrize("scheme", SCHEME_NAMES)
@pytest.mark.parametrize("corrupt", [
    lambda t: t[1:],                              # missing <bos>
    lambda t: t[:-1],                             # missing <eos>
    lambda t: t + ["eot"],                        # junk after <eos>
    lambda t: [x for x in t if x != "eot"],       # no end-of-turn markers
    lambda t: t[:2] + ["d1", "d3"] + t[4:],       # dice not high-first
    lambda t: t[:4] + ["pass", "pass"] + t[4:],   # 'pass' twice
    lambda t: t[:4] + ["???"] + t[4:],            # unknown token
])
def test_decode_rejects_malformed(scheme, corrupt):
    tok = get_tokenizer(scheme)
    with pytest.raises(TokenizeError):
        tok.decode(corrupt(tok.encode(TOY)))


def test_token_kinds():
    tok = get_tokenizer("hop")
    kinds = [token_kind(t) for t in tok.encode(TOY)]
    assert kinds[:7] == ["framing", "player", "dice", "dice", "move", "move", "eot"]
    assert kinds[-2:] == ["result", "framing"]
    assert "pass" in kinds
