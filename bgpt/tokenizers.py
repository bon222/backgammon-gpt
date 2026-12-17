# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: Aaron chose the 'hop' scheme from the measured comparison (decision 1, docs/decisions_needed.md). Full record: AUTHORSHIP.md.
"""Candidate tokenisations of a game. NOTHING here is frozen: Aaron picks one
(see docs/decisions_needed.md, which compares them with measured numbers).

All schemes share the same turn layout and special tokens:

    <bos>  X d6 d4 <moves> eot   O d3 d3 <moves> eot   O d5 d2 pass eot ...  win_x <eos>

  player    X / O               who is moving (X = OpenSpiel player 0)
  dice      d1..d6, high first  both dice (a double is written twice: d3 d3)
  moves     scheme-specific     the checker hops, in the order they were played
  pass      pass                the roll could not be used at all
  eot       eot                 end of turn
  result    win_x/win_o/no_result
  framing   <pad> <bos> <eos>

They differ only in how ONE hop (a checker moving by one die) is written:

  "hop"       one token per hop, mover-relative standard notation:
              13/8   bar/20 (bar entry)   3/off (bear-off)
  "split"     two tokens per hop, from-point then to-point, mover-relative:
              13 8   bar 20   3 off
  "split_abs" like "split" but points are ABSOLUTE (a1..a24 = OpenSpiel
              index + 1), so the same physical point has the same token
              whoever moves:  X's 13/8 is a12 a17, O's 13/8 is a13 a8

Mover-relative notation = each player counts 24 -> 1 towards home
(see bgpt/board.py). The model never sees a board, only these tokens.

API (same for every scheme):
    tok = get_tokenizer("hop")
    tokens = tok.encode(game)          # game record from bgpt.generate
    decoded = tok.decode(tokens)       # {"turns": [{player, dice, hops}], "winner"}
    ids = tok.encode_ids(game); tok.decode_ids(ids)
    tok.vocab, tok.vocab_size, tok.token_to_id, tok.id_to_token
"""

from .board import BAR, NUM_POINTS, OFF, player_id
from .moves import all_possible_hops, hop_from_absolute, hop_to_absolute, hop_to_string

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
PLAYER_TOKENS = {"x": "X", "o": "O"}
DICE_TOKENS = [f"d{i}" for i in range(1, 7)]
PASS, EOT = "pass", "eot"
RESULT_TOKENS = {"x": "win_x", "o": "win_o", None: "no_result"}

# PAD is first so it gets id 0.
SPECIAL_TOKENS = [PAD, BOS, EOS, "X", "O", *DICE_TOKENS, PASS, EOT, "win_x", "win_o", "no_result"]


class TokenizeError(ValueError):
    """Raised by decode() when a token sequence is not a well-formed game."""


class Tokenizer:
    """Shared turn structure. Subclasses define how one hop is written."""

    name = "base"

    def __init__(self):
        self.vocab = SPECIAL_TOKENS + self.move_vocab()
        assert len(set(self.vocab)) == len(self.vocab), "duplicate tokens"
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = list(self.vocab)

    @property
    def vocab_size(self):
        return len(self.vocab)

    # --- to be defined by each scheme -------------------------------------
    def move_vocab(self):
        raise NotImplementedError

    def hop_to_tokens(self, player, hop):
        raise NotImplementedError

    def read_hop(self, player, tokens, i):
        """Parse one hop starting at tokens[i]; return (hop, next_i)."""
        raise NotImplementedError

    # --- shared -----------------------------------------------------------
    def encode(self, game):
        tokens = [BOS]
        for turn in game["turns"]:
            p = player_id(turn["player"])
            tokens.append(PLAYER_TOKENS[turn["player"]])
            hi, lo = max(turn["dice"]), min(turn["dice"])
            tokens += [f"d{hi}", f"d{lo}"]
            if not turn["hops"]:
                tokens.append(PASS)
            for hop in turn["hops"]:
                tokens += self.hop_to_tokens(p, hop)
            tokens.append(EOT)
        tokens.append(RESULT_TOKENS[game["winner"]])
        tokens.append(EOS)
        return tokens

    def decode(self, tokens):
        tokens = list(tokens)

        def expect(i, allowed, what):
            if i >= len(tokens) or tokens[i] not in allowed:
                got = tokens[i] if i < len(tokens) else "end of sequence"
                raise TokenizeError(f"position {i}: expected {what}, got {got!r}")

        expect(0, {BOS}, "<bos>")
        i, turns = 1, []
        player_of = {v: k for k, v in PLAYER_TOKENS.items()}
        while i < len(tokens) and tokens[i] in player_of:
            player = player_of[tokens[i]]
            expect(i + 1, DICE_TOKENS, "a die")
            expect(i + 2, DICE_TOKENS, "a die")
            d1, d2 = int(tokens[i + 1][1]), int(tokens[i + 2][1])
            if d1 < d2:
                raise TokenizeError(f"position {i + 1}: dice must be written high first")
            i += 3
            hops = []
            if i < len(tokens) and tokens[i] == PASS:
                i += 1
            else:
                while i < len(tokens) and tokens[i] != EOT:
                    hop, i = self.read_hop(player_id(player), tokens, i)
                    hops.append(hop)
                if not hops:
                    raise TokenizeError(f"position {i}: a turn needs hops or 'pass'")
            expect(i, {EOT}, "eot")
            i += 1
            turns.append({"player": player, "dice": [d1, d2], "hops": hops})
        result_of = {v: k for k, v in RESULT_TOKENS.items()}
        expect(i, result_of, "a result token")
        winner = result_of[tokens[i]]
        expect(i + 1, {EOS}, "<eos>")
        if i + 2 != len(tokens):
            raise TokenizeError(f"tokens after <eos> at position {i + 2}")
        return {"turns": turns, "winner": winner}

    def encode_ids(self, game):
        return [self.token_to_id[t] for t in self.encode(game)]

    def decode_ids(self, ids):
        return self.decode([self.id_to_token[i] for i in ids])


def _point_token(p):
    return "bar" if p == BAR else "off" if p == OFF else str(p)


def _parse_point(tok, allowed):
    if tok == "bar":
        p = BAR
    elif tok == "off":
        p = OFF
    elif tok.isdigit():
        p = int(tok)
    else:
        raise TokenizeError(f"not a point token: {tok!r}")
    if p not in allowed:
        raise TokenizeError(f"point token {tok!r} not allowed here")
    return p


FROM_POINTS = set(range(1, NUM_POINTS + 1)) | {BAR}  # a hop starts on a point or the bar
TO_POINTS = set(range(1, NUM_POINTS + 1)) | {OFF}  # and ends on a point or off


class HopTokenizer(Tokenizer):
    """Scheme "hop": one token per hop, e.g. '13/8', 'bar/20', '3/off'."""

    name = "hop"

    def move_vocab(self):
        return [hop_to_string(h) for h in all_possible_hops()]

    def hop_to_tokens(self, player, hop):
        return [hop_to_string(hop)]

    def read_hop(self, player, tokens, i):
        tok = tokens[i]
        if tok not in self.token_to_id or "/" not in tok:
            raise TokenizeError(f"position {i}: expected a hop token, got {tok!r}")
        f, t = tok.split("/")
        return [_parse_point(f, FROM_POINTS), _parse_point(t, TO_POINTS)], i + 1


class SplitTokenizer(Tokenizer):
    """Scheme "split": a from-point token then a to-point token, e.g. '13' '8'."""

    name = "split"

    def move_vocab(self):
        return ["bar"] + [str(p) for p in range(NUM_POINTS, 0, -1)] + ["off"]

    def hop_to_tokens(self, player, hop):
        return [_point_token(hop[0]), _point_token(hop[1])]

    def read_hop(self, player, tokens, i):
        if i + 1 >= len(tokens):
            raise TokenizeError(f"position {i}: hop cut off")
        frm = _parse_point(tokens[i], FROM_POINTS)
        to = _parse_point(tokens[i + 1], TO_POINTS)
        return [frm, to], i + 2


class SplitAbsTokenizer(Tokenizer):
    """Scheme "split_abs": like "split" but absolute points 'a1'..'a24'."""

    name = "split_abs"

    def move_vocab(self):
        return ["bar"] + [f"a{p}" for p in range(1, NUM_POINTS + 1)] + ["off"]

    def hop_to_tokens(self, player, hop):
        f, t = hop_to_absolute(player, hop)
        return [f"a{f}" if f != BAR else "bar", f"a{t}" if t != OFF else "off"]

    def read_hop(self, player, tokens, i):
        if i + 1 >= len(tokens):
            raise TokenizeError(f"position {i}: hop cut off")

        def parse(tok, allowed):
            if tok in ("bar", "off"):
                return _parse_point(tok, allowed)
            if not (tok.startswith("a") and tok[1:].isdigit() and 1 <= int(tok[1:]) <= NUM_POINTS):
                raise TokenizeError(f"position {i}: not an absolute point token: {tok!r}")
            return int(tok[1:])

        f = parse(tokens[i], FROM_POINTS)
        t = parse(tokens[i + 1], TO_POINTS)
        return hop_from_absolute(player, [f, t]), i + 2


SCHEMES = {cls.name: cls for cls in (HopTokenizer, SplitTokenizer, SplitAbsTokenizer)}


def get_tokenizer(name):
    """Return a tokenizer by scheme name: hop (used), split or split_abs."""
    return SCHEMES[name]()


def token_kind(token):
    """Category of a token, used for loss masks and statistics."""
    if token in (PAD, BOS, EOS):
        return "framing"
    if token in ("X", "O"):
        return "player"
    if token in DICE_TOKENS:
        return "dice"
    if token == PASS:
        return "pass"
    if token == EOT:
        return "eot"
    if token in RESULT_TOKENS.values():
        return "result"
    return "move"
