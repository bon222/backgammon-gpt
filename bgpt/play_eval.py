# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: legal-move rate and engine agreement are metrics from Aaron's proposal. Full record: AUTHORSHIP.md.
"""Behavioural evaluation: does the model PLAY legal (and good) backgammon?

For a sample of turns from held-out test games:
  1. give the model the true game up to this turn's dice:  ... eot  X d6 d4
  2. let it generate the move itself, token by token, until it writes `eot`
     (greedy = always the most likely token; sampled = draw from its distribution)
  3. check the generated hops in OpenSpiel at the true position. "Legal" means
     the hops form one COMPLETE legal turn: every rule (both dice if possible,
     the larger-die rule, entering from the bar first, ...) is enforced by
     OpenSpiel's legal actions, and the turn must end exactly where the model
     wrote `eot`.
  4. compare with GNU Backgammon's best move (0-ply): same resulting board =
     agreement; equity loss = how much worse the model's position is,
     in gnubg's own evaluation (only for legal moves).

Also here: held-out cross-entropy split by token kind, and the no-context
baseline (predict every token from its overall frequency).
"""

import numpy as np
import pyspiel
import torch
from torch.nn import functional as F

from .board import NUM_CHECKERS, PLAYERS, read_board
from .moves import apply_hop, dice_to_outcome, find_action_for_hops
from .probe import TURN_TYPES, turn_type
from .tokenizers import EOT, PASS, get_tokenizer, token_kind
from .train import collate, sorted_batches

TOK = get_tokenizer("hop")
EOT_ID = TOK.token_to_id[EOT]
MAX_NEW = 6  # a turn has at most 4 hops + eot (or pass + eot)
PLAY_TYPES = ("pass",) + TURN_TYPES  # the TRUE turn's category


# ------------------------------------------------------------------ legality
def check_turn(state, hops):
    """Play `hops` (in this order) from `state`, which must be at the mover's
    first decision node with the dice already rolled.

    Returns the board after the turn if the hops are one complete legal turn,
    else None. On a double OpenSpiel asks the same player twice; we keep
    feeding hops until the turn passes to the opponent (as bgpt/replay.py).
    """
    s = state.clone()
    p = s.current_player()
    hops = [list(h) for h in hops]
    try:
        while not s.is_terminal() and s.current_player() == p:
            action, k = find_action_for_hops(s, hops)
            s.apply_action(action)
            hops = hops[k:]
    except ValueError:
        return None
    if hops:  # hops left over after the turn ended: too many hops
        return None
    return read_board(s)


def parse_generated(token_ids):
    """Generated tokens (up to and including eot) -> list of hops, or None if
    the tokens are not a well-formed move (e.g. a dice token, or no eot)."""
    toks = [TOK.id_to_token[i] for i in token_ids]
    if EOT not in toks:
        return None
    toks = toks[:toks.index(EOT)]
    if toks == [PASS]:
        return []
    hops = []
    for t in toks:
        if token_kind(t) != "move":
            return None
        hop, _ = TOK.read_hop(None, [t], 0)  # hop tokens do not depend on the player
        hops.append(hop)
    return hops if hops else None


# ------------------------------------------------------------------ sampling turns
def sample_turns(split, records, games, turns_per_game, seed=0):
    """Pick turns to test and rebuild the exact OpenSpiel state before each.

    Returns a list of dicts: game row, turn number, prefix token ids (up to
    and including the dice), the state at the mover's decision node, the
    board there, the true turn's category, and the true board after the turn.
    """
    rng = np.random.default_rng(seed)
    bg = pyspiel.load_game("backgammon")
    items = []
    for g in games:
        ids = split["ids"][split["offsets"][g]:split["offsets"][g + 1]]
        rec = records[int(split["game_index"][g])]
        eots = np.nonzero(ids == EOT_ID)[0]
        n = len(rec["turns"])
        assert len(eots) == n
        chosen = set(rng.choice(n, size=min(turns_per_game, n), replace=False).tolist())
        state = bg.new_initial_state()
        for t, turn in enumerate(rec["turns"]):
            p = PLAYERS.index(turn["player"])
            state.apply_action(dice_to_outcome(turn["dice"], opening_player=p if t == 0 else None))
            if t in chosen:
                start = 1 if t == 0 else eots[t - 1] + 1  # the player token of turn t
                items.append({
                    "game": int(g), "turn": t, "player": p, "dice": tuple(turn["dice"]),
                    "prefix": ids[:start + 3].astype(np.int64),  # player + 2 dice
                    "state": state.clone(), "board": read_board(state),
                    "type": "pass" if not turn["hops"] else turn_type(turn),
                    "true_after": turn["board"],
                })
            for a in turn["actions"]:
                state.apply_action(a)
    return items


# ------------------------------------------------------------------ generation
@torch.no_grad()
def generate_turns(model, prefixes, device, greedy=True, temperature=1.0, batch=32, seed=0):
    """Continue every prefix until eot (or MAX_NEW tokens). Returns lists of
    generated token ids. Prefixes are right-padded; because attention is
    causal, padding AFTER a row's last real token never affects it."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    out = [None] * len(prefixes)
    for b0 in range(0, len(order), batch):
        rows = order[b0:b0 + batch]
        lens = [len(prefixes[i]) for i in rows]
        L = max(lens) + MAX_NEW
        x = torch.zeros((len(rows), L), dtype=torch.long)
        for r, i in enumerate(rows):
            x[r, :lens[r]] = torch.from_numpy(prefixes[i])
        cur = torch.tensor(lens)
        done = torch.zeros(len(rows), dtype=torch.bool)
        produced = [[] for _ in rows]
        for _ in range(MAX_NEW):
            T = int(cur.max())
            logits, _, _ = model(x[:, :T].to(device))
            last = logits[torch.arange(len(rows)), (cur - 1).to(device)].float().cpu()
            if greedy:
                nxt = last.argmax(-1)
            else:
                probs = F.softmax(last / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            for r in range(len(rows)):
                if done[r]:
                    continue
                x[r, cur[r]] = nxt[r]
                produced[r].append(int(nxt[r]))
                cur[r] += 1
                if int(nxt[r]) == EOT_ID:
                    done[r] = True
            if done.all():
                break
        for r, i in enumerate(rows):
            out[i] = produced[r]
    return out


# ------------------------------------------------------------------ scoring
def score_items(items, generated, oracle=None):
    """Legality, agreement with the recorded move, and (with a gnubg oracle)
    agreement with gnubg's best move and equity loss."""
    rows = []
    for it, toks in zip(items, generated):
        hops = parse_generated(toks)
        after = check_turn(it["state"], hops) if hops is not None else None
        row = {"game": it["game"], "type": it["type"], "wellformed": hops is not None,
               "legal": after is not None,
               "matches_recorded": after is not None and after == it["true_after"]}
        if oracle is not None:
            best = oracle.best_move(it["board"], it["player"], it["dice"])
            best_after = {k: list(v) for k, v in it["board"].items()}
            for h in best:
                apply_hop(best_after, it["player"], h)
            row["matches_gnubg"] = after is not None and after == best_after
            if after is not None:
                row["equity_loss"] = equity_loss(oracle, it["player"], after, best_after)
        rows.append(row)
    return rows


def mover_equity(oracle, player, board_after):
    """Equity for `player` after their move: minus the opponent's equity, as
    the opponent is now on roll. A move that bears off the last checker wins
    outright; we score that as +1 (cubeless, ignoring gammons)."""
    if board_after["off"][player] == NUM_CHECKERS:
        return 1.0
    return -oracle.evaluate(board_after, 1 - player)[5]


def equity_loss(oracle, player, model_after, best_after):
    """Equity (points per game) lost by the model's move against gnubg's best move; never
    negative."""
    return max(0.0, mover_equity(oracle, player, best_after) - mover_equity(oracle, player, model_after))


def summarise(rows, seed=0):
    """Rates with 95% bootstrap CIs over games, overall and by true turn type."""
    from .probe import bootstrap_ci

    def block(rs):
        games = np.array([r["game"] for r in rs])
        out = {"n": len(rs)}
        for key in ("wellformed", "legal", "matches_recorded", "matches_gnubg"):
            if key in rs[0]:
                v = np.array([float(r[key]) for r in rs])
                out[key] = float(v.mean())
                out[key + "_ci"] = bootstrap_ci(v, np.ones(len(v)), games, seed=seed)
        eq = [r["equity_loss"] for r in rs if "equity_loss" in r]
        if eq:
            out["mean_equity_loss"] = float(np.mean(eq))
            out["n_equity"] = len(eq)
        return out

    res = block(rows)
    res["by_type"] = {t: block([r for r in rows if r["type"] == t])
                      for t in PLAY_TYPES if any(r["type"] == t for r in rows)}
    return res


# ------------------------------------------------------------------ loss
KIND_OF_ID = [token_kind(t) for t in TOK.vocab]


@torch.no_grad()
def loss_by_kind(model, split, games, device, max_batch_tokens=16384):
    """Held-out cross-entropy (nats per token) over the loss-bearing tokens,
    overall and split by the kind of the TARGET token (move/eot/pass/player)."""
    model.eval()
    kinds = sorted({k for k in KIND_OF_ID})
    kind_idx = torch.tensor([kinds.index(k) for k in KIND_OF_ID])
    # sums are kept on the CPU in float64 (MPS has no float64)
    tot = torch.zeros(len(kinds), dtype=torch.float64)
    cnt = torch.zeros(len(kinds), dtype=torch.float64)
    for b in sorted_batches(split["offsets"], games, max_batch_tokens):
        x, y, m, _ = collate(split, b, device)
        logits, _, _ = model(x)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        y_cpu = y.reshape(-1).cpu()
        k = kind_idx[y_cpu]
        w = m.reshape(-1).cpu().double()
        tot.index_add_(0, k, ce.cpu().double() * w)
        cnt.index_add_(0, k, w)
    res = {"all": float(tot.sum() / cnt.sum())}
    for i, k in enumerate(kinds):
        if cnt[i] > 0:
            res[k] = float(tot[i] / cnt[i])
            res[k + "_n"] = int(cnt[i])
    return res


def unigram_baseline(train_split, test_split):
    """Cross-entropy of predicting every loss-bearing token from its overall
    frequency in training data (no context at all). The model must beat this
    by a lot for the loss to mean anything."""
    V = TOK.vocab_size
    tr_ids = train_split["ids"][train_split["mask"]]
    p = (np.bincount(tr_ids, minlength=V) + 1) / (len(tr_ids) + V)  # add-one smoothing
    te_ids = test_split["ids"][test_split["mask"]]
    return float(-np.log(p[te_ids]).mean())
