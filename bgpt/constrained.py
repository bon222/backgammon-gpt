# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: constrained decoding scored by gnubg equity loss, from Aaron's proposal. Full record: AUTHORSHIP.md.
"""Constrained decoding: the model CHOOSES among the legal moves.

Free generation (bgpt/play_eval.py) mixes two skills: knowing the rules and
choosing well. Here the rules are taken away: for each test turn we

1. list every distinct legal full turn (distinct resulting boards), each with
   every hop order OpenSpiel allows (e.g. 13/8 6/5 and 6/5 13/8);
2. score each turn by the model's probability of writing it:
       P(turn) = sum over its hop orders of P(hop tokens..., eot | game so far)
   (a forced pass is written 'pass eot');
3. let the model pick the most probable legal turn and compare it with
   GNU Backgammon 0-ply: same resulting board = agreement; equity loss =
   gnubg's equity after its own move minus after the model's move.

Reference: a player choosing uniformly among the legal turns. Its expected
agreement is the mean of 1/(number of legal turns); its expected equity loss
is the average loss over all legal turns. Only turns with at least 2
distinct legal turns ("real decisions") are counted.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .board import read_board
from .moves import action_to_hops, apply_hop
from .play_eval import EOT_ID, TOK, mover_equity
from .tokenizers import PASS


def _key(board):
    return (tuple(board["x"]), tuple(board["o"]), tuple(board["bar"]), tuple(board["off"]))


def enumerate_turns(state):
    """Every distinct complete turn from `state` (the mover's first decision
    node, dice rolled). Returns a list of (board_after, [hop orders]).

    On a double OpenSpiel asks the mover twice, so we recurse until the turn
    passes to the opponent (or the game ends)."""
    p = state.current_player()
    found = {}

    def rec(s, hops):
        if s.is_terminal() or s.current_player() != p:
            b = read_board(s)
            found.setdefault(_key(b), (b, set()))[1].add(tuple(map(tuple, hops)))
            return
        for a in sorted(set(s.legal_actions())):
            s2 = s.clone()
            step = action_to_hops(s2, a)
            s2.apply_action(a)
            rec(s2, hops + step)

    rec(state.clone(), [])
    return [(b, [list(map(list, o)) for o in sorted(orders)]) for b, orders in found.values()]


def turn_tokens(hops):
    """Token ids the model would write for this hop order, ending with eot."""
    if not hops:
        return [TOK.token_to_id[PASS], EOT_ID]
    return [TOK.token_to_id[TOK.hop_to_tokens(None, h)[0]] for h in hops] + [EOT_ID]


@torch.no_grad()
def sequence_logprobs(model, prefix, continuations, device, max_batch_tokens=16384):
    """log P(continuation | prefix) for each continuation (lists of token ids).

    Each row is prefix + continuation, right-padded; the score sums the
    log-probabilities of the continuation tokens only."""
    model.eval()
    P = len(prefix)
    out = np.zeros(len(continuations))
    longest = max(len(c) for c in continuations)
    per_batch = max(1, max_batch_tokens // (P + longest))
    for b0 in range(0, len(continuations), per_batch):
        conts = continuations[b0:b0 + per_batch]
        L = P + max(len(c) for c in conts)
        x = torch.zeros((len(conts), L), dtype=torch.long)
        x[:, :P] = torch.from_numpy(np.asarray(prefix, dtype=np.int64))
        for r, c in enumerate(conts):
            x[r, P:P + len(c)] = torch.tensor(c)
        logits, _, _ = model(x[:, :-1].to(device))  # position t predicts token t + 1
        logp = F.log_softmax(logits.float(), dim=-1).cpu()
        for r, c in enumerate(conts):
            pos = torch.arange(P - 1, P - 1 + len(c))
            out[b0 + r] = float(logp[r, pos, torch.tensor(c)].sum())
    return out


def evaluate_item(model, item, device, oracle=None):
    """Constrained choice for one sampled turn (from play_eval.sample_turns)."""
    turns = enumerate_turns(item["state"])
    conts, owner = [], []
    for i, (_, orders) in enumerate(turns):
        for o in orders:
            conts.append(turn_tokens(o))
            owner.append(i)
    lp = sequence_logprobs(model, item["prefix"], conts, device)
    owner = np.array(owner)
    # probability of each distinct turn = sum over its hop orders (logsumexp)
    turn_lp = np.array([np.logaddexp.reduce(lp[owner == i]) for i in range(len(turns))])
    choice = int(turn_lp.argmax())
    probs = np.exp(turn_lp - np.logaddexp.reduce(turn_lp))  # normalised over legal turns
    row = {"game": item["game"], "type": item["type"], "n_turns": len(turns),
           "legal_mass": float(np.exp(np.logaddexp.reduce(turn_lp))),  # P(model writes a legal turn)
           "matches_recorded": turns[choice][0] == item["true_after"]}
    if oracle is not None and len(turns) >= 2:
        best = oracle.best_move(item["board"], item["player"], item["dice"])
        best_after = {k: list(v) for k, v in item["board"].items()}
        for h in best:
            apply_hop(best_after, item["player"], h)
        best_i = next((i for i, (b, _) in enumerate(turns) if b == best_after), None)
        eq = np.array([mover_equity(oracle, item["player"], b) for b, _ in turns])
        eq_best = mover_equity(oracle, item["player"], best_after)
        losses = np.maximum(0.0, eq_best - eq)
        row.update({
            "matches_gnubg": best_i is not None and choice == best_i,
            "p_gnubg_move": float(probs[best_i]) if best_i is not None else float("nan"),
            "equity_loss": float(losses[choice]),
            "random_agreement": 1.0 / len(turns),
            "random_equity_loss": float(losses.mean()),
        })
    return row


def summarise_constrained(rows, seed=0):
    """Average per-turn results (gnubg agreement, equity loss, random-player reference) with
    bootstrap CIs over games."""
    from .probe import bootstrap_ci

    dec = [r for r in rows if r["n_turns"] >= 2 and "matches_gnubg" in r]
    out = {"turns": len(rows), "decisions": len(dec),
           "mean_legal_mass": float(np.mean([r["legal_mass"] for r in rows])),
           "mean_legal_turns_per_decision": float(np.mean([r["n_turns"] for r in dec])) if dec else None}
    if dec:
        games = np.array([r["game"] for r in dec])
        for key in ("matches_gnubg", "equity_loss", "random_agreement", "random_equity_loss",
                    "matches_recorded"):
            v = np.array([float(r[key]) for r in dec])
            out[key] = float(v.mean())
            out[key + "_ci"] = bootstrap_ci(v, np.ones(len(v)), games, seed=seed)
        out["mean_p_gnubg_move"] = float(np.nanmean([r["p_gnubg_move"] for r in dec]))
    return out
