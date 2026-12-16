# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-08, at Aaron's request.
# Ours: activation editing was the stretch goal in Aaron's proposal. Full record: AUTHORSHIP.md.
"""Causal test: does the model USE the board that the probes can read?

The probes (bgpt/probe.py) show that the board can be READ from the residual
stream. That alone doesn't show the model uses it to choose moves: the
information could just be a by-product. So here we WRITE to it instead.

At the decision point (the low-die token of a turn, where the model must
predict the first hop of its move) we change the activation so that the
linear probe reads a DIFFERENT board, let the rest of the network run as
usual, and check whether the predicted first hop changes the way the edited
board says it should. Each edit changes ONE point of the mover's board
(points are mover-relative, as in the hop tokens, so point p of the probe is
the p in a hop token such as '13/8'):

  remove  the point the model's top first hop starts from: mine -> empty.
          If the model uses this board, hops from that point should drop.
  add     an empty point (7..24) from which both dice could be played:
          empty -> mine 2. Hops from that point should appear.
  block   the point the model's top first hop lands on: -> theirs 2.
          Two or more enemy checkers block a point, so hops landing there
          should drop.

How an edit is made (adapted from Li et al. 2023, the Othello-GPT
interventions): at layer L the probe reads all 24 points. We want point p
changed and the other 23 left as they are, so we nudge the activation by
gradient descent on the probe's own loss for that target board, stopping as
soon as the probe reads it (>= 90% on the target class, every other point
unchanged). Two modes:
  single  edit only at layer L;
  onward  edit at every layer from L to the last, each with its own probe,
          so later layers cannot just rebuild the old board from the move
          history (the earlier tokens are never edited).

Control: a RANDOM edit of exactly the same size, at the same token and
layers. A probe edit that moves behaviour as predicted, when the random edit
doesn't, shows the probe's direction is one the model actually uses.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .board import NUM_POINTS, signed_counts
from .moves import all_possible_hops, hop_to_string
from .play_eval import TOK
from .probe import CLASS_CAP, fit_classifier

N_CLASSES = 2 * CLASS_CAP + 1
EMPTY = CLASS_CAP  # class of an empty point; mine n = EMPTY + n, theirs n = EMPTY - n
EXPERIMENTS = ("remove", "add", "block")
TARGET = {"remove": EMPTY, "add": EMPTY + 2, "block": EMPTY - 2}
KINDS = ("probe", "random")
MODES = ("single", "onward")

# hop token id -> the hop's from / to point (-1 for tokens that are not hops)
HOP_FROM = np.full(TOK.vocab_size, -1)
HOP_TO = np.full(TOK.vocab_size, -1)
for _h in all_possible_hops():
    HOP_FROM[TOK.token_to_id[hop_to_string(_h)]] = _h[0]
    HOP_TO[TOK.token_to_id[hop_to_string(_h)]] = _h[1]


# ------------------------------------------------------------------ probes
def fit_probes(acts, labels, layers, device, steps=1500):
    """One rel11 probe per layer, fitted exactly as in bgpt/probe.py:
    standardise with the training positions' mean / std, then multinomial
    logistic regression. acts [N, n_layer + 1, C]; labels [N, 24].
    Returns {layer: {"mu", "sd", "W", "b"}} (torch tensors on `device`)."""
    probes = {}
    for layer in layers:
        x = acts[:, layer].astype(np.float32)
        mu, sd = x.mean(0), x.std(0) + 1e-6
        lin = fit_classifier((x - mu) / sd, labels, N_CLASSES, device, steps=steps)
        probes[layer] = {"mu": torch.from_numpy(mu).to(device), "sd": torch.from_numpy(sd).to(device),
                         "W": lin.weight.detach(), "b": lin.bias.detach()}
    return probes


def probe_logits(probe, a):
    """What the probe reads from activations a [B, C]: logits [B, 24, 11]."""
    z = (a - probe["mu"]) / probe["sd"]
    return (z @ probe["W"].T + probe["b"]).view(len(a), NUM_POINTS, N_CLASSES)


def probe_edit(probe, a, point, target, steps=300, lr=0.02, confidence=0.9):
    """A small change to activations a [B, C] after which the probe reads
    class `target` at `point` (0-based, one per row) and its CURRENT reading
    at every other point. Gradient descent (Adam) in the probe's
    standardised space; each row keeps the first step at which it succeeded.
    Returns (delta [B, C], success [B] bool)."""
    B = len(a)
    rows = torch.arange(B, device=a.device)
    z = ((a.float() - probe["mu"]) / probe["sd"]).detach()

    def read(dz):
        return ((z + dz) @ probe["W"].T + probe["b"]).view(B, NUM_POINTS, N_CLASSES)

    with torch.no_grad():
        want = read(torch.zeros_like(z)).argmax(-1)
        want[rows, point] = target
    dz = torch.zeros_like(z, requires_grad=True)
    best = torch.zeros_like(z)
    done = torch.zeros(B, dtype=torch.bool, device=a.device)
    opt = torch.optim.Adam([dz], lr=lr)
    with torch.enable_grad():
        for step in range(steps + 1):
            logits = read(dz)
            with torch.no_grad():
                p_target = logits[rows, point].softmax(-1)[rows, target]
                good = (p_target >= confidence) & (logits.argmax(-1) == want).all(1)
                new = good & ~done
                best = torch.where(new[:, None], dz.detach(), best)
                done = done | new
            # checking needs a GPU -> CPU sync, which is slow, so only every 10 steps
            if step == steps or (step % 10 == 0 and bool(done.all())):
                break
            ce = F.cross_entropy(logits.reshape(-1, N_CLASSES), want.reshape(-1),
                                 reduction="none").view(B, NUM_POINTS)
            loss = (ce[rows, point] + ce.mean(1)).sum()  # the edited point, plus keep the rest
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    best = torch.where(done[:, None], best, dz.detach())
    return best * probe["sd"], done


def random_like(delta, gen):
    """Random directions with exactly the same length as each row of delta."""
    r = torch.randn(delta.shape, generator=gen).to(delta.device)
    return r / r.norm(dim=1, keepdim=True) * delta.norm(dim=1, keepdim=True)


# ------------------------------------------------------------------ model
@torch.no_grad()
def anchor_probs(model, x, last, edit=None, span=1):
    """Next-token distribution at each row's anchor token.

    x [B, T] right-padded prefixes, last [B] = index of each row's anchor
    (its last real token). This is GPT.forward written out, so that
    edit(layer, a) can replace the anchor's residual stream after block
    `layer` (1..n_layer, numbered as in the probes; return None = no change).
    With span = 1 only the anchor token is edited: every earlier token runs
    exactly as in a clean pass. With span > 1, edit gets and returns the last
    `span` tokens of each row, a [B, span, C], oldest first (span 4 = the eot
    ending turn t, then turn t+1's player, high die and low die: four tokens
    that all follow the same board). Returns probabilities [B, vocab] (float32)."""
    model.eval()
    rows = torch.arange(len(x), device=x.device)
    cols = last[:, None] - torch.arange(span - 1, -1, -1, device=x.device)  # [B, span]
    h = model.tok_emb(x) + model.pos_emb(torch.arange(x.shape[1], device=x.device))
    for layer, block in enumerate(model.blocks, start=1):
        h = block(h)
        if edit is not None:
            if span == 1:
                new = edit(layer, h[rows, last])
                if new is not None:
                    h[rows, last] = new.to(h.dtype)
            else:
                new = edit(layer, h[rows[:, None], cols])
                if new is not None:
                    h[rows[:, None], cols] = new.to(h.dtype)
    return F.softmax(model.head(model.ln_f(h[rows, last])).float(), dim=-1)


def make_edit(probes, layers, point, target, kind, gen, log, scale=1.0):
    """The edit callback for anchor_probs: at each layer in `layers`, a probe
    edit scaled by `scale` (or a random edit of the same size). Appends
    per-layer diagnostics to `log`, each [B]: success of the minimal probe
    edit, |delta| / |a|, whether the probe now reads the target at the point,
    and the fraction of the OTHER 23 points whose reading changed."""
    rows = torch.arange(len(point), device=point.device)

    def edit(layer, a):
        if layer not in layers:
            return None
        a = a.float()
        delta, ok = probe_edit(probes[layer], a, point, target)
        delta = delta * scale
        if kind == "random":
            delta = random_like(delta, gen)
        before = probe_logits(probes[layer], a).argmax(-1)
        after = probe_logits(probes[layer], a + delta).argmax(-1)
        changed = (after != before).float()
        changed[rows, point] = 0.0
        log.append({"success": ok.cpu(), "rel_norm": (delta.norm(dim=1) / a.norm(dim=1)).cpu(),
                    "reads_target": (after[rows, point] == target).cpu(),
                    "others_changed": (changed.sum(1) / (changed.shape[1] - 1)).cpu()})
        return a + delta
    return edit


def make_span_edit(probes_list, layers, point, target, kind, gen, log, scale=1.0):
    """make_edit for several consecutive tokens at once (anchor_probs with
    span = len(probes_list)): token j is edited with its own probes,
    probes_list[j], toward the same board. Diagnostics are logged per token
    and layer, so run_experiment averages them over both."""
    per_token = [make_edit(p, layers, point, target, kind, gen, log, scale) for p in probes_list]

    def edit(layer, a):
        if layer not in layers:
            return None
        return torch.stack([f(layer, a[:, j]) for j, f in enumerate(per_token)], dim=1)
    return edit


def batches_by_length(prefixes, max_batch_tokens=16384):
    """Index lists of similar-length prefixes, each within the token budget."""
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(prefixes[i]) > max_batch_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def pad(prefixes, idx, device):
    lens = [len(prefixes[i]) for i in idx]
    x = torch.zeros((len(idx), max(lens)), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :lens[r]] = torch.from_numpy(np.asarray(prefixes[i], dtype=np.int64))
    return x.to(device), torch.tensor(lens, device=device) - 1


# ------------------------------------------------------------------ the experiments
def mover_board(item):
    """Signed mine(+)/theirs(-) counts on the mover's points 1..24 (index 0 = point 1),
    the same frame as the rel11 probe at the decision point."""
    return np.array(signed_counts(item["board"], item["player"]))


def select(experiment, item, probs, rng):
    """Which point to edit for this item (1-based), or None if the item does
    not qualify. probs = the clean next-token distribution at the anchor."""
    rel = mover_board(item)
    top = int(np.argmax(probs))
    if experiment == "remove":  # where the model's favourite first hop starts
        p = HOP_FROM[top]
        return int(p) if 1 <= p <= NUM_POINTS and rel[p - 1] > 0 else None
    if experiment == "block":  # where it lands (not already blocked)
        p = HOP_TO[top]
        return int(p) if 1 <= p <= NUM_POINTS and rel[p - 1] >= -1 else None
    # add: an empty point from which BOTH dice could be played if the mover
    # had checkers there (nothing on the bar, neither landing point blocked)
    if item["board"]["bar"][item["player"]] > 0:
        return None
    hi, lo = max(item["dice"]), min(item["dice"])
    ok = [q for q in range(hi + 1, NUM_POINTS + 1)
          if rel[q - 1] == 0 and rel[q - hi - 1] >= -1 and rel[q - lo - 1] >= -1]
    return int(rng.choice(ok)) if ok else None


def metric(experiment, probs, points):
    """P(the first hop starts at / lands on the edited point), per row.
    probs [B, vocab] numpy; points [B] 1-based."""
    side = HOP_TO if experiment == "block" else HOP_FROM
    return np.array([probs[r, side == p].sum() for r, p in enumerate(points)])


def run_experiment(model, probes, prefixes, points, experiment, layers, mode, kind, device,
                   scale=1.0, seed=0, max_batch_tokens=16384, span=1):
    """One edit configuration over all items. Returns (probs [N, vocab] numpy,
    diagnostics {name: [N]}: see make_edit; success = the minimal edit worked
    at every edited layer, the others are averaged over the edited layers).
    span > 1: probes is a list of probe sets, one per edited token, oldest
    first (see anchor_probs)."""
    target = TARGET[experiment]
    gen = torch.Generator().manual_seed(seed)
    n_layer = len(model.blocks)
    edit_layers = {layers} if mode == "single" else set(range(layers, n_layer + 1))
    probs = np.zeros((len(prefixes), TOK.vocab_size), dtype=np.float32)
    diag = {k: np.zeros(len(prefixes)) for k in ("success", "rel_norm", "reads_target", "others_changed")}
    for idx in batches_by_length(prefixes, max_batch_tokens):
        x, last = pad(prefixes, idx, device)
        point = torch.tensor([points[i] - 1 for i in idx], device=device)
        tgt = torch.full_like(point, target)
        log = []
        if span == 1:
            editor = make_edit(probes, edit_layers, point, tgt, kind, gen, log, scale)
        else:
            editor = make_span_edit(probes, edit_layers, point, tgt, kind, gen, log, scale)
        p = anchor_probs(model, x, last, editor, span=span)
        probs[idx] = p.cpu().numpy()
        for k in diag:
            v = torch.stack([d[k].float() for d in log])
            diag[k][idx] = (v.min(0).values if k == "success" else v.mean(0)).numpy()
    return probs, diag
