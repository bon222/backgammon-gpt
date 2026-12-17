# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: linear probes with untrained/embedding controls (proposal); MLP backup probe added at Aaron's request. Full record: AUTHORSHIP.md.
"""Linear probes: can the board be READ from the model's residual stream?

The pipeline, for one model checkpoint and one dataset:

1. COLLECT. Run the model over some games. At every `eot` (end-of-turn)
   token, record the residual stream at every layer (bgpt/model.py,
   return_resid=True). One `eot` = one turn = one position.
2. LABEL. For each of those positions, take the exact board saved after that
   turn (the answer key from bgpt/generate.py) and turn it into targets.
3. FIT. For each layer separately, train a LINEAR map from the activation
   vector to the targets on positions from TRAIN games, and score it on
   positions from held-out TEST games.

If a linear map can read the board much better from the trained model than
from the controls (the same model before training, and the embedding layer =
layer 0), then training put the board into the activations in a linearly
readable form. That is hypothesis H1.

Targets (decisions 3 and 5 in docs/decisions_needed.md):
  (Why not also "mine/theirs of the player who just moved"? For per-point
  linear probes it is the SAME test: that frame is a fixed relabelling of
  rel11 (point k <-> 25-k, sign flipped), identical for every position, so
  the accuracy is identical. Measured once to confirm: 0.550 = 0.550 at eot,
  0.745 = 0.745 at dice. Only absolute vs relative is a real test, because
  that mapping depends on who is to move.)
  rel11   per point, 11 classes: signed count from the view of the player to
          move NEXT ("mine" > 0, "theirs" < 0), capped at 5+:
          class = clip(count, -5, 5) + 5  ->  0 = theirs 5+, 5 = empty, 10 = mine 5+
  abs11   the same, but in the absolute frame (X positive, OpenSpiel order)
  rel3    per point, 3 classes: theirs / empty / mine (Othello-style baseline)
  regression (ridge): pip difference (mine - theirs), bar and borne-off counts
"""

import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from .board import OFF, pip_count, player_id, signed_counts, to_relative
from .tokenizers import EOT, get_tokenizer
from .train import sorted_batches

CLASS_CAP = 5
N_POINTS = 24
REG_TARGETS = ("pip_diff", "bar_mine", "bar_theirs", "off_mine", "off_theirs")
TURN_TYPES = ("ordinary", "hit", "bearoff")


# ---------------------------------------------------------------- labels
def turn_type(turn):
    """Category of the turn that just happened. A turn with a hit counts as
    'hit' even if it also bore off (hits are the rarer, harder event)."""
    if any(turn["hits"]):
        return "hit"
    if any(hop[1] == OFF for hop in turn["hops"]):
        return "bearoff"
    return "ordinary"


def to_classes(signed, cap=CLASS_CAP):
    """Signed counts (-15..15) -> classes 0..2*cap; counts beyond +-cap are merged into the end classes."""
    return np.clip(np.asarray(signed), -cap, cap) + cap


def board_key(board, next_player):
    """One integer per POSITION (board + who moves next), used to find test
    positions that also occur in training games. Python's hash of a tuple of
    ints is the same in every process, so keys can be saved and compared."""
    return hash((tuple(board["x"]), tuple(board["o"]), tuple(board["bar"]),
                 tuple(board["off"]), next_player))


def game_labels(game):
    """Labels for every turn of one game record (one row per turn / eot)."""
    rows = {"rel_signed": [], "abs_signed": [], "prev_signed": [], "reg": [], "type": []}
    keys = []
    for turn in game["turns"]:
        board = turn["board"]
        nxt = 1 - player_id(turn["player"])  # the player about to move
        rel = to_relative(board, nxt)
        rows["rel_signed"].append(signed_counts(board, nxt))
        rows["abs_signed"].append(signed_counts(board, None))
        rows["prev_signed"].append(signed_counts(board, 1 - nxt))  # the player who just moved
        rows["reg"].append([pip_count(board, nxt) - pip_count(board, 1 - nxt),
                            rel["bar"][0], rel["bar"][1], rel["off"][0], rel["off"][1]])
        rows["type"].append(TURN_TYPES.index(turn_type(turn)))
        keys.append(board_key(board, nxt))
    out = {k: np.array(v, dtype=np.int16) for k, v in rows.items()}
    out["key"] = np.array(keys, dtype=np.int64)
    return out


_TRAIN = set()  # per-worker copy of the train game indices


def _set_train(train):
    _TRAIN.update(train)


def _keys_if_train(line):
    start = line.index('"index":') + len('"index":')
    if int(line[start:line.index(",", start)]) not in _TRAIN:
        return None
    game = json.loads(line)
    return np.array([board_key(t["board"], 1 - player_id(t["player"])) for t in game["turns"]],
                    dtype=np.int64)


def train_position_keys(dataset_dir, workers=8):
    """Sorted unique position keys over ALL training games of a dataset
    (decision 8.3: report probe accuracy on test positions never seen in
    training). Cached to <dataset>/train_position_keys.npy."""
    path = Path(dataset_dir) / "train_position_keys.npy"
    if path.exists():
        return np.load(path)
    train = set(json.loads((Path(dataset_dir) / "splits.json").read_text())["train"])
    chunks = []
    with gzip.open(Path(dataset_dir) / "games.jsonl.gz", "rt", encoding="utf-8") as f, \
            Pool(workers, initializer=_set_train, initargs=(train,)) as pool:
        for keys in pool.imap(_keys_if_train, f, chunksize=512):
            if keys is not None:
                chunks.append(keys)
    keys = np.unique(np.concatenate(chunks))
    np.save(path, keys)
    return keys


_WANTED = set()  # per-worker copy of the wanted game indices


def _set_wanted(wanted):
    _WANTED.update(wanted)


def _parse_if_wanted(line):
    # Cheap pre-check of the index before the (slow) full JSON parse. The
    # generator writes compact JSON ('"index":12,'); int() also tolerates the
    # spaced form ('"index": 12,').
    start = line.index('"index":') + len('"index":')
    index = int(line[start:line.index(",", start)])
    return json.loads(line) if index in _WANTED else None


def load_games_by_index(dataset_dir, wanted, workers=8):
    """{index: game record} for the wanted game indices (parsed in parallel)."""
    wanted = set(int(i) for i in wanted)
    found = {}
    with gzip.open(Path(dataset_dir) / "games.jsonl.gz", "rt", encoding="utf-8") as f, \
            Pool(workers, initializer=_set_wanted, initargs=(wanted,)) as pool:
        for game in pool.imap(_parse_if_wanted, f, chunksize=512):
            if game is not None:
                found[game["index"]] = game
    missing = wanted - set(found)
    assert not missing, f"{len(missing)} games not found"
    return found


# ---------------------------------------------------------------- activations
ANCHORS = ("eot", "dice")
# Token offset of each read-out position from the eot that ends turn t (turn
# t+1's player, high die and low die follow it). "player" and "die1" are used
# only by the causal test's multi-token edit (bgpt/intervene.py, span 4).
OFFSETS = {"eot": 0, "player": 1, "die1": 2, "dice": 3}


@torch.no_grad()
def collect(model, split, games, records, device, max_batch_tokens=16384, anchor="eot"):
    """Residual stream at one token per turn of the chosen games, plus labels.

    The label is always the board after turn t. WHERE we read it (`anchor`):
      "eot"   the eot token that ends turn t (the proposal's choice). There
              the model only has to predict the next player token (X/O),
              which simply alternates, so it does not NEED the board there.
      "dice"  the second dice token of turn t+1 (eot + 3: player, high die,
              low die). There the model must predict the first hop of the
              next move, which needs the board after turn t. The game's last
              turn has no next turn, so it has no "dice" position.

    split    a cache split (bgpt/cache.py); games = row numbers in it
    records  {game index: game record} for those games (labels come from here)
    Returns a dict:
      acts   float16 [positions, n_layer + 1, d_model]
      rel11 / abs11 / rel3  int64 [positions, 24]
      reg    float32 [positions, 5]  (REG_TARGETS)
      type   int64 [positions]       (TURN_TYPES)
      game   int64 [positions]       which game each position came from
      key    int64 [positions]       position id (board_key), for seen/unseen
    """
    assert anchor in OFFSETS, anchor
    eot_id = get_tokenizer("hop").token_to_id[EOT]
    off, ids = split["offsets"], split["ids"]
    model.eval()
    acts, labels, game_of = [], [], []
    for batch in sorted_batches(off, games, max_batch_tokens):  # similar-length games
        L = max(off[g + 1] - off[g] for g in batch)
        x = np.zeros((len(batch), L), dtype=np.int64)
        for r, g in enumerate(batch):
            x[r, :off[g + 1] - off[g]] = ids[off[g]:off[g + 1]]
        _, _, resid = model(torch.from_numpy(x).to(device), return_resid=True)
        stack = torch.stack(resid, dim=2)  # [B, T, n_layer + 1, C]
        for r, g in enumerate(batch):
            pos = np.nonzero(x[r] == eot_id)[0]
            rec = records[int(split["game_index"][g])]
            lab = game_labels(rec)
            assert len(pos) == len(rec["turns"]), "one eot per turn"
            if OFFSETS[anchor]:  # read inside turn t+1; the last turn has no next turn
                pos = pos[:-1] + OFFSETS[anchor]
                lab = {k: v[:-1] for k, v in lab.items()}
            acts.append(stack[r, torch.from_numpy(pos).to(device)].half().cpu())
            labels.append(lab)
            game_of.append(np.full(len(pos), g))
    rel = np.concatenate([l["rel_signed"] for l in labels])
    ab = np.concatenate([l["abs_signed"] for l in labels])
    return {
        "acts": torch.cat(acts).numpy(),
        "rel11": to_classes(rel).astype(np.int64),
        "abs11": to_classes(ab).astype(np.int64),
        "prev11": to_classes(np.concatenate([l["prev_signed"] for l in labels])).astype(np.int64),
        "rel3": (np.sign(rel) + 1).astype(np.int64),
        "reg": np.concatenate([l["reg"] for l in labels]).astype(np.float32),
        "type": np.concatenate([l["type"] for l in labels]).astype(np.int64),
        "game": np.concatenate(game_of).astype(np.int64),
        "key": np.concatenate([l["key"] for l in labels]),
    }


# ---------------------------------------------------------------- probes
def standardise(train_x, test_x):
    """Zero mean, unit variance per feature, using TRAIN statistics only."""
    mu = train_x.mean(0, keepdims=True)
    sd = train_x.std(0, keepdims=True) + 1e-6
    return (train_x - mu) / sd, (test_x - mu) / sd


def fit_classifier(x, y, n_classes, device, steps=1500, lr=1e-2, weight_decay=1e-4,
                   batch=4096, seed=0):
    """Multinomial logistic regression for P outputs at once.

    x [N, d] float, y [N, P] int. One linear layer d -> P * n_classes; output
    p uses its own slice of n_classes logits. Nothing but a matrix and a
    bias: that is what makes it a LINEAR probe.

    Trained for a fixed number of Adam steps on random minibatches, with the
    learning rate decayed to zero (cosine), so the fit converges whatever the
    number of positions. Logistic regression is convex, so there is one best
    fit and no risk of a "lucky" probe.
    """
    torch.manual_seed(seed)
    N, d = x.shape
    P = y.shape[1]
    lin = nn.Linear(d, P * n_classes).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    xt = torch.from_numpy(x).float().to(device)
    yt = torch.from_numpy(y).to(device)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, N, (min(batch, N),), generator=gen).to(device)
        logits = lin(xt[idx]).view(-1, P, n_classes)
        loss = F.cross_entropy(logits.reshape(-1, n_classes), yt[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return lin


def fit_mlp_classifier(x, y, n_classes, device, hidden=512, steps=3000, lr=3e-3,
                       weight_decay=1e-4, batch=4096, seed=0):
    """The BACKUP probe: one hidden layer (d -> 512 -> GELU -> P * n_classes).

    "Not linearly decodable" is not the same as "not represented": the
    board could be in the activations in a non-linear form. An MLP probe
    checks that. It is more powerful, so it can also learn more from the
    controls; only the GAP between trained model and controls means anything.
    Same training recipe as fit_classifier (Adam, cosine decay, minibatches).
    """
    torch.manual_seed(seed)
    N, d = x.shape
    P = y.shape[1]
    mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, P * n_classes)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    xt = torch.from_numpy(x).float().to(device)
    yt = torch.from_numpy(y).to(device)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, N, (min(batch, N),), generator=gen).to(device)
        logits = mlp(xt[idx]).view(-1, P, n_classes)
        loss = F.cross_entropy(logits.reshape(-1, n_classes), yt[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return mlp


@torch.no_grad()
def predict_classes(lin, x, n_classes, device, batch=16384):
    """Run a fitted linear probe in batches; returns the predicted class of every point."""
    out = []
    for k in range(0, len(x), batch):
        logits = lin(torch.from_numpy(x[k:k + batch]).float().to(device))
        out.append(logits.view(len(logits), -1, n_classes).argmax(-1).cpu())
    return torch.cat(out).numpy()


def fit_ridge(x, y, lam=1e-2):
    """Closed-form ridge regression with a bias: w = (X'X + lam I)^-1 X'y."""
    X = np.hstack([x, np.ones((len(x), 1), dtype=x.dtype)]).astype(np.float64)
    A = X.T @ X + lam * len(X) * np.eye(X.shape[1])
    A[-1, -1] -= lam * len(X)  # don't shrink the bias
    return np.linalg.solve(A, X.T @ y.astype(np.float64))


def predict_ridge(w, x):
    """Apply ridge-regression weights (last row = bias) to activations."""
    return np.hstack([x, np.ones((len(x), 1), dtype=x.dtype)]).astype(np.float64) @ w


# ---------------------------------------------------------------- metrics
def bootstrap_ci(num, den, games, n_boot=1000, seed=0):
    """95% CI of sum(num)/sum(den), resampling GAMES (not positions), because
    positions from the same game are not independent."""
    uniq, inv = np.unique(games, return_inverse=True)
    num_g = np.bincount(inv, weights=num, minlength=len(uniq))
    den_g = np.bincount(inv, weights=den, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    stats = num_g[idx].sum(1) / den_g[idx].sum(1)
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def classification_metrics(pred, true, n_classes, types, games, seen=None):
    """pred/true [N, 24]. Per-point accuracy (+CI), macro accuracy, exact board,
    accuracy for each of the 24 points, a confusion matrix, the same accuracy
    split by turn type, and (if `seen` is given) on positions never seen in
    training."""
    correct = (pred == true)
    per_pos = correct.sum(1).astype(np.float64)  # correct points per position
    acc = float(correct.mean())
    # macro = mean over classes of recall (each class counts equally, so the
    # many empty points cannot dominate)
    recalls = [correct[true == c].mean() for c in range(n_classes) if (true == c).any()]
    # confusion[t][p] = how many cells of true class t were predicted as p
    confusion = np.bincount(true.ravel() * n_classes + pred.ravel(),
                            minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    res = {
        "acc": acc,
        "acc_ci": bootstrap_ci(per_pos, np.full(len(per_pos), N_POINTS), games),
        "macro_acc": float(np.mean(recalls)),
        "exact_board": float(correct.all(1).mean()),
        "per_point_acc": [float(a) for a in correct.mean(0)],  # index 0 = (my) point 1
        "confusion": confusion.tolist(),
        "by_type": {},
    }
    if seen is not None:
        res["seen_frac"] = float(seen.mean())
        un = ~seen
        if un.any():
            res["unseen"] = {
                "n": int(un.sum()),
                "acc": float(correct[un].mean()),
                "acc_ci": bootstrap_ci(per_pos[un], np.full(un.sum(), N_POINTS), games[un]),
                "exact_board": float(correct[un].all(1).mean()),
            }
    for t, name in enumerate(TURN_TYPES):
        sel = types == t
        if sel.sum() == 0:
            continue
        res["by_type"][name] = {
            "n": int(sel.sum()),
            "acc": float(correct[sel].mean()),
            "acc_ci": bootstrap_ci(per_pos[sel], np.full(sel.sum(), N_POINTS), games[sel]),
            "exact_board": float(correct[sel].all(1).mean()),
        }
    return res


def regression_metrics(pred, true):
    """R^2 and mean absolute error of a regression probe."""
    ss_res = ((pred - true) ** 2).sum()
    ss_tot = ((true - true.mean()) ** 2).sum()
    return {"r2": float(1 - ss_res / ss_tot), "mae": float(np.abs(pred - true).mean())}


def majority_baselines(train, test):
    """What you get WITHOUT looking at the activations: predict each point's
    most common class (from train) every time. Any probe must beat this."""
    out = {}
    for key, k in (("rel11", 2 * CLASS_CAP + 1), ("abs11", 2 * CLASS_CAP + 1), ("rel3", 3)):
        mode = np.array([np.bincount(train[key][:, p], minlength=k).argmax()
                         for p in range(N_POINTS)])
        correct = test[key] == mode[None, :]
        out[key] = {"acc": float(correct.mean()), "exact_board": float(correct.all(1).mean())}
    return out


def probe_all_layers(train, test, device, layers=None, steps=1500, mlp=False):
    """Fit and score every probe at every layer. Returns a list of dicts.
    With mlp=True, also the MLP backup probe for the main target (rel11)."""
    n_layers = train["acts"].shape[1]
    results = []
    for layer in (layers if layers is not None else range(n_layers)):
        xtr, xte = standardise(train["acts"][:, layer].astype(np.float32),
                               test["acts"][:, layer].astype(np.float32))
        res = {"layer": int(layer)}
        for key, k in (("rel11", 2 * CLASS_CAP + 1), ("abs11", 2 * CLASS_CAP + 1), ("rel3", 3)):
            lin = fit_classifier(xtr, train[key], k, device, steps=steps)
            pred = predict_classes(lin, xte, k, device)
            res[key] = classification_metrics(pred, test[key], k, test["type"], test["game"],
                                              seen=test.get("seen"))
        if mlp:
            net = fit_mlp_classifier(xtr, train["rel11"], 2 * CLASS_CAP + 1, device)
            pred = predict_classes(net, xte, 2 * CLASS_CAP + 1, device)
            res["mlp_rel11"] = classification_metrics(pred, test["rel11"], 2 * CLASS_CAP + 1,
                                                      test["type"], test["game"], seen=test.get("seen"))
        w = fit_ridge(xtr, train["reg"])
        pred = predict_ridge(w, xte)
        for i, name in enumerate(REG_TARGETS):
            res[name] = regression_metrics(pred[:, i], test["reg"][:, i])
        results.append(res)
        print(f"  layer {layer}: rel11 {res['rel11']['acc']:.3f} (macro {res['rel11']['macro_acc']:.3f}, "
              f"exact {res['rel11']['exact_board']:.3f})  abs11 {res['abs11']['acc']:.3f}  "
              f"rel3 {res['rel3']['acc']:.3f}  pip R2 {res['pip_diff']['r2']:.3f}"
              + (f"  MLP rel11 {res['mlp_rel11']['acc']:.3f}" if mlp else ""), flush=True)
    return results
