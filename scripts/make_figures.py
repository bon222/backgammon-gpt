# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: move-token loss as the headline (Aaron's question, 11 Dec) and the 270M runs as the headline (13 Dec). Full record: AUTHORSHIP.md.
"""Every figure and summary table, built ONLY from saved result files.

    uv run python scripts/make_figures.py                  # headline: the 270M-token runs
    uv run python scripts/make_figures.py --headline 90M   # the 90M-token runs (the frozen design)

The headline runs (default: long_<regime>_seed<N>, the main model trained on
270M tokens) fill every main table and figure, in results/SUMMARY.md and
results/figures/. --headline 90M writes the same tables and figures for the
90M-token runs to results/SUMMARY_90M.md and results/figures_90M/. Both carry the
scale section, which compares 90M, 270M and the bigger model side by side.

Reads   results/probes/*.json, results/play/*.json, runs/*/metrics.jsonl
        (training logs are first copied to results/training/ so the figures
        can be rebuilt without the large, git-ignored checkpoints)
Writes  results/figures/*.png and results/SUMMARY.md

Colour = training data (blue = random-legal, orange = engine-guided).
Grey dashed = the random-weight control. Grey dotted = majority-class baseline.
"""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
FIG = RES / "figures"
COLORS = {"random": "#2a78d6", "gnubg": "#eb6834"}  # validated pair (dataviz palette)
GREY = "#7a7974"
INK, INK2 = "#0b0b0b", "#52514e"
LABEL = {"random": "random-legal data", "gnubg": "engine-guided data (gnubg)"}
WHERE = {"": "read at end of turn", "_dice": "read at next turn's dice"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
    "axes.axisbelow": True,  # grid behind the bars and lines
})


# Run sizes: <regime>_seed<N> = the 90M-token runs (the frozen design);
# long_<regime>_seed<N> = the same model trained on 270M tokens (scripts/long_all.sh,
# the headline runs); big_<regime>_seed0 = width 384, 270M tokens (scripts/scale_all.sh).
# One size fills the main tables and figures (--headline); the scale section
# compares all three.
SCALE = {"long_": "long", "big_": "big"}
SIZE_LABEL = {"small": "small, 90M", "long": "small, 270M", "big": "big, 270M"}
HEADLINE = {"270M": "long", "90M": "small"}


def regime_of(run):
    """The run's training data (random or gnubg), whatever its size prefix."""
    for k in SCALE:
        run = run.removeprefix(k)
    return run.split("_seed")[0]


base_regime = regime_of


def scale_size(run):
    return next((v for k, v in SCALE.items() if run.startswith(k)), "small")


def other_regime(reg):
    return "gnubg" if reg == "random" else "random"


# ------------------------------------------------------------------ loading
def copy_training_logs():
    out = RES / "training"
    out.mkdir(parents=True, exist_ok=True)
    for run in sorted((REPO / "runs").glob("*_seed*")):
        for name in ("metrics.jsonl", "config.json", "summary.json"):
            if (run / name).exists():
                shutil.copy(run / name, out / f"{run.name}__{name}")


def load_json_dir(d):
    return [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]


def load_training():
    runs = {}
    for f in sorted((RES / "training").glob("*__metrics.jsonl")):
        runs[f.name.split("__")[0]] = [json.loads(l) for l in f.read_text().splitlines() if l]
    return runs


# ------------------------------------------------------------------ probe figures
def probe_series(probes, key, metric, ckpt, own_data_only=True):
    """{regime: [per-seed arrays over layers]} for one target/metric."""
    out = defaultdict(list)
    for p in probes:
        if p["ckpt"] != ckpt:
            continue
        reg = regime_of(p["run"])
        if own_data_only and not p["dataset"].startswith(reg):
            continue
        out[reg].append(np.array([layer[key][metric] for layer in p["layers"]]))
    return out


def plot_layers(ax, trained, control, baseline, regime, ylabel):
    if regime in trained:
        ys = np.array(trained[regime])
        x = np.arange(ys.shape[1])
        m = ys.mean(0)
        if len(ys) > 1:
            ax.fill_between(x, ys.min(0), ys.max(0), color=COLORS[regime], alpha=0.18, lw=0)
        ax.plot(x, m, color=COLORS[regime], marker="o", ms=4.5,
                label=f"trained ({len(ys)} seed{'s' if len(ys) > 1 else ''})")
        ax.annotate(f"{m.max():.3f}", (int(m.argmax()), m.max()), textcoords="offset points",
                    xytext=(0, 7), ha="center", color=INK2, fontsize=8.5)
    if regime in control:
        ys = np.array(control[regime])
        ax.plot(np.arange(ys.shape[1]), ys.mean(0), color=GREY, ls="--", lw=1.6,
                marker="s", ms=3.5, label="random-weight control")
    if baseline is not None:
        ax.axhline(baseline, color=GREY, ls=":", lw=1.4, label="majority-class baseline")
    ax.set_xlabel("layer (0 = embeddings only)")
    ax.set_ylabel(ylabel)
    ax.set_title(LABEL[regime], color=COLORS[regime])
    ax.legend(loc="upper left", fontsize=8.5)


def fig_probe(probes, key, metric, ylabel, fname, title, baseline_key=None, tag=""):
    trained = probe_series(probes, key, metric, "final")
    control = probe_series(probes, key, metric, "init")
    regimes = [r for r in ("random", "gnubg") if r in trained or r in control]
    if not regimes:
        return
    fig, axes = plt.subplots(1, len(regimes), figsize=(5.2 * len(regimes), 3.8), sharey=True,
                             squeeze=False)
    for ax, reg in zip(axes[0], regimes):
        base = None
        if baseline_key:
            bs = [p["baselines"][baseline_key][metric] for p in probes
                  if regime_of(p["run"]) == reg and p["dataset"].startswith(reg)
                  and metric in p["baselines"][baseline_key]]
            base = float(np.mean(bs)) if bs else None
        plot_layers(ax, trained, control, base, reg, ylabel)
    fig.suptitle(f"{title} [{WHERE[tag]}]", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / fname.replace(".png", f"{tag}.png"))
    plt.close(fig)


def fig_frames(probes, tag=""):
    """Mine/theirs (relative) vs absolute frame, trained models."""
    rel = probe_series(probes, "rel11", "acc", "final")
    ab = probe_series(probes, "abs11", "acc", "final")
    if not rel:
        return
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for reg in ("random", "gnubg"):
        if reg not in rel:
            continue
        x = np.arange(len(rel[reg][0]))
        ax.plot(x, np.mean(rel[reg], 0), color=COLORS[reg], marker="o", ms=4.5,
                label=f"{LABEL[reg]}: mine/theirs")
        ax.plot(x, np.mean(ab[reg], 0), color=COLORS[reg], marker="^", ms=5, lw=1.4, alpha=0.75,
                label=f"{LABEL[reg]}: absolute (X/O)")
    ax.set_xlabel("layer (0 = embeddings only)")
    ax.set_ylabel("per-point accuracy (11 classes)")
    ax.set_title(f"Which frame is linearly readable? [{WHERE[tag]}]", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_frames{tag}.png")
    plt.close(fig)


def best_layer(p, key="rel11", metric="acc"):
    return max(p["layers"], key=lambda l: l[key][metric])


def fig_by_type(probes, tag=""):
    """Probe accuracy at each model's best layer, by turn type, with 95% CIs."""
    finals = [p for p in probes if p["ckpt"] == "final" and p["dataset"].startswith(regime_of(p["run"]))]
    if not finals:
        return
    types = ("ordinary", "hit", "bearoff")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.8 / len(finals)
    for i, p in enumerate(sorted(finals, key=lambda p: p["run"])):
        layer = best_layer(p)
        bt = layer["rel11"]["by_type"]
        vals = [bt[t]["acc"] for t in types]
        lo = [bt[t]["acc"] - bt[t]["acc_ci"][0] for t in types]
        hi = [bt[t]["acc_ci"][1] - bt[t]["acc"] for t in types]
        x = np.arange(len(types)) + (i - (len(finals) - 1) / 2) * width
        reg = regime_of(p["run"])
        seed = p["run"].split("seed")[1]
        ax.bar(x, vals, width * 0.92, color=COLORS[reg], alpha=1.0 if seed == "0" else 0.6,
               yerr=[lo, hi], ecolor=INK2, capsize=2.5, error_kw={"lw": 1},
               label=f"{LABEL[reg]}, seed {seed} (layer {layer['layer']})")
    ax.set_xticks(np.arange(len(types)), [f"after {t} turns" for t in types])
    ax.set_ylabel("per-point accuracy (11 classes)")
    ymin = min(b.get_height() for b in ax.patches) - 0.05
    ax.set_ylim(max(0, ymin), 1.0)
    ax.set_title(f"By turn type (best layer, 95% CI) [{WHERE[tag]}]", loc="left")
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_by_type{tag}.png")
    plt.close(fig)


def fig_loss(training, play):
    if not training:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for run, recs in sorted(training.items()):
        reg = regime_of(run)
        seed = run.split("seed")[1]
        x = [r["tokens"] / 1e6 for r in recs]
        y = [r["val_loss"] for r in recs]
        ax.plot(x, y, color=COLORS[reg], lw=2 if seed == "0" else 1.3,
                alpha=1.0 if seed == "0" else 0.7, label=f"{LABEL[reg]}, seed {seed}")
    bases = {regime_of(p["run"]): p["unigram_baseline_loss"] for p in play
             if p["dataset"].startswith(regime_of(p["run"]))}
    for reg, b in bases.items():
        ax.axhline(b, color=COLORS[reg], ls=":", lw=1.2)
        ax.annotate(f"no-context baseline ({reg}) {b:.2f}", (ax.get_xlim()[1], b),
                    textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=7.5, color=INK2)
    ax.set_ylim(top=max(bases.values(), default=4.0) + 0.3)
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("validation loss (nats / graded token)")
    ax.set_title("Training curves", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_loss.png")
    plt.close(fig)


def fig_per_point(probes, tag=""):
    """Which points can the probe read? Best layer, trained vs control."""
    finals = [p for p in probes if p["ckpt"] in ("final", "init")
              and p["dataset"].startswith(regime_of(p["run"])) and p["run"].endswith("seed0")]
    if not any(p["ckpt"] == "final" for p in finals):
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(1, 25)
    for p in sorted(finals, key=lambda p: (p["ckpt"] != "final", p["run"])):
        b = best_layer(p)
        if "per_point_acc" not in b["rel11"]:
            continue
        reg = regime_of(p["run"])
        if p["ckpt"] == "final":
            ax.plot(x, b["rel11"]["per_point_acc"], color=COLORS[reg], marker="o", ms=4,
                    label=f"{LABEL[reg]} (layer {b['layer']})")
        else:
            ax.plot(x, b["rel11"]["per_point_acc"], color=COLORS[reg], ls="--", lw=1.2, alpha=0.6,
                    label=f"random-weight control ({reg} data)")
    ax.axvspan(0.5, 6.5, color="#ecebe7", alpha=0.6, lw=0)
    ax.axvspan(18.5, 24.5, color="#ecebe7", alpha=0.6, lw=0)
    ax.text(3.5, 1.0, "my home board", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(21.5, 1.0, "their home board", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlim(0.5, 24.5)
    ax.set_ylim(top=1.06)
    ax.set_xlabel("point, numbered from the view of the player to move (1-24)")
    ax.set_ylabel("per-point accuracy (11 classes)")
    ax.set_title(f"Where on the board is the probe right? (seed 0) [{WHERE[tag]}]", loc="left")
    ax.legend(fontsize=7.5, loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_per_point{tag}.png")
    plt.close(fig)


def fig_dynamics(probes, training, tag=""):
    """When does the board become readable? Best-layer probe accuracy at the
    saved snapshots (left) and validation loss (right): two charts, one axis each."""
    snaps = defaultdict(list)
    for p in probes:
        reg = regime_of(p["run"])
        if p["run"].endswith("seed0") and p["dataset"].startswith(reg):
            snaps[reg].append((p["tokens_seen"] / 1e6, best_layer(p)["rel11"]["acc"]))
    if not any(len(v) >= 3 for v in snaps.values()):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for reg, pts in snaps.items():
        pts.sort()
        a1.plot([t for t, _ in pts], [a for _, a in pts], color=COLORS[reg], marker="o", ms=5,
                label=LABEL[reg])
        recs = next((v for k, v in training.items() if regime_of(k) == reg and k.endswith("_seed0")), [])
        if recs:
            a2.plot([r["tokens"] / 1e6 for r in recs], [r["val_loss"] for r in recs],
                    color=COLORS[reg], label=LABEL[reg])
    a1.set_xlabel("training tokens (millions)")
    a1.set_ylabel("best-layer per-point accuracy")
    a1.set_title(f"Board read-out during training [{WHERE[tag]}]", loc="left")
    a1.legend(fontsize=8)
    a2.set_xlabel("training tokens (millions)")
    a2.set_ylabel("validation loss")
    a2.set_title("Validation loss (same runs)", loc="left")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_dynamics{tag}.png")
    plt.close(fig)


def fig_h2(constrained):
    """H2: given only legal choices, whose moves are better? Both models on
    the SAME positions (each regime's test games), vs a random legal player."""
    finals = [c for c in constrained if c["ckpt"] == "final" and "matches_gnubg" in c]
    if not finals:
        return
    evals = [d for d in ("random", "gnubg") if any(c["dataset"].startswith(d) for c in finals)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, ylab, ref in ((axes[0], "matches_gnubg", "agreement with gnubg's move", "random_agreement"),
                               (axes[1], "equity_loss", "mean equity loss vs gnubg (lower = better)",
                                "random_equity_loss")):
        for j, ev in enumerate(evals):
            here = [c for c in finals if c["dataset"].startswith(ev)]
            for k, reg in enumerate(("random", "gnubg")):
                vals = [c[key] for c in here if regime_of(c["run"]) == reg]
                if not vals:
                    continue
                cis = [c[key + "_ci"] for c in here if regime_of(c["run"]) == reg]
                m = float(np.mean(vals))
                lo, hi = min(ci[0] for ci in cis), max(ci[1] for ci in cis)
                x = j + (k - 0.5) * 0.36
                ax.bar(x, m, 0.32, color=COLORS[reg], yerr=[[m - lo], [hi - m]], ecolor=INK2,
                       capsize=3, error_kw={"lw": 1},
                       label=f"trained on {LABEL[reg]}" if j == 0 else None)
                ax.annotate(f"{m:.3f}", (x, hi), textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=8, color=INK2)
            r = float(np.mean([c[ref] for c in here]))
            ax.hlines(r, j - 0.4, j + 0.4, colors=GREY, linestyles=":", lw=1.6,
                      label="random legal player" if j == 0 else None)
        ax.set_xticks(range(len(evals)), [f"{e}-game test positions" for e in evals])
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle("Move quality with legality guaranteed: the model picks its most likely legal turn",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig_h2_moves.png")
    plt.close(fig)


def fig_anchor(probes_eot, probes_dice):
    """Where is the board readable: at the eot of turn t, or at turn t+1's
    dice (where the model must choose the next move)? Same labels."""
    if not any(p["ckpt"] == "final" for p in probes_dice):
        return
    regimes = [r for r in ("random", "gnubg")
               if any(regime_of(p["run"]) == r and p["ckpt"] == "final" for p in probes_dice)]
    fig, axes = plt.subplots(1, len(regimes), figsize=(5.2 * len(regimes), 3.8), sharey=True,
                             squeeze=False)
    for ax, reg in zip(axes[0], regimes):
        for probes, marker, name, alpha in ((probes_eot, "o", "eot of turn t", 0.5),
                                            (probes_dice, "^", "dice of turn t+1", 1.0)):
            for ck, color, ls, lw in (("final", COLORS[reg], "-", 2), ("init", GREY, "--", 1.4)):
                ys = [np.array([l["rel11"]["acc"] for l in p["layers"]]) for p in probes
                      if p["ckpt"] == ck and regime_of(p["run"]) == reg and p["dataset"].startswith(reg)]
                if ys:
                    ax.plot(np.arange(len(ys[0])), np.mean(ys, 0), color=color, ls=ls, lw=lw,
                            marker=marker, ms=4.5, alpha=alpha if ck == "final" else 1.0,
                            label=f"{'trained' if ck == 'final' else 'random-weight'}: {name}")
        ax.set_xlabel("layer (0 = embeddings only)")
        ax.set_ylabel("per-point accuracy (11 classes)")
        ax.set_title(LABEL[reg], color=COLORS[reg])
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Where is the board readable? Same board, two read-out positions",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_anchor.png")
    plt.close(fig)


def fig_same_positions(probes, tag=""):
    """Both models probed on the SAME games (each regime's test set), so the
    comparison is not confounded by different positions or baselines."""
    evals = []
    for ev in ("random", "gnubg"):
        here = [p for p in probes if p["dataset"].startswith(ev) and p["ckpt"] == "final"]
        if {regime_of(p["run"]) for p in here} == {"random", "gnubg"}:
            evals.append(ev)
    if not evals:
        return
    fig, axes = plt.subplots(1, len(evals), figsize=(5.2 * len(evals), 3.8), sharey=True, squeeze=False)
    for ax, ev in zip(axes[0], evals):
        for reg in ("random", "gnubg"):
            for ck, ls, lw, color in (("final", "-", 2, COLORS[reg]), ("init", "--", 1.3, GREY)):
                ys = [np.array([l["rel11"]["acc"] for l in p["layers"]]) for p in probes
                      if p["dataset"].startswith(ev) and regime_of(p["run"]) == reg and p["ckpt"] == ck]
                if not ys:
                    continue
                label = (f"trained on {LABEL[reg]}" if ck == "final"
                         else ("random-weight controls" if reg == "random" else None))
                ax.plot(np.arange(len(ys[0])), np.mean(ys, 0), color=color, ls=ls, lw=lw,
                        marker="o" if ck == "final" else None, ms=4, label=label)
        ax.set_title(f"probed on {ev}-game test positions", color=INK)
        ax.set_xlabel("layer (0 = embeddings only)")
        ax.set_ylabel("per-point accuracy (11 classes)")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"Same positions, both models [{WHERE[tag]}]", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"fig_same_positions{tag}.png")
    plt.close(fig)


# ------------------------------------------------------------------ summary tables
EXP_TITLE = {"remove": "remove: mine -> empty at the top hop's start",
             "add": "add: empty -> mine 2 at a playable point",
             "block": "block: -> theirs 2 at the top hop's landing point"}
EXP_YLABEL = {"remove": "P(first hop starts there)", "add": "P(first hop starts there)",
              "block": "P(first hop lands there)"}


def interv_series(r, exp, kind, mode="onward", scale=1.0):
    """P(metric) over start layers 1..8 for one result file. 'onward' from the
    last layer is the same edit as 'single' there, so it is taken from single."""
    cfg = {(c["mode"], c["layer"]): c for c in r["experiments"][exp]["configs"]
           if c["kind"] == kind and c["scale"] == scale}
    layers = sorted({layer for _, layer in cfg})
    return layers, np.array([(cfg.get((mode, layer)) or cfg[("single", layer)])["metric"]["mean"]
                             for layer in layers])


def fig_intervene(interv, mode="onward", scale=1.0, fname="fig_intervene.png", where="the decision point"):
    """Causal test: edit the probed board at the decision point; does the
    predicted first hop change as the edited board says? Rows = data regime,
    columns = the three edits. Lines: probe edit (colour), random edit of the
    same size (grey dotted), no edit (grey dashed)."""
    finals = [r for r in interv if r["ckpt"] == "final" and r["dataset"].startswith(regime_of(r["run"]))]
    regimes = [g for g in ("random", "gnubg") if any(regime_of(r["run"]) == g for r in finals)]
    if not regimes:
        return
    fig, axes = plt.subplots(len(regimes), 3, figsize=(12, 3.3 * len(regimes)), sharex=True, squeeze=False)
    for i, reg in enumerate(regimes):
        rs = [r for r in finals if regime_of(r["run"]) == reg]
        for j, exp in enumerate(("remove", "add", "block")):
            ax = axes[i, j]
            for kind, style in (("probe", dict(color=COLORS[reg], marker="o", ms=4.5,
                                               label=f"probe edit: {LABEL[reg]}")),
                                ("random", dict(color=GREY, ls=":", marker="s", ms=3.5, lw=1.6,
                                                label="random edit, same size"))):
                series = [interv_series(r, exp, kind, mode, scale) for r in rs]
                x, ys = series[0][0], np.array([s for _, s in series])
                if len(ys) > 1:
                    ax.fill_between(x, ys.min(0), ys.max(0), color=style["color"], alpha=0.18, lw=0)
                ax.plot(x, ys.mean(0), **style)
            clean = np.mean([r["experiments"][exp]["clean"]["mean"] for r in rs])
            ax.axhline(clean, color=GREY, ls="--", lw=1.4, label="no edit")
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(EXP_TITLE[exp], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{LABEL[reg]}\n{EXP_YLABEL[exp]}", color=INK2)
            else:
                ax.set_ylabel(EXP_YLABEL[exp])
            if i == len(regimes) - 1:
                ax.set_xlabel("edited from layer ... to the last" if mode == "onward" else "edited layer")
    found = {}
    for ax in axes[:, 0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            found.setdefault(lab, h)
    fig.legend(list(found.values()), list(found.keys()), loc="lower center", ncol=len(found), fontsize=9)
    how = "layers L to 8" if mode == "onward" else "layer L only"
    nseed = max(sum(regime_of(r["run"]) == g for r in finals) for g in regimes)
    seeds = "Mean over seeds, band = range" if nseed > 1 else "Seed 0 only"
    fig.suptitle(f"Causal test: edit the probed board at {where} ({how}, {scale:g}x the "
                 f"smallest edit). {seeds}", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / fname)
    plt.close(fig)


def span_md(interv1, interv4):
    """One-token vs four-token edits (eot, player, high die, low die), same items."""
    if not interv4:
        return []
    L = ["## Causal test, editing four tokens instead of one", "",
         "Span 4 = the same edit applied to the eot that ends turn t and to turn t+1's player, high-die "
         "and low-die tokens (all four follow the same board), each token with its own probes "
         "(`eval_intervene.py --span 4`). Onward edits, x1; same decision points and same seeds as the "
         "one-token test. P: no edit -> probe edit (random edit of the same size), mean over start layers "
         "1-8; 'best layer' = the start layer where the probe edit moves P most, with its random edit.", "",
         "| model data | edit | seeds | one token, mean | four tokens, mean | one token, best layer "
         "| four tokens, best layer | reads target (probe / random), four tokens |",
         "|---|---|---|---|---|---|---|---|"]
    for reg in ("random", "gnubg"):
        r4 = [r for r in interv4 if regime_of(r["run"]) == reg and r["ckpt"] == "final"
              and r["dataset"].startswith(reg)]
        runs4 = {r["run"] for r in r4}
        r1 = [r for r in interv1 if r["run"] in runs4 and r["ckpt"] == "final"
              and r["dataset"].startswith(reg)]
        if not r4:
            continue
        for exp in ("remove", "add", "block"):
            def fmt(rs):
                if not rs:
                    return "-"
                clean = np.mean([r["experiments"][exp]["clean"]["mean"] for r in rs])
                pr = np.mean([interv_series(r, exp, "probe")[1].mean() for r in rs])
                rd = np.mean([interv_series(r, exp, "random")[1].mean() for r in rs])
                return f"{clean:.3f} -> {pr:.3f} ({rd:.3f})"

            def best(rs):
                if not rs:
                    return "-"
                x, pr = interv_series(rs[0], exp, "probe")
                pr = np.mean([interv_series(r, exp, "probe")[1] for r in rs], axis=0)
                rd = np.mean([interv_series(r, exp, "random")[1] for r in rs], axis=0)
                clean = np.mean([r["experiments"][exp]["clean"]["mean"] for r in rs])
                k = int(np.argmax(np.abs(pr - clean)))
                return f"L{x[k]}: {pr[k]:.3f} ({rd[k]:.3f})"

            def reads(kind):
                return np.mean([np.mean([c["reads_target"] for c in r["experiments"][exp]["configs"]
                                         if c["kind"] == kind and c["scale"] == 1.0]) for r in r4])
            seeds = ",".join(sorted(r["run"].rsplit("seed", 1)[1] for r in r4))
            L.append(f"| {reg} | {exp} | {seeds} | {fmt(r1)} | {fmt(r4)} | {best(r1)} | {best(r4)} | "
                     f"{reads('probe'):.2f} / {reads('random'):.2f} |")
    L.append("")
    return L


def interv_md(interv):
    """Table: per model and edit, P before / after (mean over start layers)."""
    finals = sorted((r for r in interv if r["ckpt"] == "final"), key=lambda r: (r["run"], r["dataset"]))
    if not finals:
        return []
    L = ["## Causal interventions on the probed board (decision point)", "",
         "At turn t+1's low-die token, the activation is edited so that the layer's rel11 probe reads "
         "ONE point differently (the other 23 unchanged), at every layer from the start layer on, "
         "with the smallest edit the probe accepts (x1) or twice that (x2). Random = an edit of exactly "
         "the same size in a random direction. P = the model's probability that its first hop starts "
         "at (remove, add) or lands on (block) the edited point. Numbers are means over start layers "
         "1-8; `best` = the start layer with the largest probe effect. "
         "`reads target` / `others changed` = what the probe reads after the edit (probe / random). "
         "Bootstrap CIs over games are in `results/intervene/`.", "",
         "| model | edit | n | size | P no edit | P probe edit (mean) | P random edit (mean) | "
         "best start layer: probe / random | reads target (probe / random) | others changed (probe) | "
         "\\|edit\\| / \\|activation\\| |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in finals:
        for exp in ("remove", "add", "block"):
            e = r["experiments"][exp]
            for scale in sorted({c["scale"] for c in e["configs"]}):
                x, pr = interv_series(r, exp, "probe", "onward", scale)
                _, rd = interv_series(r, exp, "random", "onward", scale)
                eff = pr - e["clean"]["mean"]
                b = int(np.argmax(eff) if exp == "add" else np.argmin(eff))
                cs = [c for c in e["configs"] if c["scale"] == scale and c["mode"] == "onward"]
                cr = [c for c in cs if c["kind"] == "random"]
                cp = [c for c in cs if c["kind"] == "probe"]
                L.append(f"| {r['run']} | {exp} | {e['n']} | x{scale:g} | {e['clean']['mean']:.3f} | "
                         f"{pr.mean():.3f} | {rd.mean():.3f} | L{x[b]}: {pr[b]:.3f} / {rd[b]:.3f} | "
                         f"{np.mean([c['reads_target'] for c in cp]):.2f} / "
                         f"{np.mean([c['reads_target'] for c in cr]):.2f} | "
                         f"{np.mean([c['others_changed'] for c in cp]):.3f} | "
                         f"{np.mean([c['rel_norm'] for c in cp]):.2f} |")
    L.append("")
    return L


def fmt_ci(v, ci):
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


CLASS_NAMES = ["theirs 5+", "theirs 4", "theirs 3", "theirs 2", "theirs 1", "empty",
               "mine 1", "mine 2", "mine 3", "mine 4", "mine 5+"]


def error_analysis_md(probes_all):
    """Script-generated error analysis for every trained model's linear probe
    (best layer), next to the same layer of its random-weight control."""
    L = ["## Error analysis (linear probe, best layer of each trained model)", ""]
    finals = [p for p in probes_all if p["ckpt"] == "final" and not p.get("mlp")
              and p["dataset"].startswith(regime_of(p["run"]))]
    for p in sorted(finals, key=lambda p: (p.get("anchor", "eot"), p["run"])):
        b = best_layer(p)
        r = b["rel11"]
        ctrl = next((c for c in probes_all if c["run"] == p["run"] and c["ckpt"] == "init"
                     and c["dataset"] == p["dataset"] and c.get("anchor", "eot") == p.get("anchor", "eot")
                     and not c.get("mlp")), None)
        cr = ctrl["layers"][b["layer"]]["rel11"] if ctrl else None
        L += [f"### {p['run']}, read at {p.get('anchor', 'eot')}, layer {b['layer']}", ""]
        if "unseen" in r:
            L.append(f"- Test positions never seen in training: {100 * (1 - r['seen_frac']):.1f}%. "
                     f"Accuracy on them {r['unseen']['acc']:.3f} (all positions {r['acc']:.3f}).")
        L.append("- By the turn just played: " + "; ".join(
            f"{t} {v['acc']:.3f}" + (f" (control {cr['by_type'][t]['acc']:.3f})" if cr else "")
            for t, v in r["by_type"].items()) + ".")
        if "confusion" in r:
            cm = np.array(r["confusion"])
            rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
            L.append("- Recall by class: " + ", ".join(f"{n} {x:.2f}" for n, x in zip(CLASS_NAMES, rec)) + ".")
            off = cm.copy()
            np.fill_diagonal(off, 0)
            top = np.argsort(-off.ravel())[:3]
            L.append("- Most common errors (share of all errors): " + "; ".join(
                f"{CLASS_NAMES[i // 11]} read as {CLASS_NAMES[i % 11]} {off.ravel()[i] / off.sum():.1%}"
                for i in top) + ".")
            pp = np.array(r["per_point_acc"])
            L.append(f"- Per point: my home board (1-6) {pp[:6].mean():.3f}, outer boards (7-18) "
                     f"{pp[6:18].mean():.3f}, their home board (19-24) {pp[18:].mean():.3f}.")
        L.append("- Other targets (R²): " + ", ".join(
            f"{k} {b[k]['r2']:.3f}" for k in ("pip_diff", "bar_mine", "bar_theirs", "off_mine", "off_theirs")) +
            f"; pip-difference MAE {b['pip_diff']['mae']:.1f} pips.")
        L.append("")
    return L


def headline_md(probes_all, play, constrained, interv=(), what=""):
    """The numbers for the talk: per regime, mean over seeds [min-max], own test data."""
    def own(rows, reg, ck="final", **match):
        out = []
        for r in rows:
            if regime_of(r["run"]) != reg or r["ckpt"] != ck or not r["dataset"].startswith(reg):
                continue
            if any(r.get(k, d) != v for k, (v, d) in match.items()):
                continue
            out.append(r)
        return out

    def stat(vals):
        if not vals:
            return "-"
        v = np.array(vals, dtype=float)
        return f"{v.mean():.3f}" + (f" [{v.min():.3f}-{v.max():.3f}]" if len(v) > 1 else "") + f" (n={len(v)})"

    def best_acc(p):
        return best_layer(p)["rel11"]["acc"]

    rows = [
        ("test loss on move tokens (nats/move token)", lambda reg: [r["test_loss"]["move"] for r in own(play, reg)]),
        ("  test loss, all graded tokens (the training objective)",
         lambda reg: [r["test_loss"]["all"] for r in own(play, reg)]),
        ("legal turns, greedy", lambda reg: [r["greedy"]["legal"] for r in own(play, reg)]),
        ("legal turns, sampled T=1", lambda reg: [r["sampled_t1"]["legal"] for r in own(play, reg)]),
        ("constrained: agreement with gnubg", lambda reg: [r["matches_gnubg"] for r in own(constrained, reg)]),
        ("constrained: equity loss", lambda reg: [r["equity_loss"] for r in own(constrained, reg)]),
        ("probe at next turn's dice: per-point acc", lambda reg: [best_acc(p) for p in own(
            probes_all, reg, anchor=("dice", "eot"), mlp=(False, False))]),
        ("  same, random-weight control", lambda reg: [best_acc(p) for p in own(
            probes_all, reg, ck="init", anchor=("dice", "eot"), mlp=(False, False))]),
        ("probe at next turn's dice: pip-diff R²", lambda reg: [best_layer(p)["pip_diff"]["r2"] for p in own(
            probes_all, reg, anchor=("dice", "eot"), mlp=(False, False))]),
        ("probe at next turn's dice: absolute frame", lambda reg: [best_layer(p)["abs11"]["acc"] for p in own(
            probes_all, reg, anchor=("dice", "eot"), mlp=(False, False))]),
        ("probe at eot: per-point acc", lambda reg: [best_acc(p) for p in own(
            probes_all, reg, anchor=("eot", "eot"), mlp=(False, False))]),
        ("  same, random-weight control", lambda reg: [best_acc(p) for p in own(
            probes_all, reg, ck="init", anchor=("eot", "eot"), mlp=(False, False))]),
    ]
    L = ["## Headline numbers (own test data; mean over seeds [min-max])", ""] + ([what, ""] if what else []) + [
         "| measure | random-legal data | engine-guided data |", "|---|---|---|"]
    for name, f in rows:
        L.append(f"| {name} | {stat(f('random'))} | {stat(f('gnubg'))} |")

    def causal(reg, exp, mode="onward", layers=None):
        rs = own(list(interv), reg)
        if not rs:
            return "-"
        vals = {}
        for kind in ("probe", "random"):
            per_seed = []
            for r in rs:
                x, y = interv_series(r, exp, kind, mode, 1.0)
                per_seed.append(np.mean([v for l, v in zip(x, y) if layers is None or l in layers]))
            vals[kind] = np.mean(per_seed)
        clean = np.mean([r["experiments"][exp]["clean"]["mean"] for r in rs])
        return f"{clean:.3f} -> {vals['probe']:.3f} (random edit {vals['random']:.3f}) (n={len(rs)})"

    if interv:
        L += ["", "Causal edits of the probed board at the decision point (x1 = the smallest edit the "
              "probe accepts; P no edit -> probe edit (random edit of the same size); mean over start "
              "layers 1-8 and seeds; details in the causal-interventions section):", "",
              "| edit | random-legal data | engine-guided data |", "|---|---|---|"]
        for exp, what in (("remove", "remove my checkers where the top hop starts: P(hop from there)"),
                          ("add", "add 2 of mine on an empty playable point: P(hop from there)"),
                          ("block", "block the top hop's landing point: P(hop lands there)")):
            L.append(f"| {what}, layers L-8 | {causal('random', exp)} | {causal('gnubg', exp)} |")
        for exp in ("remove", "add", "block"):
            L.append(f"| {exp}, one layer only (mean over L = 1-8) | {causal('random', exp, 'single')} | "
                     f"{causal('gnubg', exp, 'single')} |")
    L.append("")
    return L


# ------------------------------------------------------------------ scale check
def _scale_rows(reg, probes, play, constrained, interv):
    """{measure: [values]} for the final checkpoint(s) of one regime's runs."""
    oth = other_regime(reg)

    def pick(rows, data_reg=reg, ck="final", **match):
        return [r for r in rows if base_regime(r["run"]) == reg and r["ckpt"] == ck
                and r["dataset"].startswith(data_reg)
                and all(r.get(k, d) == v for k, (v, d) in match.items())]

    dice = dict(anchor=("dice", "eot"), mlp=(False, False))
    out = {
        "test loss on move tokens (nats/move token)": [r["test_loss"]["move"] for r in pick(play)],
        "  test loss, all graded tokens": [r["test_loss"]["all"] for r in pick(play)],
        "legal turns, greedy": [r["greedy"]["legal"] for r in pick(play)],
        "legal turns, sampled T=1": [r["sampled_t1"]["legal"] for r in pick(play)],
        "legal turns on the other data's games": [r["greedy"]["legal"] for r in pick(play, oth)],
        "constrained: agreement with gnubg": [r["matches_gnubg"] for r in pick(constrained)],
        "constrained: equity loss": [r["equity_loss"] for r in pick(constrained)],
        "constrained on the other data's positions: agreement": [r["matches_gnubg"] for r in pick(constrained, oth)],
        "probe at dice: per-point acc": [best_layer(p)["rel11"]["acc"] for p in pick(probes, **dice)],
        "  same, random-weight control": [best_layer(p)["rel11"]["acc"] for p in pick(probes, ck="init", **dice)],
        "  same, test positions never seen in training": [best_layer(p)["rel11"]["unseen"]["acc"]
                                                          for p in pick(probes, **dice)],
        "  whole board exactly right": [best_layer(p)["rel11"]["exact_board"] for p in pick(probes, **dice)],
        "probe at dice: pip-diff R²": [best_layer(p)["pip_diff"]["r2"] for p in pick(probes, **dice)],
        "probe at dice: absolute frame": [best_layer(p)["abs11"]["acc"] for p in pick(probes, **dice)],
        "probe at dice, other data's games": [best_layer(p)["rel11"]["acc"] for p in pick(probes, oth, **dice)],
        "probe at eot: per-point acc": [best_layer(p)["rel11"]["acc"] for p in pick(
            probes, anchor=("eot", "eot"), mlp=(False, False))],
    }
    for exp in ("remove", "add", "block"):
        rs = pick(list(interv))
        for kind in ("clean", "probe", "random"):
            vals = []
            for r in rs:
                if kind == "clean":
                    vals.append(r["experiments"][exp]["clean"]["mean"])
                else:
                    vals.append(float(np.mean(interv_series(r, exp, kind, "onward", 1.0)[1])))
            out[f"causal {exp}: {'no edit' if kind == 'clean' else kind + ' edit'}"] = vals
    return out


def _sizes(main, big, long=None):
    """[(size, data)] for the sizes that have results, in the order small, long, big."""
    out = [("small", main)]
    if long and (long["probes"] or long["play"]):
        out.append(("long", long))
    if big["probes"] or big["play"]:
        out.append(("big", big))
    return out


def scale_md(main, big, long=None):
    """Small 2x2-grid models vs the scale-check models (longer training; wider + longer)."""
    sizes = _sizes(main, big, long)
    if len(sizes) == 1:
        return []
    L = ["## Scale check: a bigger model trained for longer", "",
         "small, 90M = the frozen design (width 256, 6.75M params, 90M tokens; 2 seeds, mean [min-max]). "
         "small, 270M = the same model trained 3x longer, the headline runs (`scripts/long_all.sh`, "
         "`scripts/long_extra.sh`; 2 seeds). big, 270M = width 384, 14.8M params, 270M tokens "
         "(`scripts/scale_all.sh`; seed 0 only). 270M tokens = the training data repeated ~3x. Every other "
         "setting and every test set identical. Causal rows: P(...) as in the headline table, onward edits, x1, mean over start "
         "layers 1-8.", "",
         "| measure | " + " | ".join(f"{'random' if reg == 'random' else 'engine'} data, {SIZE_LABEL[size]}"
                                     for reg in ("random", "gnubg") for size, _ in sizes) + " |",
         "|---|" + "---|" * (2 * len(sizes))]
    tables = {(reg, size): _scale_rows(reg, *[d[k] for k in ("probes", "play", "constrained", "interv")])
              for reg in ("random", "gnubg") for size, d in sizes}

    def cell(vals, n_show=True):
        if not vals:
            return "-"
        v = np.array(vals, dtype=float)
        return f"{v.mean():.3f}" + (f" [{v.min():.3f}-{v.max():.3f}]" if len(v) > 1 else "")

    for name in tables[("random", "small")]:
        L.append(f"| {name} | " + " | ".join(cell(tables[(reg, size)][name])
                                            for reg in ("random", "gnubg") for size, _ in sizes) + " |")

    def mean(reg, size, name):
        v = tables[(reg, size)].get(name)
        return float(np.mean(v)) if v else None

    own, other = "probe at dice: per-point acc", "probe at dice, other data's games"
    L += ["", "H2 board on the same positions, at each size (probe at dice, per-point acc). Each row's "
          "two models are read on the same test games; the gap is random-data model minus engine-data model:",
          "", "| size | random games: random-data model | random games: engine-data model | gap | "
          "engine games: random-data model | engine games: engine-data model | gap |",
          "|---|---|---|---|---|---|---|"]
    for size, _ in sizes:
        rr, gr = mean("random", size, own), mean("gnubg", size, other)
        rg, gg = mean("random", size, other), mean("gnubg", size, own)
        f = lambda x: "-" if x is None else f"{x:.3f}"
        g = lambda a, b: "-" if a is None or b is None else f"{a - b:+.3f}"
        L.append(f"| {SIZE_LABEL[size]} | {f(rr)} | {f(gr)} | {g(rr, gr)} | {f(rg)} | {f(gg)} | {g(rg, gg)} |")

    if long is not None and big is not None:
        L += ["", "How much of the small-90M -> big-270M change the longer training alone gives "
              "((small 270M - small 90M) / (big 270M - small 90M); the rest comes from the extra width):", "",
              "| measure | random data | engine data |", "|---|---|---|"]
        for name in ("test loss on move tokens (nats/move token)", "legal turns, greedy",
                     "legal turns on the other data's games", "constrained: agreement with gnubg",
                     own, other, "  whole board exactly right"):
            cells = []
            for reg in ("random", "gnubg"):
                s, lo, b = (mean(reg, z, name) for z in ("small", "long", "big"))
                ok = None not in (s, lo, b) and abs(b - s) > 0.01
                cells.append(f"{(lo - s) / (b - s):.0%} ({s:.3f} -> {lo:.3f} -> {b:.3f})" if ok else "-")
            L.append(f"| {name.strip()} | " + " | ".join(cells) + " |")
    L += ["", "Board read-out during training (best-layer per-point accuracy at the decision point, seed 0):", "",
          "| run | 10% | 25% | 50% | 100% | tokens at 100% |", "|---|---|---|---|---|---|"]
    for size, d in sizes:
        p_rows = d["probes"]
        for reg in ("random", "gnubg"):
            accs, tok = {}, None
            for p in p_rows:
                if (base_regime(p["run"]) == reg and p["run"].endswith("seed0")
                        and p["dataset"].startswith(reg) and p.get("anchor") == "dice" and not p.get("mlp")):
                    accs[p["ckpt"]] = best_layer(p)["rel11"]["acc"]
                    if p["ckpt"] == "final":
                        tok = p["tokens_seen"]
            if accs:
                cells = " | ".join(f"{accs[c]:.3f}" if c in accs else "-"
                                   for c in ("10pct", "25pct", "50pct", "final"))
                L.append(f"| {reg}, {SIZE_LABEL[size]} | {cells} | " + (f"{tok / 1e6:.0f}M |" if tok else "- |"))
    L.append("")
    return L


def floor_md(floors, play):
    """Best possible test loss vs the trained models' test loss."""
    if not floors:
        return []
    L = ["## Loss floor: the best test loss any model could reach", "",
         "A perfect model of random-legal play still can't guess which legal play was picked: its loss "
         "is ln(number of distinct plays) per decision node, plus ln 2 per game for who starts "
         "(`scripts/loss_floor.py`, same 3,000 test games as the test loss). gnubg 0-ply is "
         "deterministic, so on engine games the move-token floor is 0 and only the ln 2 per game "
         "(on the first player token) is left. Move tokens are the headline: the player and eot "
         "tokens are nearly free and make up about half of all graded tokens.", "",
         "| data | floor per move token | models' move-token loss (seeds) | above the floor | "
         "floor per graded token | models' all-token loss (seeds) | above the floor |",
         "|---|---|---|---|---|---|---|"]
    for f in sorted(floors, key=lambda f: f["dataset"]):
        reg = f["dataset"].split("_")[0]
        mine = [p for p in play if regime_of(p["run"]) == reg and p["ckpt"] == "final"
                and p["dataset"] == f["dataset"]]
        mv_loss = [p["test_loss"]["move"] for p in mine]
        all_loss = [p["test_loss"]["all"] for p in mine]
        fl = f["floor_nats_per_graded_token"]
        mv = f["floor_nats_per_move_token"] if f.get("decision_nodes") else 0.0

        def gap(xs, floor):
            return f"{np.mean(xs) - floor:.3f}" if xs else "-"
        L.append(f"| {f['dataset']} | {mv:.3f} | " + ", ".join(f"{x:.3f}" for x in mv_loss)
                 + f" | {gap(mv_loss, mv)} | {fl:.3f} | " + ", ".join(f"{x:.3f}" for x in all_loss)
                 + f" | {gap(all_loss, fl)} |")
    L.append("")
    return L


def fig_scale(main, big, floors=(), long=None):
    """Small vs longer-trained vs big, four headline numbers, both data types: one axis per panel."""
    sizes = _sizes(main, big, long)
    if len(sizes) == 1:
        return
    t = {(reg, size): _scale_rows(reg, *[d[k] for k in ("probes", "play", "constrained", "interv")])
         for reg in ("random", "gnubg") for size, d in sizes}
    alpha = {"small": 0.4, "long": 0.7, "big": 1.0}
    panels = [("probe at dice: per-point acc", "board read-out (per-point acc)", "  same, random-weight control"),
              ("legal turns, greedy", "fully legal turns (greedy)", None),
              ("constrained: agreement with gnubg", "agreement with gnubg (legal moves only)", None),
              ("test loss on move tokens (nats/move token)", "test loss on move tokens (lower = better)", None)]
    fig, axes = plt.subplots(1, 4, figsize=(13 + 2 * (len(sizes) - 2), 3.8))
    floor = {f["dataset"].split("_")[0]: (f["floor_nats_per_move_token"] if f.get("decision_nodes") else 0.0)
             for f in floors}
    for ax, (key, title, ctrl) in zip(axes, panels):
        xs = []
        for i, reg in enumerate(("random", "gnubg")):
            for j, (size, _) in enumerate(sizes):
                x = i * (len(sizes) + 0.6) + j
                vals = t[(reg, size)][key]
                if not vals:
                    continue
                m = float(np.mean(vals))
                ax.bar(x, m, width=0.8, color=COLORS[reg], alpha=alpha[size],
                       edgecolor="white", linewidth=2)
                if len(vals) > 1:
                    ax.plot([x] * len(vals), vals, "o", color=INK2, ms=3.5)
                ax.text(x, m, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
                if ctrl and t[(reg, size)][ctrl]:
                    c = float(np.mean(t[(reg, size)][ctrl]))
                    ax.plot([x - 0.4, x + 0.4], [c, c], color=GREY, ls="--", lw=1.5)
                if key.startswith("test loss") and reg in floor:
                    ax.plot([x - 0.4, x + 0.4], [floor[reg]] * 2, color=INK, ls=":", lw=1.5)
                xs.append((x, SIZE_LABEL[size].replace(", ", "\n")))
            ax.annotate("random data" if reg == "random" else "engine data",
                        xy=(i * (len(sizes) + 0.6) + (len(sizes) - 1) / 2, -0.25),
                        xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=9, color=INK)
        ax.set_xticks([x for x, _ in xs], [l for _, l in xs], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="x", visible=False)
    what = ("small model 90M tokens (light; dots = seeds), same model 270M tokens (mid), bigger model "
            "270M tokens (solid)" if len(sizes) == 3 else
            "small model (light; dots = seeds) vs bigger model trained 3x longer (solid)")
    fig.suptitle(f"Scale check: {what}. Grey dashed = untrained control; black dotted = best possible loss",
                 x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_scale.png")
    plt.close(fig)


def fig_scale_dynamics(main, big, training_all, long=None):
    """Board read-out and validation loss against tokens seen, for each model size."""
    sizes = _sizes(main, big, long)
    if len(sizes) == 1:
        return
    style = {"small": "--", "long": ":", "big": "-"}
    prefix = {v: k for k, v in SCALE.items()} | {"small": ""}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for size, d in sizes:
        rows, ls = d["probes"], style[size]
        for reg in ("random", "gnubg"):
            pts = sorted((p["tokens_seen"] / 1e6, best_layer(p)["rel11"]["acc"]) for p in rows
                         if base_regime(p["run"]) == reg and p["run"].endswith("seed0")
                         and p["dataset"].startswith(reg) and p.get("anchor") == "dice"
                         and not p.get("mlp") and p["ckpt"] != "init")
            if pts:
                a1.plot(*zip(*pts), ls=ls, marker="o", ms=4, color=COLORS[reg],
                        label=f"{LABEL[reg]}, {SIZE_LABEL[size]}")
            recs = training_all.get(f"{prefix[size]}{reg}_seed0", [])
            if recs:
                a2.plot([r["tokens"] / 1e6 for r in recs], [r["val_loss"] for r in recs], ls=ls,
                        color=COLORS[reg], label=f"{LABEL[reg]}, {SIZE_LABEL[size]}")
    a1.set_xlabel("training tokens (millions)")
    a1.set_ylabel("best-layer per-point accuracy")
    a1.set_title("Board read-out at the decision point during training", loc="left")
    a1.legend(fontsize=7.5)
    a2.set_xlabel("training tokens (millions)")
    a2.set_ylabel("validation loss")
    a2.set_ylim(top=1.6)
    a2.set_title("Validation loss (same runs)", loc="left")
    a2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_scale_dynamics.png")
    plt.close(fig)


def summary_md(probes, play, training, constrained=(), interv=(), scale=None, floors=(), interv4=(),
               interv4_base=(), what="", path=RES / "SUMMARY.md"):
    L = ["# Results summary", "",
         "_Generated by `scripts/make_figures.py` from the files in `results/`; do not edit by hand. Author: Aaron Herbert; the generating script is AI-generated (see AUTHORSHIP.md)._", ""]
    L += headline_md(probes, play, list(constrained), list(interv), what=what)
    L += floor_md(list(floors), play)
    L += span_md(list(interv4_base), list(interv4))
    if scale:
        L += scale_md(*scale)
    if play:
        L += ["## Behaviour (held-out test games)", "",
              "Greedy decoding. Legal = a complete legal turn per OpenSpiel. "
              "gnubg agreement = same resulting board as gnubg 0-ply's best move. "
              "95% CIs bootstrap over games.", "",
              "| model | ckpt | eval data | move-token loss | all-token loss | no-context loss (all tokens) "
              "| legal turns | legal (sampled T=1) | gnubg agreement | mean equity loss |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(play, key=lambda p: (p["run"], p["ckpt"], p["dataset"])):
            g, s = p["greedy"], p["sampled_t1"]
            L.append(f"| {p['run']} | {p['ckpt']} | {p['dataset']} | {p['test_loss']['move']:.4f} | "
                     f"{p['test_loss']['all']:.4f} | "
                     f"{p['unigram_baseline_loss']:.4f} | {fmt_ci(g['legal'], g['legal_ci'])} | "
                     f"{s['legal']:.3f} | "
                     f"{fmt_ci(g['matches_gnubg'], g['matches_gnubg_ci']) if 'matches_gnubg' in g else '-'} | "
                     f"{g.get('mean_equity_loss', float('nan')):.4f} |")
        L += ["", "Legal-turn rate by the TRUE turn's type (greedy):", "",
              "| model | ckpt | eval data | " + " | ".join(("pass", "ordinary", "hit", "bearoff")) + " |",
              "|---|---|---|---|---|---|---|"]
        for p in sorted(play, key=lambda p: (p["run"], p["ckpt"], p["dataset"])):
            bt = p["greedy"]["by_type"]
            cells = [f"{bt[t]['legal']:.3f} (n={bt[t]['n']})" if t in bt else "-"
                     for t in ("pass", "ordinary", "hit", "bearoff")]
            L.append(f"| {p['run']} | {p['ckpt']} | {p['dataset']} | " + " | ".join(cells) + " |")
        L.append("")
    if constrained:
        L += ["## Constrained decoding: the model picks among legal turns", "",
              "Only turns with at least 2 distinct legal turns. Agreement = same resulting board as "
              "gnubg 0-ply. Equity loss in gnubg's 0-ply evaluation. The random legal player is the "
              "expectation over a uniform choice. 95% CIs bootstrap over games.", "",
              "| model | ckpt | positions | decisions | gnubg agreement | random-player agreement | "
              "equity loss | random-player equity loss | mean P(gnubg move) | P(any legal turn) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(constrained, key=lambda c: (c["run"], c["ckpt"], c["dataset"])):
            if "matches_gnubg" not in c:
                continue
            L.append(f"| {c['run']} | {c['ckpt']} | {c['dataset']} | {c['decisions']} | "
                     f"{fmt_ci(c['matches_gnubg'], c['matches_gnubg_ci'])} | {c['random_agreement']:.3f} | "
                     f"{fmt_ci(c['equity_loss'], c['equity_loss_ci'])} | {c['random_equity_loss']:.4f} | "
                     f"{c['mean_p_gnubg_move']:.3f} | {c['mean_legal_mass']:.3f} |")
        L.append("")
    L += interv_md(list(interv))
    if probes:
        L += ["## Board probes (held-out test games)", "",
              "Best layer per model for the 11-class mine/theirs probe; the same "
              "layer's other numbers. `init` = random-weight control. "
              "Majority = always predict each point's most common class. "
              "'eot' = read at the end of turn t (the proposal's position); 'dice' = read at "
              "turn t+1's dice, where the model must choose its next move (same labels). "
              "'MLP' = the one-hidden-layer backup probe.", "",
              "| model | ckpt | eval data | read at / probe | best layer | per-point acc [95% CI] | macro acc | exact board | "
              "unseen-position acc | layer-0 acc (embeddings) | abs-frame acc (linear) | "
              "3-class acc | pip-diff R² | majority acc |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(probes, key=lambda p: (p["run"], p["ckpt"], p["dataset"],
                                               p.get("anchor", "eot"), bool(p.get("mlp")))):
            key = "mlp_rel11" if p.get("mlp") else "rel11"
            b = best_layer(p, key)
            r = b[key]
            un = (f"{r['unseen']['acc']:.3f} ({100 * (1 - r['seen_frac']):.0f}% of test)"
                  if "unseen" in r else "-")
            how = f"{p.get('anchor', 'eot')} {'MLP' if p.get('mlp') else 'linear'}"
            L.append(f"| {p['run']} | {p['ckpt']} | {p['dataset']} | {how} | {b['layer']} | "
                     f"{fmt_ci(r['acc'], r['acc_ci'])} | {r['macro_acc']:.3f} | {r['exact_board']:.3f} | "
                     f"{un} | {p['layers'][0][key]['acc']:.3f} | {b['abs11']['acc']:.3f} | "
                     f"{b['rel3']['acc']:.3f} | {b['pip_diff']['r2']:.3f} | "
                     f"{p['baselines']['rel11']['acc']:.3f} |")
        L.append("")
    if training:
        L += ["## Training runs", "", "| run | tokens seen | final val loss | minutes |", "|---|---|---|---|"]
        for run, recs in sorted(training.items()):
            s = RES / "training" / f"{run}__summary.json"
            mins = f"{json.loads(s.read_text())['minutes']:.0f}" if s.exists() else "running"
            L.append(f"| {run} | {recs[-1]['tokens'] / 1e6:.1f}M | {recs[-1]['val_loss']:.4f} | {mins} |")
        L.append("")
    if probes:
        L += error_analysis_md(probes)
    path.write_text("\n".join(L))


def main():
    global FIG
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--headline", choices=tuple(HEADLINE), default="270M",
                    help="which runs fill the main tables and figures (default: 270M tokens)")
    args = ap.parse_args()
    head = HEADLINE[args.headline]
    if head != "long":
        FIG = RES / f"figures_{args.headline}"
    FIG.mkdir(parents=True, exist_ok=True)
    copy_training_logs()

    def load(name):
        return load_json_dir(RES / name) if (RES / name).exists() else []

    def size(rows, z):
        return [r for r in rows if scale_size(r["run"]) == z]

    rows = {k: load(k) for k in ("probes", "play", "constrained", "intervene")}
    interv_all = [r for r in rows["intervene"] if r.get("span", 1) == 1]
    interv4_all = [r for r in rows["intervene"] if r.get("span", 1) == 4]
    by_size = {z: {"probes": size(rows["probes"], z), "play": size(rows["play"], z),
                   "constrained": size(rows["constrained"], z), "interv": size(interv_all, z)}
               for z in ("small", "long", "big")}
    d = by_size[head]
    probes_all, play, constrained, interv = d["probes"], d["play"], d["constrained"], d["interv"]
    probes = [p for p in probes_all if p.get("anchor", "eot") == "eot" and not p.get("mlp")]
    probes_dice = [p for p in probes_all if p.get("anchor") == "dice" and not p.get("mlp")]
    # The four-token edit: from the headline runs (falls back to the 90M runs, seed 0, if absent).
    span_size = head if size(interv4_all, head) else "small"
    interv4, interv4_base = size(interv4_all, span_size), by_size[span_size]["interv"]
    training_all = load_training()
    training = {k: v for k, v in training_all.items() if scale_size(k) == head}
    floors = load("floor")
    what = {"long": "Headline runs: the main model (width 256, 6.75M params) trained on 270M tokens, about 3 "
                    "passes over each dataset (`long_<data>_seed<N>`). The 90M-token runs of the frozen design "
                    "are in `SUMMARY_90M.md` and the scale section below.",
            "small": "These are the 90M-token runs of the frozen design (`<data>_seed<N>`). The headline runs "
                     "(270M tokens) are in `SUMMARY.md`; the scale section below compares the sizes."}[head]
    for group, tag in ((probes, ""), (probes_dice, "_dice")):
        fig_probe(group, "rel11", "acc", "per-point accuracy (11 classes)", "fig_probe_acc.png",
                  "Linear probe: can the board be read? (mine/theirs, 11 classes)", "rel11", tag=tag)
        fig_probe(group, "rel11", "macro_acc", "macro accuracy (each class equal)", "fig_probe_macro.png",
                  "Same probe, macro accuracy", tag=tag)
        fig_probe(group, "pip_diff", "r2", "R² (pip difference, mine - theirs)", "fig_pip_r2.png",
                  "Linear probe: the race (pip difference)", tag=tag)
        fig_frames(group, tag=tag)
        fig_by_type(group, tag=tag)
        fig_per_point(group, tag=tag)
        fig_dynamics(group, training, tag=tag)
        fig_same_positions(group, tag=tag)
    fig_loss(training, play)
    fig_h2(constrained)
    fig_anchor(probes, probes_dice)
    fig_intervene(interv)
    fig_intervene(interv, mode="single", fname="fig_intervene_single.png")
    fig_intervene(interv, scale=2.0, fname="fig_intervene_x2.png")
    if interv4:
        fig_intervene(interv4, fname="fig_intervene_span4.png",
                      where="the 4 tokens eot .. low die" + (" (90M runs)" if span_size != head else ""))
    fig_scale(by_size["small"], by_size["big"], floors, long=by_size["long"])
    fig_scale_dynamics(by_size["small"], by_size["big"], training_all, long=by_size["long"])
    summary_md(probes_all, play, training, constrained, interv,
               scale=(by_size["small"], by_size["big"], by_size["long"]), floors=floors,
               interv4=interv4, interv4_base=interv4_base, what=what,
               path=RES / ("SUMMARY.md" if head == "long" else f"SUMMARY_{args.headline}.md"))
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    sys.exit(main())
