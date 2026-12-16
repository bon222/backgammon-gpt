# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-16, at Aaron's request.
# Ours: requested by Aaron for the report's dataset section. Full record: AUTHORSHIP.md.
"""The dataset figure for the report: how the two training sets differ.

    uv run python scripts/make_dataset_figure.py

Writes results/figures/fig_dataset.png and results/dataset_stats.json.

Reads only files that are already on disk:
  * data/<dataset>/cache_hop_L1536/train.npz   game lengths in tokens, AFTER
    preprocessing (games longer than 1,536 tokens or without a result are dropped)
  * data/<dataset>/cache_hop_L1536/stats.json  what was dropped
  * docs/pilot_metrics.json                    checkers per point and event rates,
    measured on the 5,000-game pilots by scripts/pilot_report.py

If data/ is missing (it is git-ignored), the saved results/dataset_stats.json
is used instead, so the figure can always be rebuilt from the repo alone.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATASETS = {"random": "random_s1_n200000", "gnubg": "gnubg_s1_n300000"}
LABEL = {"random": "random-legal (200k games)", "gnubg": "engine-guided, gnubg (300k games)"}
COLOR = {"random": "#2a7bd6", "gnubg": "#e8673c"}  # the same colours as make_figures.py
EVENTS = ("hit", "bar_entry", "bear_off", "pass", "double")
BINS = np.arange(0, 1537, 48)  # token-length histogram bins, up to the context length


def length_histogram(dataset):
    """Histogram of tokens per training game, from the cache's game offsets."""
    cache = REPO / "data" / dataset / "cache_hop_L1536"
    offsets = np.load(cache / "train.npz")["offsets"]
    lengths = np.diff(offsets)
    hist, _ = np.histogram(lengths, bins=BINS)
    stats = json.loads((cache / "stats.json").read_text())
    return {"hist": hist.tolist(), "mean": float(lengths.mean()), "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)), "games": int(len(lengths)),
            "dropped": stats["dropped"]}


def pilot_facts(regime):
    """Share of board points holding 0, 1, 2, 3, 4, 5+ checkers, and the share
    of turns with each special event, on the 5,000-game pilot."""
    d = json.loads((REPO / "docs" / "pilot_metrics.json").read_text())["datasets"][regime]
    counts = {int(k): v for k, v in d["point_abs_counts"].items()}
    total = sum(counts.values())
    per_point = [counts.get(k, 0) / total for k in range(5)]
    per_point.append(sum(v for k, v in counts.items() if k >= 5) / total)
    events = {e: d["events_turns"][e] / d["n_turns_total"] for e in EVENTS}
    return {"per_point": per_point, "events": events}


def collect():
    """Measure everything, or fall back to the saved stats if data/ is absent."""
    saved = REPO / "results" / "dataset_stats.json"
    try:
        out = {r: {**length_histogram(ds), **pilot_facts(r)} for r, ds in DATASETS.items()}
    except FileNotFoundError:
        print("data/ not found: using the saved results/dataset_stats.json")
        return json.loads(saved.read_text())
    saved.write_text(json.dumps(out, indent=1))
    return out


def plot(stats):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    centres = (BINS[:-1] + BINS[1:]) / 2

    # (a) game length in tokens: random games are about 1.75x longer
    ax = axes[0]
    for r in DATASETS:
        h = np.array(stats[r]["hist"], dtype=float)
        ax.plot(centres, h / h.sum(), color=COLOR[r], lw=2,
                label=f"{LABEL[r]}: mean {stats[r]['mean']:.0f}")
    ax.axvline(1536, color="grey", ls="--", lw=1)
    ax.text(1520, ax.get_ylim()[1] * 0.9, "context\nlimit 1,536", ha="right", va="top",
            fontsize=8, color="grey")
    ax.set_xlabel("tokens per game (training split)")
    ax.set_ylabel("share of games")
    ax.set_title("(a) Game length")
    ax.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.75))

    # (b) checkers on one point: about half of all points are empty
    ax = axes[1]
    x = np.arange(6)
    w = 0.38
    for i, r in enumerate(DATASETS):
        ax.bar(x + (i - 0.5) * w, stats[r]["per_point"], w, color=COLOR[r], label=r)
    ax.set_xticks(x, ["0", "1", "2", "3", "4", "5+"])
    ax.set_xlabel("checkers on a point")
    ax.set_ylabel("share of all points")
    ax.set_title("(b) What a probe must classify")
    ax.legend(fontsize=8, frameon=False)

    # (c) how often the hard events happen
    ax = axes[2]
    x = np.arange(len(EVENTS))
    for i, r in enumerate(DATASETS):
        ax.bar(x + (i - 0.5) * w, [stats[r]["events"][e] for e in EVENTS], w, color=COLOR[r], label=r)
    ax.set_xticks(x, ["hit", "bar\nentry", "bear\noff", "pass", "double"])
    ax.set_ylabel("share of turns")
    ax.set_title("(c) Special events per turn")
    ax.legend(fontsize=8, frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = REPO / "results" / "figures" / "fig_dataset.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    s = collect()
    for r in DATASETS:
        print(f"{r}: {s[r]['games']:,} train games, mean {s[r]['mean']:.1f} tokens, "
              f"median {s[r]['median']:.0f}, p95 {s[r]['p95']:.0f}, dropped {s[r]['dropped']}")
    plot(s)
