# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Measure the pilot datasets and write docs/pilot_report.md.

    uv run python scripts/pilot_report.py            # full report (~a few minutes)
    uv run python scripts/pilot_report.py --no-bench # skip the throughput benchmark

Every number in docs/pilot_report.md is computed here (nothing is typed by
hand). Raw numbers also go to docs/pilot_metrics.json.
"""

import argparse
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel

from bgpt.board import pip_count, read_board, signed_counts
from bgpt.generate import load_games, make_player, play_game
from bgpt.moves import dice_to_outcome
from bgpt.players import distinct_plays
from bgpt.tokenizers import SCHEMES, get_tokenizer, token_kind

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
REGIMES = ["random", "heuristic", "gnubg"]
PROJECT_GAMES = 25_000  # planned games per regime (proposal)
PARAMS = (5e6, 8e6)  # planned model size range
TOKENS_PER_PARAM = 20  # rule of thumb
CONTEXTS = [256, 512, 768, 1024, 1536, 2048]


def stats(xs):
    a = np.asarray(xs, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()), "min": float(a.min())}


def fmt(x, nd=1):
    if isinstance(x, float) and x.is_integer():
        return f"{int(x):,}"
    return f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}"


def board_key(b):
    return (tuple(b["x"]), tuple(b["o"]), tuple(b["bar"]), tuple(b["off"]))


def measure_dataset(path):
    manifest = json.loads((path / "manifest.json").read_text())
    splits = json.loads((path / "splits.json").read_text())
    split_of = {i: s for s, ids in splits.items() for i in ids}
    toks = {name: get_tokenizer(name) for name in SCHEMES}
    m = {"manifest": manifest, "turns": [], "hops": [], "tokens": {n: [] for n in SCHEMES},
         "loss_tokens": {n: [] for n in SCHEMES}, "events_turns": Counter(),
         "events_games": Counter(), "n_turns_total": 0, "winners": Counter(),
         "first_player_wins": 0, "tokens_used": {n: set() for n in SCHEMES},
         "point_abs_counts": Counter(), "bar_max": 0, "pipdiff": [], "positions": {},
         "split_positions": {"train": set(), "val": set(), "test": set()},
         "split_positions_late": {"train": set(), "val": set(), "test": set()},
         "order_turns": 0, "order_desc": 0}
    for g in load_games(path):
        turns = g["turns"]
        m["turns"].append(len(turns))
        m["hops"].append(sum(len(t["hops"]) for t in turns))
        m["winners"][g["winner"]] += 1
        m["first_player_wins"] += g["winner"] == g["first_player"]
        for name, tok in toks.items():
            seq = tok.encode(g)
            m["tokens"][name].append(len(seq))
            m["loss_tokens"][name].append(sum(token_kind(t) not in ("dice", "result", "framing") for t in seq) + 1)
            m["tokens_used"][name].update(seq)
        seen = set()
        split = split_of[g["index"]]
        for t_index, t in enumerate(turns):
            m["n_turns_total"] += 1
            dbl = t["dice"][0] == t["dice"][1]
            ev = {
                "double": dbl,
                "hit": any(t["hits"]),
                "bar_entry": any(h[0] == 25 for h in t["hops"]),
                "bear_off": any(h[1] == 0 for h in t["hops"]),
                "pass": not t["hops"],
                "partial_play": 0 < len(t["hops"]) < (4 if dbl else 2),
            }
            if len(t["hops"]) >= 2:  # hop order convention: sorted by from-point, high first?
                m["order_turns"] += 1
                froms = [h[0] for h in t["hops"]]
                m["order_desc"] += froms == sorted(froms, reverse=True)
            for k, v in ev.items():
                if v:
                    m["events_turns"][k] += 1
                    seen.add(k)
            b = t["board"]
            for c in signed_counts(b):
                m["point_abs_counts"][abs(c)] += 1
            m["bar_max"] = max(m["bar_max"], *b["bar"])
            m["pipdiff"].append(pip_count(b, 0) - pip_count(b, 1))
            key = board_key(b)
            m["positions"][key] = m["positions"].get(key, 0) + 1
            m["split_positions"][split].add(key)
            if t_index >= 4:  # from the 5th turn on (past the opening moves)
                m["split_positions_late"][split].add(key)
        for k in seen:
            m["events_games"][k] += 1
    m["disk_bytes"] = (path / "games.jsonl.gz").stat().st_size
    return m


def duplicate_action_stats(path, n_games=200):
    """Replay stored games and count raw legal action ids vs distinct plays."""
    game = pyspiel.load_game("backgammon")
    raw, distinct, nodes_with_dupes, nodes = 0, 0, 0, 0
    for k, g in enumerate(load_games(path)):
        if k >= n_games:
            break
        s = game.new_initial_state()
        for t_i, t in enumerate(g["turns"]):
            p = 0 if t["player"] == "x" else 1
            s.apply_action(dice_to_outcome(t["dice"], opening_player=p if t_i == 0 else None))
            for a in t["actions"]:
                la = s.legal_actions()
                d = len(distinct_plays(s, read_board(s)))
                raw += len(la)
                distinct += d
                nodes += 1
                nodes_with_dupes += len(la) > d
                s.apply_action(a)
    return {"decision_nodes": nodes, "mean_legal_action_ids": raw / nodes,
            "mean_distinct_plays": distinct / nodes, "share_nodes_with_duplicates": nodes_with_dupes / nodes}


def benchmark(n_games):
    """Single-process games/second for each player type (no multiprocessing)."""
    game = pyspiel.load_game("backgammon")
    out = {}
    configs = [("random", 0, n_games), ("heuristic", 0, n_games), ("gnubg", 0, n_games),
               ("gnubg", 1, max(20, n_games // 5)), ("gnubg", 2, max(10, n_games // 20))]
    for regime, plies, n in configs:
        label = regime if regime != "gnubg" else f"gnubg {plies}-ply"
        try:
            player = make_player(regime, plies)
        except FileNotFoundError:
            continue
        t0 = time.time()
        turns = 0
        for i in range(n):
            tr, _ = play_game(game, (player, player), 10_000_000 + i)
            turns += len(tr)
        dt = time.time() - t0
        if hasattr(player, "close"):
            player.close()
        out[label] = {"games": n, "seconds": dt, "games_per_second": n / dt,
                      "ms_per_turn": 1000 * dt / turns}
    return out


def write_report(results, bench, dup, path):
    L = []
    w = L.append
    w("# Pilot report (5,000 games per regime)")
    w("")
    w("> Generated by `scripts/pilot_report.py` from the datasets in `data/`. "
      "**Do not edit by hand**: rerun the script instead. Raw numbers: `docs/pilot_metrics.json`. Author: Aaron Herbert; the generating script is AI-generated (see AUTHORSHIP.md).")
    w("")
    w("## Datasets")
    w("")
    w("| regime | dataset | games | seed | git commit | generated | wall time | games/s (workers) |")
    w("|---|---|---|---|---|---|---|---|")
    for r, m in results.items():
        mf = m["manifest"]
        w(f"| {r} | `{mf['dataset']}` | {mf['num_games']:,} | {mf['seed']} | "
          f"`{(mf['git']['commit'] or 'none')[:8]}`{' (dirty)' if mf['git']['dirty'] else ''} | {mf['created']} | "
          f"{mf['timing']['seconds']:.1f} s | {mf['timing']['games_per_second']:,.0f} ({mf['timing']['workers']}) |")
    w("")
    w(f"gnubg settings: {results['gnubg']['manifest']['settings']['gnubg_plies']}-ply, cubeless, "
      "Jacoby off (gammons count, as in money play). "
      f"Engine fallbacks (gnubg play not mappable to OpenSpiel): "
      f"{results['gnubg']['manifest']['stats']['engine_fallbacks']}." if "gnubg" in results else "")
    w("")
    if bench:
        w("### Throughput, single process (one CPU core)")
        w("")
        w("| player | games timed | games/s | ms per turn | est. hours for 25k games on 1 core | on 8 cores |")
        w("|---|---|---|---|---|---|")
        for label, b in bench.items():
            h = PROJECT_GAMES / b["games_per_second"] / 3600
            w(f"| {label} | {b['games']} | {b['games_per_second']:,.1f} | {b['ms_per_turn']:.2f} | {h:.2f} | {h / 8:.2f} |")
        w("")
    w("## Game length")
    w("")
    w("| regime | turns mean | median | p95 | p99 | max | hops/game mean | hops p95 |")
    w("|---|---|---|---|---|---|---|---|")
    for r, m in results.items():
        t, h = stats(m["turns"]), stats(m["hops"])
        w(f"| {r} | {t['mean']:.1f} | {fmt(t['median'])} | {fmt(t['p95'])} | {fmt(t['p99'])} | {fmt(t['max'])} | "
          f"{h['mean']:.1f} | {fmt(h['p95'])} |")
    w("")
    w("A *turn* is one dice roll (so a double is one turn even though OpenSpiel uses two decision nodes for it).")
    w("")
    w("## Tokens per game (sets the context window: a whole game must fit)")
    w("")
    w("| regime | scheme | vocab | mean | median | p95 | p99 | max |")
    w("|---|---|---|---|---|---|---|---|")
    for r, m in results.items():
        for n in SCHEMES:
            s = stats(m["tokens"][n])
            w(f"| {r} | {n} | {get_tokenizer(n).vocab_size} | {s['mean']:.1f} | {fmt(s['median'])} | {fmt(s['p95'])} | "
              f"{fmt(s['p99'])} | {fmt(s['max'])} |")
    w("")
    w("### Share of games that fit in a context window of N tokens")
    w("")
    w("| regime | scheme | " + " | ".join(str(c) for c in CONTEXTS) + " |")
    w("|---|---|" + "---|" * len(CONTEXTS))
    for r, m in results.items():
        for n in SCHEMES:
            a = np.asarray(m["tokens"][n])
            w(f"| {r} | {n} | " + " | ".join(f"{(a <= c).mean() * 100:.1f}%" for c in CONTEXTS) + " |")
    w("")
    w("### Vocabulary")
    w("")
    w("| scheme | vocab size | tokens actually used (random / heuristic / gnubg pilot) |")
    w("|---|---|---|")
    for n in SCHEMES:
        used = " / ".join(str(len(results[r]["tokens_used"][n])) for r in results)
        w(f"| {n} | {get_tokenizer(n).vocab_size} | {used} |")
    w("")
    w("## How often the special events happen")
    w("")
    w("| regime | event | % of turns | % of games with at least one | per game (mean) |")
    w("|---|---|---|---|---|")
    for r, m in results.items():
        n_games, n_turns = len(m["turns"]), m["n_turns_total"]
        for ev in ["double", "hit", "bar_entry", "bear_off", "pass", "partial_play"]:
            w(f"| {r} | {ev} | {100 * m['events_turns'][ev] / n_turns:.2f}% | "
              f"{100 * m['events_games'][ev] / n_games:.1f}% | {m['events_turns'][ev] / n_games:.2f} |")
    w("")
    w("`pass` = no legal move at all. `partial_play` = some but not all dice could be used. "
      "`hit`/`bar_entry`/`bear_off` = at least one such hop in the turn.")
    w("")
    w("## Dataset size vs the ~20 tokens-per-parameter rule of thumb")
    w("")
    lo, hi = (p * TOKENS_PER_PARAM for p in PARAMS)
    w(f"Target: {TOKENS_PER_PARAM} tokens/parameter x {PARAMS[0] / 1e6:.0f}-{PARAMS[1] / 1e6:.0f}M parameters "
      f"= **{lo / 1e6:.0f}-{hi / 1e6:.0f}M tokens**. Projection = mean tokens/game x {PROJECT_GAMES:,} games "
      f"(all splits; the train split is 90% of it). 'Loss tokens' excludes dice, result and framing tokens "
      f"(the default loss mask), i.e. the tokens the model is actually trained to predict.")
    w("")
    w("| regime | scheme | tokens for 25k games | loss tokens for 25k | % of 100M | % of 160M | games needed for 100M | for 160M |")
    w("|---|---|---|---|---|---|---|---|")
    for r, m in results.items():
        for n in SCHEMES:
            mean = statistics.mean(m["tokens"][n])
            total = mean * PROJECT_GAMES
            loss_total = statistics.mean(m["loss_tokens"][n]) * PROJECT_GAMES
            w(f"| {r} | {n} | {total / 1e6:.1f}M | {loss_total / 1e6:.1f}M | {100 * total / lo:.0f}% | "
              f"{100 * total / hi:.0f}% | {lo / mean:,.0f} | {hi / mean:,.0f} |")
    w("")
    w("## Disk size")
    w("")
    w("| regime | games.jsonl.gz | bytes/game | projected for 25k games | uint8 token array for 25k games at the p99 length (hop) |")
    w("|---|---|---|---|---|")
    for r, m in results.items():
        per = m["disk_bytes"] / len(m["turns"])
        ctx = stats(m["tokens"]["hop"])["p99"]
        w(f"| {r} | {m['disk_bytes'] / 1e6:.1f} MB | {per:,.0f} | {per * PROJECT_GAMES / 1e6:.0f} MB | "
          f"{ctx * PROJECT_GAMES / 1e6:.0f} MB |")
    w("")
    w("All vocabularies have < 256 tokens, so token ids fit in uint8 on disk (cast to int64 for PyTorch).")
    w("")
    w("## Facts for the probe design")
    w("")
    w("| regime | distinct boards / all saved boards | max checkers on one point | max on a bar | pip diff (X - O) mean ± sd | pip diff range |")
    w("|---|---|---|---|---|---|")
    for r, m in results.items():
        n_b = sum(m["positions"].values())
        maxc = max(k for k in m["point_abs_counts"])
        pd = np.asarray(m["pipdiff"])
        w(f"| {r} | {len(m['positions']):,} / {n_b:,} ({100 * len(m['positions']) / n_b:.1f}%) | {maxc} | "
          f"{m['bar_max']} | {pd.mean():.1f} ± {pd.std():.1f} | {pd.min()} to {pd.max()} |")
    w("")
    w("Distribution of checkers on a single point (all 24 points x all saved boards), "
      "which is what a per-point probe has to classify:")
    w("")
    w("| regime | " + " | ".join(str(k) for k in range(0, 9)) + " | 9+ |")
    w("|---|" + "---|" * 10)
    for r, m in results.items():
        tot = sum(m["point_abs_counts"].values())
        cells = [f"{100 * m['point_abs_counts'][k] / tot:.2f}%" for k in range(0, 9)]
        nine = sum(v for k, v in m["point_abs_counts"].items() if k >= 9)
        w(f"| {r} | " + " | ".join(cells) + f" | {100 * nine / tot:.3f}% |")
    w("")
    w("### Same position in different games (game-level splits still share common positions)")
    w("")
    w("| regime | distinct test-split boards also seen in train | same, counting only boards from turn 5 on |")
    w("|---|---|---|")
    for r, m in results.items():
        test, train = m["split_positions"]["test"], m["split_positions"]["train"]
        late = m["split_positions_late"]["test"]
        shared, shared_late = test & train, late & train
        w(f"| {r} | {len(shared):,} of {len(test):,} ({100 * len(shared) / max(1, len(test)):.1f}%) | "
          f"{len(shared_late):,} of {len(late):,} ({100 * len(shared_late) / max(1, len(late)):.1f}%) |")
    w("")
    w("Game-level splitting guarantees no *game* is in two splits, but identical *positions* "
      "(mostly early-game ones) can still occur in both. Consider reporting probe accuracy with and "
      "without positions that also appear in training.")
    w("")
    w("## Winners")
    w("")
    w("| regime | X wins | O wins | no result (turn cap) | first mover wins |")
    w("|---|---|---|---|---|")
    for r, m in results.items():
        n = len(m["turns"])
        w(f"| {r} | {100 * m['winners']['x'] / n:.1f}% | {100 * m['winners']['o'] / n:.1f}% | "
          f"{m['winners'][None]} | {100 * m['first_player_wins'] / n:.1f}% |")
    w("")
    w("## Order of hops inside a turn")
    w("")
    w("Hops are stored in the order they were played. Random/heuristic plays use OpenSpiel's smallest "
      "action id among equivalent ones; gnubg plays use gnubg's own order. If the regimes differ here, "
      "the model has to learn a different *ordering convention* per regime.")
    w("")
    w("| regime | turns with 2+ hops | hops written highest from-point first |")
    w("|---|---|---|")
    for r, m in results.items():
        w(f"| {r} | {m['order_turns']:,} | {100 * m['order_desc'] / m['order_turns']:.1f}% |")
    w("")
    if dup:
        w("## OpenSpiel duplicate action ids")
        w("")
        w("Several action ids can give the same resulting position (e.g. `13/8 6/5` vs `6/5 13/8`). "
          "The random regime samples uniformly over *distinct resulting positions* (`RandomPlayer(mode='play')`).")
        w("")
        w("| regime | decision nodes checked | mean legal action ids | mean distinct plays | nodes with duplicates |")
        w("|---|---|---|---|---|")
        for r, d in dup.items():
            w(f"| {r} | {d['decision_nodes']:,} | {d['mean_legal_action_ids']:.1f} | {d['mean_distinct_plays']:.1f} | "
              f"{100 * d['share_nodes_with_duplicates']:.1f}% |")
        w("")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--bench-games", type=int, default=200)
    ap.add_argument("--n", type=int, default=5000, help="pilot size (dataset name suffix)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    results = {}
    for r in REGIMES:
        p = DATA / f"{r}_s{a.seed}_n{a.n}"
        if p.exists():
            print("measuring", p.name, flush=True)
            results[r] = measure_dataset(p)
    dup = {r: duplicate_action_stats(DATA / f"{r}_s{a.seed}_n{a.n}") for r in results}
    bench = {} if a.no_bench else benchmark(a.bench_games)
    write_report(results, bench, dup, REPO / "docs" / "pilot_report.md")

    def jsonable(m):
        skip = ("positions", "split_positions", "split_positions_late", "tokens_used", "pipdiff")
        out = {k: v for k, v in m.items() if k not in skip}
        out["turns"] = stats(m["turns"])
        out["hops"] = stats(m["hops"])
        out["tokens"] = {n: stats(v) for n, v in m["tokens"].items()}
        out["loss_tokens"] = {n: stats(v) for n, v in m["loss_tokens"].items()}
        out["events_turns"] = dict(m["events_turns"])
        out["events_games"] = dict(m["events_games"])
        out["winners"] = {str(k): v for k, v in m["winners"].items()}
        out["point_abs_counts"] = {str(k): v for k, v in sorted(m["point_abs_counts"].items())}
        out["distinct_boards"] = len(m["positions"])
        return out
    metrics = {"datasets": {r: jsonable(m) for r, m in results.items()}, "benchmark": bench,
               "duplicate_actions": dup}
    (REPO / "docs" / "pilot_metrics.json").write_text(json.dumps(metrics, indent=1, default=str) + "\n")
    print("wrote docs/pilot_report.md and docs/pilot_metrics.json")


if __name__ == "__main__":
    random.seed(0)
    main()
