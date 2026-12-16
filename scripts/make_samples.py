# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-11-16, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Copy a few pilot games into samples/ (which IS committed, unlike data/).

    uv run python scripts/make_samples.py

For each regime: the first 3 games as pretty JSON, plus each game written in
every candidate tokenisation (one turn per line) so you can read them.
"""

import json
from pathlib import Path

from bgpt.generate import load_games
from bgpt.tokenizers import SCHEMES, get_tokenizer

REPO = Path(__file__).resolve().parent.parent
N = 3


def pretty(games):
    """JSON with one turn per line (readable, but much smaller than indent=1)."""
    parts = []
    for g in games:
        head = {k: v for k, v in g.items() if k != "turns"}
        turns = ",\n    ".join(json.dumps(t, separators=(",", ":")) for t in g["turns"])
        parts.append("  " + json.dumps(head)[:-1] + ',\n   "turns": [\n    ' + turns + "\n  ]}")
    return "[\n" + ",\n".join(parts) + "\n]\n"


def main():
    out = REPO / "samples"
    out.mkdir(exist_ok=True)
    for regime in ("random", "heuristic", "gnubg"):
        path = REPO / "data" / f"{regime}_s0_n5000"
        if not path.exists():
            continue
        games = []
        for g in load_games(path):
            games.append(g)
            if len(games) == N:
                break
        (out / f"{regime}_games.json").write_text(pretty(games))
        lines = []
        for g in games:
            lines.append(f"# {g['game_id']}  winner={g['winner']}  turns={len(g['turns'])}")
            for name in SCHEMES:
                toks = get_tokenizer(name).encode(g)
                lines.append(f"## scheme={name}  ({len(toks)} tokens)")
                # one turn per line for readability: break after every 'eot'
                cur = []
                for t in toks:
                    cur.append(t)
                    if t in ("eot", "<bos>"):
                        lines.append(" ".join(cur))
                        cur = []
                lines.append(" ".join(cur))
            lines.append("")
        (out / f"{regime}_tokens.txt").write_text("\n".join(lines) + "\n")
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
