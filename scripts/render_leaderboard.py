#!/usr/bin/env python3
"""Render `docs/LEADERBOARD.md` from all `merlin/*/*/bench/results/*.json` scorecards."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from merlin.bench import load_scorecards, render_markdown_table  # noqa: E402


def main() -> int:
    cards = load_scorecards(ROOT)
    out = ROOT / "docs" / "LEADERBOARD.md"
    body = [
        "# Merlin Benchmarks & Leaderboard",
        "",
        "Generated from `merlin/*/*/bench/results/*.json` via `python3 scripts/render_leaderboard.py`.",
        "Raw artifacts and traces stay out of git; only validated scorecards are checked in.",
        "",
    ]
    if cards:
        body.append(render_markdown_table(cards).rstrip())
    else:
        body.append("_No scorecards recorded yet._")
    body.append("")
    out.write_text("\n".join(body), encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)} ({len(cards)} scorecards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
