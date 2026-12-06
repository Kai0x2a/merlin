"""Pure-Python tests for `merlin.bench.scorecard`."""

from __future__ import annotations

import json
from pathlib import Path

from merlin.bench import Scorecard, load_scorecards, render_markdown_table


def test_scorecard_roundtrip_and_render(tmp_path: Path):
    res_dir = tmp_path / "merlin" / "serving" / "ergo" / "bench" / "results"
    res_dir.mkdir(parents=True)
    card = Scorecard(
        project="serving/ergo",
        workload="agentx-uc-c32",
        hardware="trn2.48xlarge",
        date="2026-12-06",
        commit="7334d4f",
        run_id="j490",
        primary_metric="tok/s/chip",
        primary_value=489.9,
        notes="FP8 KV + host gap fix",
    )
    (res_dir / "c32.json").write_text(json.dumps(card.to_dict()), encoding="utf-8")
    loaded = load_scorecards(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].primary_value == 489.9
    md = render_markdown_table(loaded)
    assert "`serving/ergo`" in md
    assert "**489.9**" in md
