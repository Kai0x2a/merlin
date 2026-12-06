# Merlin Benchmarks & Leaderboard

Generated from `merlin/*/*/bench/results/*.json` via `python3 scripts/render_leaderboard.py`.
Raw artifacts and traces stay out of git; only validated scorecards are checked in.

| Project | Workload | Primary Metric | Value | Gate | Run | Date | Commit | Notes |
|---|---|---|---:|---|---|---|---|---|
| `serving/ergo` | `agentx-uc-c1` | p90_tok/s/user | **35.1** | pass (fr A0/B3) | `j462` | 2026-12-06 | `3e1acea` | C1 pipelined DSPARK (ERGO_DSPARK_AHEAD=1), 99.5% pipelined, 3.1 tok/verify |
| `serving/ergo` | `agentx-uc-c1` | p90_tok/s/user | **29.3** | pass | `j357` | 2026-12-05 | `ergo-j357` | C1 DSPARK S=4 serial verify, block=16, window=32k |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **489.9** | pass (fr A0/B2 + needles) | `j490` | 2026-12-06 | `25c7e6f` | Committed FP8 C32 profile + scheduler host-gap fix (6.7 ms gap) |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **361.4** | pass (fr A0/B3 + needles) | `j459` | 2026-12-06 | `3e1acea` | FP8 KV (3900 dev / 24576 host), sp_resume_min=6144, pre-fe31c67 |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **256.4** | pass (fr A0/B3) | `j382` | 2026-12-05 | `54384ac` | BF16 KV (2050 dev / 12288 host), block=1, pre-host-gap fix |
