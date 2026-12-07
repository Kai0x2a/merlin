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
| `serving/haru_4b` | `duplex-c1-1core-4k` | step_p50_ms | **38.8** | pass | `trn2-c1` | 2026-12-07 | `feat/haru-4b-trn2` | C=1 full-duplex (LM 29.7ms + enc 4.6ms + dec 4.6ms; 3.43x faster than 133.3ms budget; 6/6 top-1 parity) |
| `serving/haru_4b` | `duplex-max-hbm-4core-4k` | max_sessions_before_oom | **256.0** | pass | `trn2-dp4-oom` | 2026-12-07 | `feat/haru-4b-trn2` | DP4 combined max C=256 (64/core, OOM @ 288); DP4 LM-only max C=320 (80/core, 96.9 GiB peak, KV OOM @ 352) |
| `serving/haru_4b` | `duplex-realtime-4core-4k` | realtime_sessions | **80.0** | pass | `trn2-pipe2x2-c80` | 2026-12-07 | `feat/haru-4b-trn2` | Pipelined 2x LM (B=40, 111.7ms) + 2x Codec (120.5ms) < 133.3ms budget (663.9 frames/s); DP4 combined C=32 @ 78.3ms |
