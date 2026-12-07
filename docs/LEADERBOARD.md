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
| `serving/haru_4b` | `duplex-c1-1core-4k` | step_p50_ms | **38.1** | pass | `trn2-nki-full-c1` | 2026-12-07 | `feat/haru-4b-trn2` | C=1 full-duplex with NKI GDN + NKI GQA + NKI Codec (LM 28.99ms + enc 4.51ms + dec 4.63ms; 3.50x faster than 133.3ms budget; h_cos 0.9997-1.0000) |
| `serving/haru_4b` | `duplex-max-hbm-4core-4k` | max_sessions_before_oom | **256.0** | pass | `trn2-nki-full-dp4-oom` | 2026-12-07 | `feat/haru-4b-trn2` | DP4 combined max C=256 (64/core @ 166.2ms, 1544.9 fps, 1.73x faster vs OptCodec, OOM @ 288); DP4 LM-only max C=320 (80/core @ 128.9ms REAL-TIME, KV OOM @ 352) |
| `serving/haru_4b` | `duplex-realtime-4core-4k` | realtime_sessions | **192.0** | pass | `trn2-nki-full-dp4-c192` | 2026-12-07 | `feat/haru-4b-trn2` | NKI GDN + NKI GQA + NKI Codec: DP4 combined C=192 (4x48) RT @ 130.3ms (1476.4 fps, zero pipeline latency, 6x baseline DP4); Pipe 3xLM+1xCodec C=192 RT @ 128.3ms (1496.7 fps); DP4 LM-only C=320 RT @ 128.9ms (2542.7 fps) |
