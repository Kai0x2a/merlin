# Collectives at world 64 (scaffold, j86)

Engine-path measurement: functional collectives traced into compiled regions (what `NeuronOps` uses), 64 ranks,
one process per core. Rows: `docs/perf/data/collectives_world64_j86.json` (the simulator ingests this). Small
sizes and the TP8 / TP16 / CP4 cells: see the attn agent's 65-op slopes in docs/INTERFACES.md "Rank maps for
collectives" (j75 / j81 / j85), which are more precise below 1 MiB.

| op | group | total bytes | region launch K=1 (ms) | per-op (us) | algbw (GB/s) |
|---|---|---|---|---|---|
| all_gather | world | 65,536 | 0.8019 | (27.2, noise) | - |
| all_gather | world | 262,144 | 0.8317 | (0.2, noise) | - |
| all_gather | world | 1,048,576 | 0.9946 | 38.9 | 26.99 |
| all_gather | world | 4,194,304 | 1.0284 | 35.1 | 119.6 |
| all_gather | world | 16,777,216 | 1.5979 | 51.0 | 328.87 |
| all_gather | world | 67,108,864 | 1.4565 | 355.4 | 188.84 |
| all_gather | world | 268,435,456 | 2.4018 | 833.4 | 322.11 |
| reduce_scatter | world | 65,536 | 1.0039 | (18.1, noise) | - |
| reduce_scatter | world | 262,144 | 1.4511 | (-43.8, noise) | - |
| reduce_scatter | world | 1,048,576 | 0.9634 | 76.7 | 13.68 |
| reduce_scatter | world | 4,194,304 | 1.011 | 108.0 | 38.82 |
| reduce_scatter | world | 16,777,216 | 1.3209 | 370.2 | 45.32 |
| reduce_scatter | world | 67,108,864 | 1.5443 | 529.0 | 126.86 |
| reduce_scatter | world | 268,435,456 | 3.3899 | 1516.6 | 176.99 |
| all_reduce | world | 65,536 | 1.0009 | (12.9, noise) | - |
| all_reduce | world | 262,144 | 1.2949 | (-16.2, noise) | - |
| all_reduce | world | 1,048,576 | 0.8971 | 87.0 | 12.06 |
| all_reduce | world | 4,194,304 | 1.1063 | 125.2 | 33.49 |
| all_reduce | world | 16,777,216 | 1.4566 | 363.4 | 46.16 |
| all_reduce | world | 67,108,864 | 2.5933 | 1235.0 | 54.34 |
| all_reduce | world | 268,435,456 | 5.729 | 3380.3 | 79.41 |
| all_to_all | world | 4,194,304 | 1.0537 | 36.8 | 114.02 |
| all_to_all | world | 67,108,864 | 0.932 | 62.4 | 1076.32 |
| all_to_all | world | 536,870,912 | 1.4522 | 396.9 | 1352.55 |
| all_to_all | world | 2,147,483,648 | 2.838 | 1573.2 | 1365.07 |
| all_gather | cp8 | 65,536 | 0.4375 | (8.8, noise) | - |
| all_gather | cp8 | 133,120 | 0.3341 | (39.3, noise) | - |
| all_gather | cp8 | 524,288 | 0.4873 | (13.3, noise) | - |

Reading:
- **Region launch floor ~0.8-1.0 ms** for any 64-rank collective region (K=1 column): keep collectives inside
  the compute regions, never as their own launches.
- **MoE all-gather dispatch** (world, bf16): 4 MiB total 35 us, 16 MiB 51 us, 64 MiB 355 us, 256 MiB (prefill
  16k rows x 16 KiB) **0.83 ms** (~320 GB/s).
- **MoE prefill combine, option A** (all-to-all, equal split): 1 MiB / rank 62 us, 8 MiB / rank 0.40 ms,
  32 MiB / rank (T = 16k) **1.57 ms** (~20 GB/s per rank, 1.37 TB/s aggregate) vs the dense reduce-scatter of
  256 MiB at 1.52 ms and all-reduce at 3.4 ms.
- reduce_scatter (world): 16 MiB 0.37 ms, 64 MiB 0.53 ms, 256 MiB 1.52 ms. all_reduce (world): 16 MiB 0.36 ms,
  64 MiB 1.24 ms, 256 MiB 3.38 ms.
- Chip-pair (cp8) all-gathers: small Q / partial gathers run (64 KiB result 9-40 us); the job then aborted on a
  1 MiB fp32 result on the same cells — consistent with the attn agent's finding that chip-pair all-gathers with
  larger results abort. Keep CP exchanges small (split them, or use all-to-all / all-reduce forms).
