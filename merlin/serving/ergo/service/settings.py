"""Service profiles (pure Python: importing this never imports torch or the Neuron runtime).

A profile fixes everything the service decides: the engine (`runner`: "stub" on CPU, "neuron" on device), the
parallel layout (`ergo.neuron.engine.layout` preset or JSON), KV pool sizes, the scheduler policy and the API defaults.
The C32 / C1 values are placeholders until the simulator workstream picks the layout and pool sizes (docs/DESIGN.md).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace

from merlin.serving.ergo.config import EOS_IDS

MODEL_ID = "Amazon-FMR/Ergo"
MAX_CONTEXT = 1048576  # max_position_embeddings


@dataclass(frozen=True)
class Profile:
    name: str
    runner: str = "stub"  # "stub" | "ref" (CPU engine loop, $ERGO_REF_MODEL_DIR) | "neuron"
    layout: str = "stub4"  # ergo.neuron.engine.layout preset name or JSON path
    max_context: int = 262144  # prompt + output cap served (<= MAX_CONTEXT)
    # KV pools, per attention-DP group (pages of 128 tokens); the runner may report smaller real capacities
    global_pages: int = 4096
    local_pages: int = 1024
    host_pages: int = 0  # host tier budget in pages (0 = off)
    max_seqs: int = 16  # live sequences per DP group
    # scheduler
    prefill_chunk: int = 2048  # prefill tokens per DP group per step
    max_decode_rows: int = 16  # decode rows per DP group per step
    mixed: bool = False  # prefill rows and decode rows in one step (else alternate, decode first)
    prefill_every: int = 1  # decode steps between prefill steps while both are pending (alternating policy)
    decode_target_ms: float = 0.0  # > 0: raise prefill_every from measured step times so a decoding request's time
    #                                per token stays within this (decode priority for agentic sessions); 0 = off
    prefix_cache: bool = True
    sticky_tokens: int = 4096  # a hit at least this long waits for its group instead of a miss elsewhere
    sp_prefill: bool = False  # a lone prefilling request is split sequence-parallel over every DP group (each
    #                           group takes up to prefill_chunk of it per step; Neuron engine with attn_dp > 1)
    admit_skip_s: float = 0.0  # > 0: a request that does not fit (KV) no longer blocks the ones behind it until it
    #                            has waited this long (then FIFO again: its pages are reserved as they free); 0 = FIFO
    host_write_through: bool = False  # copy a prompt's pages to the host tier when they are cached (prefill end):
    #                                   evicting them later is a drop, not a device-to-host copy at the next admission
    host_evict: str = "lru"  # host tier full: "lru" | "mru" (drop the most recently spilled first: cyclic sessions)
    dev_evict: str = "lru"  # device pool empty: "lru" | "mru" (evict the most recently used cached pages first)
    evict_batch: int = 1  # global pages freed per eviction pass when the pool runs dry (> 1: fewer passes)
    admit_dedup: bool = False  # a request whose prompt starts with the whole prompt of one still prefilling waits for
    #                            it and reuses its pages instead of prefilling the same tokens alongside
    admit_age_s: float = 0.0  # > 0: requests waiting at least this long are admitted first, oldest first (bounds
    #                           starvation under admit_hit_first / admit_skip_s)
    prefill_seqs_per_group: int = 0  # > 0: at most this many requests' prefill pieces per DP group per step (C32 1:
    #                                  two pieces in a group ran B2 prefill graphs compiled on demand, 8-21 s each, j458)
    preempt_oop: bool = True  # an allocation failing for an admitted request preempts + requeues (scheduler.schedule)
    kv_pin_slot0: bool = False  # diagnosis: never allocate pool slot 0 (global keys, local pages; scheduler._pin_slot0)
    admit_age_hits: bool = True  # with admit_hit_first: the aged set keeps hit-first order (aged cache hits, then aged
    #                              cold requests oldest first); False = aged set purely oldest first (j397: FIFO warm-up)
    admit_hit_first: bool = False  # waiting requests with a cached prefix (device / host tier) are admitted first,
    #                                deepest first (before cold prompts evict what they would reuse)
    sp_resume_min: int = 0  # > 0: with sp_prefill, a prefix-hit follow-up with at least this many uncached tokens
    #                         also prefills sequence-parallel (helper groups get the owner's window by an "lsync" op)
    sp_oldest: bool = False  # with sp_prefill: the OLDEST prefilling request goes sequence-parallel even when others
    #                          prefill too (they wait for it): under KV pressure (C32: a few 100k-token prompts
    #                          resident, one per group) per-group prefill leaves groups idle (j372: 1-2 of 4 busy)
    dspark_batch: int = 0  # > 0 (with dspark_n): batched verify for concurrent requests (ergo/service/spec_batch.py)
    dspark_max_track: int = 32  # tracked requests at most (one drafter ring each)
    dspark_batch_rows: int = 32  # rows per DP group in a batched verify step (0 = max_decode_rows); 32 = every
    #   decoding sequence verifies at n = 3 with 8 per group (dspark's sim v10.7 on j415's step curve: verifying only in
    #   rows free under 8 is no better than plain decode; all-verify +37-65 % closed loop, ITL ~145 ms)
    dspark_n: int = 0  # DSPARK drafts per verify step for a lone decoding request (ergo/dspark, docs/perf/dspark.md;
    #                    0 = off; needs CP over the DP groups and the engine option dspark=N)
    # API
    greedy_default: bool = True  # a request without temperature is served greedy (the AgentX harness sends none)
    reasoning_parser: bool = True  # split <ctrl1>reasoning<ctrl2> into delta.reasoning_content
    tool_parser: bool = True  # <ctrl3>{json}<ctrl4> -> tool_calls
    eos_ids: tuple = EOS_IDS
    bench_concurrency: int = 1  # /config bench_concurrency (env ERGO_BENCH_CONCURRENCY overrides)
    engine_options: str = ""  # "key=value;..." applied to the engine at start-up (e.g. "block=16;moe_impl=nki": a
    #                           full-model nki MoE must be chosen at start-up, both expert copies do not fit)
    env: str = ""  # "K=V;..." environment defaults for the workers (set if absent: e.g. the MoE knobs read at import)
    dspark_batch_env: str = ""  # "K=V;..." over `env` when dspark_batch > 0 (and dspark_n > 0): the batched verify
    #                             step's row buckets per DP group
    dspark_batch_global_pages: int = 0  # > 0: global_pages when dspark_batch > 0 (the drafter's rings / graphs need the
    #                                     HBM: j491 OOMed in an nki2 prefill transient at 22.79 GiB after warm-up)

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, Profile] = {
    # CPU tests: the stub runner, 2 DP groups, small pools so eviction / host tier paths run
    "STUB": Profile("STUB", runner="stub", layout="stub4", max_context=1048576, global_pages=16384, local_pages=512,
                    host_pages=0, max_seqs=8, prefill_chunk=4096, max_decode_rows=8),
    "STUB_SMALL": Profile("STUB_SMALL", runner="stub", layout="stub4", max_context=16384, global_pages=96,
                          local_pages=96, host_pages=256, max_seqs=4, prefill_chunk=512, max_decode_rows=4),
    # the CPU engine loop (RefOps) on a tiny synthetic checkpoint ($ERGO_REF_MODEL_DIR)
    "REF_TINY": Profile("REF_TINY", runner="ref", layout="stub4", max_context=8192, global_pages=256, local_pages=128,
                        max_seqs=4, prefill_chunk=512, max_decode_rows=4, reasoning_parser=False),
    # device bring-up through the service: truncated synthetic engine ($ERGO_WEIGHTS=synth:<layers>:<seed>)
    "BRINGUP4": Profile("BRINGUP4", runner="neuron", layout="bringup4", max_context=8192, global_pages=64,
                        local_pages=64, max_seqs=4, prefill_chunk=1024, max_decode_rows=8, reasoning_parser=False),
    # device profiles: placeholders until the simulator chooses (layout / pools / chunk)
    # seed engine (v1lite: no CP yet, so one DP group's pool bounds a request: 2048 pages = 262k tokens; longer
    # prompts get HTTP 400 until CP lands); host tier 4096 pages per group (1 MiB per page per rank: 256 GiB of host
    # DRAM over the node); prefill chunk 1024 (torch MoE region over 4 x 1024 rows)
    # C32 / C1 (engine2, 2026-12-03): global layers CP4 over the 4 DP groups (v1cp-c32): global_pages is per rank =
    # per stripe (+1 scratch page), so one request can hold 4 x 2049 pages = 1,049,088 tokens >= max_context
    # (prompt + output; AgentX goes to ~990k). HBM: j159 1536 / 128 pages -> 21.6-22.0 GiB per core; 2050 / 128 adds
    # ~0.5 GiB of global KV (j157's 23.75 GiB at 2048 / 256 was a per-bucket prefill graph's DMA rings, now bounded)
    # C32 = FP8 global KV (2026-12-06, lead): v1cpsg8-c32 at 3900 pages per rank (gated split at 262144, 3131
    # replicated + 768 split pages, ~2.39M tokens node-wide) + a 24576-page host tier per group (the host bytes of
    # BF16's 12288) + the capacity scheduler knobs of j412 (sp_oldest, admit_skip_s 600, admit_hit_first, admit_dedup,
    # decode_target_ms 600, sp_resume_min 6144; admit_age_s off: the clocked replay's best). j459 (main 3e1acea + the
    # moe fr fix 22d8418): fr A 0 / B 3 / C 19, v900k_needle + m64k_t1 pass, prefix same_text false at 14 (FP8
    # numerics), HBM 21.84 GiB, AgentX C32 VALID 361.4 tok/s/chip (BF16 j382: 256.4), cache read 87 %, ITL p50 508 ms
    "C32": Profile("C32", runner="neuron", layout="v1cpsg8-c32", bench_concurrency=32, max_context=1048576,
                   global_pages=3900, local_pages=128, host_pages=24576, max_seqs=8, prefill_chunk=1024,
                   max_decode_rows=8, sp_prefill=True, prefill_seqs_per_group=1,
                   sp_oldest=True, admit_skip_s=600.0, admit_hit_first=True, admit_dedup=True, decode_target_ms=600.0,
                   sp_resume_min=6144,
                   # block=1: decode block regions corrupt rows after the first in a DP group (engine2 j261 / j298,
                   # open); per-layer decode is correct with up to 8 rows per group
                   # NKI decode MoE + per-layer nki2 prefill (j261 block=1: batched fr tier A 0 with moe_decode=nki;
                   # j288: nki2 per-layer prefill passed C1's full fr gate; j296: 3.6k tok/s SP)
                   engine_options="pack_idx=0;ship_cache=0;reuse_aout=0;block=1;cp_fixed_pages=2048;moe_decode=nki;"
                                  "moe_prefill=nki2;block_prefill=1",
                   # layout v1cpsg-c32 (j372): the gated KV split (a sequence's first 256k tokens replicated in the pair,
                   # the tail split): 1281 replicated + 768 split pages per rank = 1.44M tokens of global KV node-wide
                   # (v1cp-c32: 1.05M); batched fr A 0 / B 3 / C 17, prefix same_text, v900k_needle + m64k_t1 pass,
                   # HBM 22.06 GiB, decode B8 x 4 166.6 / 167.2 ms at 8k / 128k (v1cp-c32 169.2 / 163.6)
                   # j338 (engine2): batched fr gate A 0 / B 1 / C 13 (76 steps at 2 rows per group, block=1) with bf16
                   # nki2 planes (ERGO_MOE_PLANES_BF16=1, explicit: moe's default stays fp32) + moe's defaults:
                   # deterministic nki2 prefill (PREFILL_DET=1, batch-independent) and the wide decode epilogue
                   # (WIDE_FIN=1, NaN fixed j319). ERGO_DECODE_ROWS=8,...: no 1-row decode bucket (j314; ~6 ms per step
                   # at block=1); ERGO_MOE_SCRATCH_OUT=0 (moe's default, kept explicit)
                   env="ERGO_MOE_ONE_COPY=1;ERGO_MOE_PLANES_BF16=1;ERGO_MOE_RED_BF16=1;ERGO_MOE_SCRATCH_OUT=0;"
                       "ERGO_DECODE_ROWS=8,64,256,1024",  # j299: fr A 0 B 2; j338: batched fr A 0 / B 1 / C 13
                   # batched DSPARK verify (dspark_batch, off by default): ~14 verify rows per group padded to 64 ran
                   # the dense MoE past moe_dec_kl's 16-row cutoff and 64-row CP attention (j399: B16 539 ms vs B8
                   # 172 ms). 16 / 32 row buckets for MoE and attention together (attention follows DECODE_ROWS when
                   # ERGO_DECODE_ATTN_ROWS is unset; attn / moe / engine2 / dspark: one change; dspark's warm cases
                   # add the 16 / 32 verify blocks); out of the plain profile until engine2's A/B and dspark's j415
                   # moe j417: one-pass decode MoE at R 16 / 32 (0.78 / 1.09 ms per layer vs nki2 1.11 / 1.32); R 64 nki2
                   # dspark j438 (4 layers): attn's shared KV read for verify blocks (S = dspark_n + 1 rows per gather,
                   # loop rows; ERGO_CP_SHARED_LOOP unset) token-exact vs plain greedy
                   dspark_batch_env="ERGO_DECODE_ROWS=8,16,32,64,256,1024;ERGO_MOE_DECODE_1PASS=1;"
                                    "ERGO_MOE_DECODE_MAX_ROWS=32;ERGO_CP_SHARED_S=4",
                   # batched DSPARK on FP8 (j491): 22.79 GiB after warm-up at 3900 pages and an HBM OOM in a 131k nki2
                   # prefill transient; 3600 pages give ~0.6 GiB back (the clocked replay: capacity not binding)
                   dspark_batch_global_pages=3600),
    "C1": Profile("C1", runner="neuron", layout="v1cp-c32", bench_concurrency=1, max_context=1048576,
                  global_pages=2050, local_pages=64, host_pages=4096, max_seqs=2, prefill_chunk=1024,
                  max_decode_rows=1, sp_prefill=True, dspark_n=3,
                  # j279 / j288: tier A clean, full fr gate B 2/116; j322 (engine2 / attn): full fr gate A 0 / B 2 /
                  # C 16, B1 decode p50 47.0 / p90 49.0 ms with local_attn=fused (attn: one KV head per rank, head_dim
                  # 128; -3.2 to -3.9 ms per step), the MoE at 1 row per group (ERGO_DECODE_ROWS=1,...) and attention
                  # launches at 8 rows (ERGO_DECODE_ATTN_ROWS=8,...), ERGO_GATE_PRE=1 (-1.2 ms).
                  # ERGO_PIPELINE=1 (step pipelining, worker StepLoop + device token feed): j326 full fr gate A 0 /
                  # B 4, B1 decode p50 40.0 / p90 41.0 ms (49 unpipelined, same commit).
                  # j333: full fr gate 3/3 (A 0; B 2 / 2 / 3), prefix same_text true, with bf16 nki2 planes
                  # (ERGO_MOE_PLANES_BF16=1) + moe's defaults: deterministic nki2 prefill (ERGO_MOE_PREFILL_DET=1,
                  # batch-independent) and the wide decode epilogue (ERGO_MOE_WIDE_FIN=1, NaN fixed j319).
                  # j352: DSPARK speculative decoding dspark_n=3 (drafter window 4096; weights at the default
                  # /scratch/models/ergo/dspark, $ERGO_DSPARK_DIR overrides) + ERGO_MOE_CTILE=2 (TensorE column tiling,
                  # j350: -2 ms pipelined; explicit until moe's default flips): official concurrent fr x2 A 0 / B 4,
                  # A 0 / B 1, tf A 0 / B 5. ERGO_DSPARK_WINDOW=32768: the trained drafter window (j356: C1 records fr
                  # A 0 / B 4 as at 4096, +0-0.2 ms per verify step, HBM about the same); explicit, as gated.
                  # ERGO_DSPARK_AHEAD=1: pipelined DSPARK verify (the next verify step launched before this one's
                  # tokens / accept count are read back; j358: verify step 53 ms p50 vs 59-60 serial, 3.16 tokens per
                  # verify step; j363 AHEAD gate: fr x2 A 0 / B 3, A 0 / B 5, tf A 0 / B 5, agreement 0.992)
                  engine_options="pack_idx=0;ship_cache=0;reuse_aout=0;block=16;cp_fixed_pages=2048;moe_decode=nki;"
                                 "moe_prefill=nki2;block_prefill=1;local_attn=fused",
                  env="ERGO_MOE_ONE_COPY=1;ERGO_MOE_PLANES_BF16=1;ERGO_MOE_RED_BF16=1;ERGO_MOE_SCRATCH_OUT=0;"
                      "ERGO_DECODE_ROWS=1,8,64,256,1024;ERGO_DECODE_ATTN_ROWS=8,64,256,1024;"
                      "ERGO_GATE_PRE=1;ERGO_PIPELINE=1;ERGO_MOE_CTILE=2;ERGO_DSPARK_WINDOW=32768;"
                      "ERGO_DSPARK_AHEAD=1"),  # lone cold prefills up to ~770k
}


def get(name: str) -> Profile:
    """A profile by name; env ERGO_PROFILE_OVERRIDES="key=value,..." overrides fields (tests, experiments)."""
    p = PROFILES[name]
    over = os.environ.get("ERGO_PROFILE_OVERRIDES", "")
    if over:
        kw = {}
        for item in over.split(","):
            k, _, v = item.partition("=")
            cur = getattr(p, k)
            kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        p = replace(p, **kw)
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_batch_global_pages > 0:
        p = replace(p, global_pages=p.dspark_batch_global_pages)
    if p.dspark_batch > 0 and p.dspark_n > 0 and p.dspark_batch_env:  # batched DSPARK: its keys replace env's
        env = dict(i.split("=", 1) for i in filter(None, (p.env or "").split(";")))
        env.update(dict(i.split("=", 1) for i in filter(None, p.dspark_batch_env.split(";"))))
        p = replace(p, env=";".join(f"{k}={v}" for k, v in env.items()))
    return p
