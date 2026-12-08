# Cosmos3-Nano Trainium2 Architecture

Serving `Cosmos3OmniTransformer` (16B mixture-of-transformers: a Qwen3 und tower for text plus a gen tower for
vision / sound / action latents, 36 layers each) on one trn2.3xlarge chip at TP=4. The README has the design
rationale, baselines, speed-of-light analysis and accuracy; this file is the map.

## Package layout

```text
merlin/serving/cosmos3_nano/
├── model/
│   ├── config.py      # Cosmos3Config (from transformer/config.json; tiny() for CPU tests)
│   ├── core.py        # pure-tensor layer math: PathW, rmsnorm, interleaved 3D mRoPE, und_layer, gen_layer
│   ├── weights.py     # safetensors / state-dict Source, per-layer TP shard loader, Heads
│   ├── packing.py     # patchify / unpatchify, timestep scatter, sound / action packing, DomainAwareLinear
│   └── reference.py   # RefBackbone + Cosmos3Omni (diffusers-compatible forward, und K/V cache, greedy AR)
├── engine/pipeline.py # TransformerShim: Cosmos3Omni in the stock diffusers pipeline's transformer slot
├── neuron/
│   ├── launch.py      # SPMD launcher: one process per LNC=2 core, gloo world + replica mesh
│   ├── engine.py      # graph bodies (und / gen / dec / dec_group / kv_write / head) and TPEngine
│   ├── driver.py      # rank-0 Driver (broadcast calls to followers), DeviceBackbone
│   ├── device_parity.py, generate.py, microbench.py, smoke.py   # device entry points
├── bench/             # fixture capture, CPU parity, results/cosmos3_nano_trn2.json (Scorecard)
├── tests/             # Tier-1 CPU tests (tiny configs; diffusers parity when diffusers is installed)
└── docs/
```

## Request flow (Generator)

```text
diffusers Cosmos3OmniPipeline (rank 0: tokenizer, UniPC, Wan2.2 VAE, audio decoder; unmodified)
  └─ TransformerShim.forward  ->  Cosmos3Omni (host: embed, patchify, proj_in, timestep embed, packing)
       ├─ und K/V cache hit?  no -> DeviceBackbone.und: 36 x und graph, K/V kept on device (LRU, KV_SLOTS)
       └─ DeviceBackbone.gen: 36 x gen graph over [cached und K/V ; gen tokens]
            └─ host: norm_moe_gen, proj_out / audio / action heads, unpatchify
```

Ranks 1..3 run `Driver.follow`: they receive each call's hidden states and mRoPE tables by broadcast and launch
the same graph sequence, so in-graph FP32 all-reduces line up across ranks.

## Request flow (Reasoner)

`DeviceBackbone.greedy`: one `und` prefill per layer (writes the KV cache), then per token `DEC_GROUP=12` layers
per decode graph (3 launches per token) and one `head` graph (vocab-sharded lm_head + all-gather).

## Graph shapes

One compiled graph per (kind, static shape), reused for every layer with that layer's weights. Und lengths
bucket to 128..2048 (`UND_BUCKETS`); gen lengths to 128..2048, then multiples of 256 up to 16384; decode context
to 512..4096 (`CTX_BUCKETS`). Launches are throttled by waiting on the output from `LAG=4` launches back.
