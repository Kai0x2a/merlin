# Ergo — exact math spec (what `ergo/reference` implements)

Owner: reference agent. Sources (read as data, not executed): transformers `models/ergo/modular_ergo.py` +
generated `modeling_ergo.py` (main, fetched 2026-12-02), transformers `conversion_mapping.py` ("ergo" entry: checkpoint
name mapping), sglang-neuron branch `pr/ergo` (`sglang_neuron/models/ergo/{config,pack,pack_model,checkpoint}.py`,
the AWS Trainium3 implementation), checkpoint `config.json` / safetensors headers of Amazon-FMR/Ergo @ 746d7568.
vLLM / SGLang GPU model files were not found in their public repos (SGLang ships Ergo in the `lmsysorg/sglang:ergo`
image only). The CPU reference matches a literal transcription of transformers' forward on a random tiny model
(`ergo/reference/tests/test_tiny_model.py`).

Notation: `H` = 8192 hidden, `Hq` = 64 query heads, `Hkv` = 8 KV heads, `D` = 128 head dim, `E` = 256 experts,
`k` = 8 routes, `I` = 4096 expert width, `Fs` = 8192 shared width, `Fd` = 32768 dense width, `V` = 262144,
`eps` = 1e-12 everywhere. `RMSNorm_w(x) = x * rsqrt(mean(x^2) + eps) * w`, always computed in fp32.
`relu2(x) = relu(x)^2` (no gate projection anywhere: the MLPs are up -> relu2 -> down).

## Things that differ from a "standard" MoE transformer (read these first)

1. **Global layers are NoPE.** Layer `i` is global iff `(i + 1) % 4 == 0` -> **3, 7, 11, ..., 63** (16 layers): full
   causal attention and **no rotary embedding at all**. The other 48 layers are local: sliding window + RoPE.
2. **RoPE is interleaved** (GPT-J style pairs `(2j, 2j+1)`, not Llama's halves), theta 1e6, full head dim (no partial
   rotary), no scaling. Angles in fp64 (transformers does this to keep phase at 1M positions).
3. **QK-norm**: RMSNorm over the head dim (one `[D]` weight shared by all heads) on q and k, before RoPE.
4. **Sandwich norms + learned residual gates**: every block is `x <- a * Norm_post(block(Norm_pre(x))) + b * x` with
   per-channel `a = sigmoid(w)`, `b = sqrt(1 + a) * exp(-softplus(w)/2) = sqrt(1 - a^2)` (so `a^2 + b^2 = 1`).
   The residual stream is never a plain sum.
5. **Expert output RMSNorm per route, before the route weight**: each routed expert's output is RMS-normalized with
   that expert's own `[H]` weight, then multiplied by its route weight and summed. The shared expert's output is
   RMS-normalized too (its own weight) and added with weight 1.
6. **Router**: sigmoid scores; top-8 chosen by `score + router_bias` (DeepSeek aux-loss-free bias, selection only);
   weights = unbiased scores of the chosen experts, renormalized to sum 1, times `sqrt(8)`. No group-limited routing.
7. **Window semantics**: a local layer's query at position `p` attends keys `p-511 .. p` (512 keys incl. itself;
   transformers mask `kv_idx > q_idx - 512`). sglang-neuron calls this "window 511" (511 previous keys).
8. Attention scale `1/sqrt(128)` on every layer (`global_attention_scale` is null in this checkpoint; if set, global
   layers would multiply q and k each by `sqrt(global_attention_scale)` after norm).
9. Embedding table is fp32 and **not** scaled; LM head untied (bf16); no logit softcap; no attention sinks, no
   attention output gate, no biases anywhere.
10. Precision of the official implementation: residual stream, norms, gates, router (incl. its matmul), and LM-head
    accumulation in fp32; the attention / FFN branch in bf16 ("branch dtype" = bf16 weights); the LM head input is
    rounded to bf16. The reference keeps everything fp32 (option `act_bf16=True` mimics those bf16 rounding points).

## Forward

```
x = Emb[ids]                                        # fp32 [T, H]
for i in 0..63:
    # attention block
    h   = RMSNorm_{attention_norm}(x)
    qkv = h @ Wqkv^T                                # Wqkv [(64+8+8)*128, H]: rows = q heads | k heads | v heads
    q [T,64,128], k [T,8,128], v [T,8,128]
    q = RMSNorm_{q_norm}(q)  (over D, per head);  k = RMSNorm_{k_norm}(k)
    if i is local:  q, k = rope(q, pos), rope(k, pos)       # absolute positions
    o   = softmax(q k^T / sqrt(128) + mask_i) v     # GQA: q head h uses kv head h // 8
    a   = (o.reshape(T, 8192)) @ Wo^T
    a   = RMSNorm_{post_attention_norm}(a)
    x   = sig(g_attn) * a + sqrt(1 + sig(g_attn)) * exp(-softplus(g_attn)/2) * x
    # feed-forward block
    h   = RMSNorm_{ffn_norm}(x)
    f   = DenseMLP(h) if i == 0 else MoE_i(h)
    f   = RMSNorm_{post_ffn_norm}(f)
    x   = sig(g_ffn) * f + sqrt(1 + sig(g_ffn)) * exp(-softplus(g_ffn)/2) * x
logits = RMSNorm_{norm}(x) @ Wout^T                 # [T, 262144]
```

`mask_i`: causal for global layers; causal and `k_pos > q_pos - 512` for local layers.

RoPE (local layers): `inv_freq_j = 1 / 1e6^(2j/128)` (j = 0..63, fp32), `ang = pos * inv_freq` (fp64),
`cos/sin` repeated per pair; `rope(x)[2j] = x[2j] cos_j - x[2j+1] sin_j`, `rope(x)[2j+1] = x[2j+1] cos_j + x[2j] sin_j`.

DenseMLP (layer 0): `down(relu2(up(h)))`, `up [Fd, H]`, `down [H, Fd]` (nn.Linear layout), no norm inside.

MoE (layers 1..63):
```
s      = sigmoid(h @ G)                         # G = gate_kernel [H, E] (bf16 weights, fp32 math)
ids    = top8(s + router_bias)                  # bias [E] fp32, selection only
w      = s[ids] / (sum(s[ids]) + 1e-20) * sqrt(8)
routed = sum_r w_r * RMSNorm_{expert_output_norm[ids_r]}( relu2(h @ Up_e^T) @ Down_e^T )   # Up_e [I, H], Down_e [H, I]
shared = RMSNorm_{shared_expert_output_norm}( relu2(h @ Su) @ Sd )                          # Su [H, Fs], Sd [Fs, H]
MoE(h) = routed + shared
```

## Weights (checkpoint names -> roles)

| checkpoint tensor | dtype, shape | role |
|---|---|---|
| `tok_embeddings.weight` | f32 [V, H] | embedding |
| `norm.weight` | f32 [H] | final norm |
| `output.weight` | bf16 [V, H] | LM head (nn.Linear) |
| `layers.i.attention_norm.weight` / `post_attention_norm.weight` | f32 [H] | pre / post attention norms |
| `layers.i.ffn_norm.weight` / `post_ffn_norm.weight` | f32 [H] | pre / post FFN norms |
| `layers.i.post_attention_residual.scale` / `post_ffn_residual.scale` | f32 [H] | residual gate logits `w` |
| `layers.i.attention.wqkv.weight` | bf16 [10240, H] | fused QKV (q 0..8191, k 8192..9215, v 9216..10239) |
| `layers.i.attention.wo.weight` | bf16 [H, H] | output projection |
| `layers.i.attention.q_norm.weight` / `k_norm.weight` | f32 [D] | QK-norm |
| `layers.0.feed_forward.up.weight` / `down.weight` | bf16 [Fd, H] / [H, Fd] | dense MLP |
| `layers.i.feed_forward.gate_kernel` | bf16 [H, E] | router (x @ W; transformers transposes it) |
| `layers.i.feed_forward.router_bias` | f32 [E] | selection bias |
| `layers.i.feed_forward.shared_up_proj` / `shared_down_proj` | bf16 [H, Fs] / [Fs, H] | shared expert, **x @ W** layout (both 8192x8192: transposing is silent — transformers' conversion transposes them into nn.Linear) |
| `layers.i.feed_forward.shared_expert_output_norm.scale` | f32 [H] | shared output norm |
| `layers.i.feed_forward.expert_output_norm.scale` | f32 [E, H] | per-expert output norm |
| `layers.i.feed_forward.up_proj` (+`_scale`) | u8 [E, I, H/2] (+ u8 [E, I, H/32]) | MXFP4 routed up, output-major |
| `layers.i.feed_forward.down_proj` (+`_scale`) | u8 [E, H, I/2] (+ u8 [E, H, I/32]) | MXFP4 routed down, output-major |

MXFP4: per expert matrix `q4 [N, K/2]`: contraction element `2i` in the low nibble of byte `i`, `2i+1` in the high
nibble; nibble = E2M1 (bit 3 sign, bits 0-2 index {0, .5, 1, 1.5, 2, 3, 4, 6}); scale `[N, K/32]` UE8M0 (value
`2^(s-127)`) per 32 consecutive contraction elements. Dequantized `W [N, K]` is an nn.Linear weight (`y = x W^T`);
dequantization is exact in fp32 and bf16. Only routed experts are quantized; every other tensor is byte-identical
across the bf16 / mxfp8 / mxfp4 exports (sglang-neuron `pack_model.py`).

## Tokenizer and chat format

`tokenizer.json` (BPE + byte fallback, normalizer " " -> "▁", no pre-tokenizer), no BOS added. Control tokens:
`<pad>`0 `<eos>`1 `<bos>`2 `<unk>`3, `<ctrl0>`7 `<ctrl1>`8 `<ctrl2>`9 `<ctrl3>`10 `<ctrl4>`11 `<ctrl100>`248.
Generation stops on 1 or 248. Turn = `Label<ctrl0>body<ctrl100>`, turns joined by "\n"; labels System / User /
Assistant / CodeExecutor (tool results); a default system prompt is inserted when none is given; tools are appended to
the first system turn as a JSON block; assistant body = `<ctrl1>reasoning<ctrl2>content` + `<ctrl3>{json call}<ctrl4>`
per tool call. Generation prompt: `\nAssistant<ctrl0><ctrl1>` (+ `<ctrl2>` with `enable_thinking=False`).

## Numerical sensitivity (measured with the reference, 2026-12-03)

The model is well conditioned under fp32-level noise but **not** under bf16-level noise, because top-8 routing is
discontinuous and every routed expert's output is RMS-normalized to unit scale before weighting (a swapped expert
contributes a full-size different vector). Teacher-forced over the 5 short golden records (690 positions):

| perturbation | mean max-abs logit change / row | top-1 flips |
|---|---|---|
| embedding x (1 + 1e-7 N(0,1)) or 1e-5 | 1e-4 | 0 / 242 (reason_train) |
| embedding x (1 + 2^-9 N(0,1)) (bf16-sized, embedding only) | 3.3 | 5 / 242 |
| `act_bf16` (all transformers bf16 rounding points) | top-1 logit moves 1.3 mean, 3.4 p95 | tier A 4/628, B 5/43, C 4/19 |
| `act_bf16` with only q/k/v rounded, or only branch inputs rounded | ~1.15 mean | tier A 4-6/628 |
| FP8 E4M3 experts (stand-in, b128 or per-row pow2 scales), fp32 activations | 0.002 mean, 0.21 max | 0 / 690 |

Consequence: a perfect bf16 engine already disagrees with the fp32 oracle at ~0.6 % of tier-A (margin >= 1.5)
positions; over six bf16-rounding variants the largest flipped margin was 4.19 and no position with margin >= 5
flipped (flips per run: >=1.5: 3.7, >=2.5: 0.8, >=3: 0.3, >=5: 0). The FP8 expert conversion is negligible next to
that. Router logits should be computed in fp32 (as transformers does) to avoid adding flips.
