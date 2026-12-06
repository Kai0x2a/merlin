"""CPU reference of the DSpark drafter for Ergo (Amazon-FMR/Ergo-dspark, rev dd6ea89; 3.24B params, bf16 weights).

Semantics follow vLLM's implementation (model_executor/models/qwen3_dflash.py + qwen3_dspark.py, v1/worker/gpu/
spec_decode/dspark/speculator.py + dflash/speculator.py, read 2026-12-04):

  context    for every position the target has run (accepted tokens, the anchor included once verified): the
             residual-stream outputs of target layers ``target_layer_ids`` = [1, 16, 31, 46, 61] (0-based layer
             index; vLLM captures them "after layer i", i.e. aux index i + 1), concatenated [5 x 8192] -> ``fc``
             (40960 -> 8192, no bias) -> RMSNorm ``hidden_norm`` -> per draft layer K = k_norm(k_proj(.)) with RoPE at
             the context position, V = v_proj(.)  (no input_layernorm on the context path).
  query      anchor-first block of N positions (N = num_speculative_tokens <= block_size 8): input ids
             [anchor, <mask>=4, ..., <mask>] at positions p .. p + N - 1 (p = the anchor's position = the bonus token
             the target just produced), embedded with the TARGET's embedding table; 5 Qwen3 decoder layers (pre-norm,
             q/k per-head RMSNorm, neox RoPE theta 1e6, GQA 64 q / 8 kv heads, SwiGLU 16384), attention over the
             context keys at positions < p (sliding window 32768) plus the block's own keys; final RMSNorm ``norm``
             -> TARGET lm_head -> base logits; position i predicts the token at p + i + 1.
  block mask vLLM resolves the attention of a draft layer whose layer_type is "sliding_attention" as CAUSAL when the
             config sets neither ``is_causal`` nor ``dflash_config.causal`` (Ergo-dspark: all 5 layers sliding) ->
             ``causal=True`` is the default here; ``causal=False`` gives DFlash's bidirectional block (paper).
  sequential Markov head: prev = anchor; for i in 0..N-1: logits_i = base_i + markov_w2 @ markov_w1[prev];
             draft_i = argmax(logits_i) (greedy drafting); prev = draft_i.
  confidence sigmoid(proj . [head_hidden_i ; markov_w1[prev_i]] + b) per position (acceptance estimate).

All math fp32 (weights bf16 -> fp32). Greedy only.
"""

from __future__ import annotations

import json
import os
import math
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_DRAFT_DIR = os.environ.get("ERGO_DSPARK_DIR", "/scratch/models/ergo/dspark")  # (jobs mount /scratch/models/ergo)


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def neox_cos_sin(pos: torch.Tensor, D: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3 / Llama RoPE tables [T, D] (rotate_half layout: frequency i on dims i and i + D/2)."""
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    ang = pos.double()[:, None] * inv.double()[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().float(), ang.sin().float()


def neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., T, h, D], cos / sin [T, D] broadcast over heads."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos.unsqueeze(-2) + rot * sin.unsqueeze(-2)


class DSparkDraft:
    def __init__(self, draft_dir=None, embed: torch.Tensor | None = None,
                 lm_head: torch.Tensor | None = None, causal: bool = True, markov: bool = True):
        """draft_dir: checkpoint directory or (config dict, weights dict). embed / lm_head: the TARGET's
        tok_embeddings [V, H] and output.weight [V, H] (any float dtype)."""
        if isinstance(draft_dir, tuple):  # (config dict, {name: tensor}): synthetic drafters (tests)
            self.cfg, W = draft_dir
        else:
            from safetensors.torch import load_file
            d = Path(draft_dir or DEFAULT_DRAFT_DIR)
            self.cfg = json.loads((d / "config.json").read_text())
            W = load_file(str(d / "model.safetensors"))
        c = self.cfg
        self.H, self.Hq, self.Hkv, self.D = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], \
            c["head_dim"]
        self.L = c["num_hidden_layers"]
        self.eps = c["rms_norm_eps"]
        self.theta = float(c.get("rope_theta") or c["rope_parameters"]["rope_theta"])
        self.window = c.get("sliding_window")
        self.block_size = c["block_size"]
        self.target_layer_ids = list(c["dflash_config"]["target_layer_ids"])
        self.mask_id = c["dflash_config"]["mask_token_id"]
        self.causal, self.use_markov = causal, markov
        self.topk = None  # approximate Markov head: per position only each vocab shard's top-k by base logit
        self.shards = 64  # (the engine's lm_tp) compete, as ONE all-gather of candidates would allow on device
        self.w = {k: v.float() for k, v in W.items()}
        self.embed, self.lm_head = embed, lm_head

    # ------------------------------------------------------------------ pieces
    def _proj_kv(self, j: int, h: torch.Tensor, pos: torch.Tensor):
        p = f"layers.{j}.self_attn."
        k = (h @ self.w[p + "k_proj.weight"].T).view(*h.shape[:-1], self.Hkv, self.D)
        v = (h @ self.w[p + "v_proj.weight"].T).view(*h.shape[:-1], self.Hkv, self.D)
        k = rms(k, self.w[p + "k_norm.weight"], self.eps)
        cos, sin = neox_cos_sin(pos, self.D, self.theta)
        return neox_rope(k, cos, sin), v

    def context(self, feats: torch.Tensor, pos: torch.Tensor) -> tuple[list, list]:
        """feats [T, 5, H] (target layers' outputs at positions pos [T]) -> per draft layer K, V [T, Hkv, D]."""
        T = feats.shape[0]
        c = feats.reshape(T, -1).float() @ self.w["fc.weight"].T
        c = rms(c, self.w["hidden_norm.weight"], self.eps)
        K, V = [], []
        for j in range(self.L):
            k, v = self._proj_kv(j, c, pos)
            K.append(k)
            V.append(v)
        return K, V

    def block(self, anchors: torch.Tensor, apos: torch.Tensor, K: list, V: list, cpos: torch.Tensor,
              N: int | None = None) -> torch.Tensor:
        """Head hidden states [A, N, H] of A draft blocks: anchor a (token anchors[a] at position apos[a]) sees the
        context entries with cpos < apos[a] (and inside the window) plus its block."""
        N = N or self.block_size
        A = anchors.shape[0]
        ids = torch.full((A, N), self.mask_id, dtype=torch.long)
        ids[:, 0] = anchors
        x = self.embed[ids].float()                                   # [A, N, H]
        qpos = apos[:, None] + torch.arange(N)[None, :]                # [A, N]
        cos, sin = neox_cos_sin(qpos.reshape(-1), self.D, self.theta)
        cos, sin = cos.view(A, N, self.D), sin.view(A, N, self.D)
        cmask = cpos[None, None, :] < apos[:, None, None]               # [A, 1, T] context strictly before the anchor
        if self.window:
            cmask = cmask & (cpos[None, None, :] > qpos[:, :, None] - self.window)
        cmask = cmask.expand(A, N, cpos.shape[0])
        bmask = torch.ones(N, N, dtype=torch.bool)
        if self.causal:
            bmask = torch.tril(bmask)
        mask = torch.cat([cmask, bmask[None].expand(A, N, N)], dim=-1)  # [A, N, T + N]
        g = self.Hq // self.Hkv
        scale = 1.0 / math.sqrt(self.D)
        for j in range(self.L):
            p = f"layers.{j}."
            h = rms(x, self.w[p + "input_layernorm.weight"], self.eps)
            q = (h @ self.w[p + "self_attn.q_proj.weight"].T).view(A, N, self.Hq, self.D)
            q = rms(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
            q = q * cos.unsqueeze(-2) + torch.cat([-q[..., self.D // 2:], q[..., :self.D // 2]], -1) * sin.unsqueeze(-2)
            kb = (h @ self.w[p + "self_attn.k_proj.weight"].T).view(A, N, self.Hkv, self.D)
            vb = (h @ self.w[p + "self_attn.v_proj.weight"].T).view(A, N, self.Hkv, self.D)
            kb = rms(kb, self.w[p + "self_attn.k_norm.weight"], self.eps)
            kb = kb * cos.unsqueeze(-2) + torch.cat([-kb[..., self.D // 2:], kb[..., :self.D // 2]], -1) * sin.unsqueeze(-2)
            qg = q.view(A, N, self.Hkv, g, self.D)
            sc = torch.einsum("ankgd,tkd->akgnt", qg, K[j])            # [A, Hkv, g, N, T]
            sb = torch.einsum("ankgd,amkd->akgnm", qg, kb)             # [A, Hkv, g, N, N]
            s = torch.cat([sc, sb], dim=-1) * scale
            s = s.masked_fill(~mask[:, None, None], float("-inf"))
            pr = torch.softmax(s, dim=-1)
            T = K[j].shape[0]
            o = torch.einsum("akgnt,tkd->ankgd", pr[..., :T], V[j]) + torch.einsum("akgnm,amkd->ankgd", pr[..., T:], vb)
            o = o.reshape(A, N, self.Hq * self.D) @ self.w[p + "self_attn.o_proj.weight"].T
            x = x + o
            h = rms(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
            m = F.silu(h @ self.w[p + "mlp.gate_proj.weight"].T) * (h @ self.w[p + "mlp.up_proj.weight"].T)
            x = x + m @ self.w[p + "mlp.down_proj.weight"].T
        return rms(x, self.w["norm.weight"], self.eps)

    def sample(self, hid: torch.Tensor, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Greedy sequential sampling: hid [A, N, H] -> drafts [A, N] (long), confidences [A, N], base top-1 [A, N]
        (the drafts without the Markov head)."""
        A, N, _ = hid.shape
        W = self.lm_head
        base = torch.cat([(hid[a0:a0 + 64].reshape(-1, self.H) @ W.T.float()).view(-1, N, W.shape[0])
                          for a0 in range(0, A, 64)])                # [A, N, V]
        w1, w2 = self.w["markov_head.markov_w1.weight"], self.w["markov_head.markov_w2.weight"]
        cw, cb = self.w["confidence_head.proj.weight"][0], self.w["confidence_head.proj.bias"][0]
        drafts = torch.empty(A, N, dtype=torch.long)
        conf = torch.empty(A, N)
        prev = anchors.clone()
        cand = None
        if self.topk:
            Vs = base.shape[-1] // self.shards
            idx = base.view(A, N, self.shards, Vs).topk(self.topk, dim=-1).indices + \
                (torch.arange(self.shards) * Vs).view(1, 1, -1, 1)
            cand = torch.full_like(base, float("-inf")).scatter_(-1, idx.reshape(A, N, -1), 0.0)
        for i in range(N):
            e = w1[prev]                                               # [A, r]
            lg = base[:, i] + (e @ w2.T if self.use_markov else 0.0)
            if cand is not None:
                lg = lg + cand[:, i]
            drafts[:, i] = lg.argmax(-1)
            conf[:, i] = torch.sigmoid(torch.cat([hid[:, i], e], -1) @ cw + cb)
            prev = drafts[:, i]
        return drafts, conf, base.argmax(-1)
