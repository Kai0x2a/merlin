"""An independent, deliberately literal fp32 transcription of transformers' ErgoForCausalLM forward (modular_ergo.py
at the commit recorded in docs/MODEL.md), reading the checkpoint tensor names directly. No KV cache, no batching, no
blocking: whole-sequence masks, repeat_kv, per-route expert loop. Used only to test ergo.reference.model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from merlin.serving.ergo.reference import mxfp4
from merlin.serving.ergo.reference.weights import Checkpoint


def _rms(x, w, eps):
    return F.rms_norm(x.float(), (x.shape[-1],), w.float() if w is not None else None, eps)


def _rotate_half(x):  # transformers' ergo rotate_half (interleaved)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


class Naive:
    def __init__(self, model_dir, cfg):
        self.c = cfg
        self.ck = Checkpoint(model_dir)

    def g(self, n):
        return self.ck.get(n).float()

    @torch.no_grad()
    def logits(self, ids):
        c = self.c
        ids = torch.as_tensor(ids)
        T = ids.numel()
        x = self.g("tok_embeddings.weight")[ids]
        pos = torch.arange(T)
        inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float) / c.head_dim))
        freqs = pos[:, None].double() * inv_freq.double()
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        cos, sin = emb.cos().float(), emb.sin().float()
        causal = pos[None, :] <= pos[:, None]
        sliding = causal & (pos[None, :] > pos[:, None] - c.local_attention_window)
        for i in range(c.num_hidden_layers):
            p = f"layers.{i}."
            glob = (i + 1) % c.global_attention_every_n_layers == 0
            # attention
            res = x
            h = _rms(x, self.g(p + "attention_norm.weight"), c.rms_norm_eps)
            qkv = (h @ self.g(p + "attention.wqkv.weight").T).view(T, -1, c.head_dim)
            q, k, v = qkv.split((c.num_attention_heads, c.num_key_value_heads, c.num_key_value_heads), dim=-2)
            q = _rms(q, self.g(p + "attention.q_norm.weight"), c.rms_norm_eps).transpose(0, 1)
            k = _rms(k, self.g(p + "attention.k_norm.weight"), c.rms_norm_eps).transpose(0, 1)
            v = v.transpose(0, 1)
            if not glob:
                q = q * cos[None] + _rotate_half(q) * sin[None]
                k = k * cos[None] + _rotate_half(k) * sin[None]
            n_rep = c.num_attention_heads // c.num_key_value_heads
            k = k.repeat_interleave(n_rep, dim=0)
            v = v.repeat_interleave(n_rep, dim=0)
            s = (q @ k.transpose(1, 2)) * c.head_dim ** -0.5
            m = causal if glob else sliding
            s = s + torch.where(m, 0.0, float("-inf"))[None]
            a = (torch.softmax(s, -1) @ v).transpose(0, 1).reshape(T, -1)
            a = a @ self.g(p + "attention.wo.weight").T
            a = _rms(a, self.g(p + "post_attention_norm.weight"), c.rms_norm_eps)
            gw = self.g(p + "post_attention_residual.scale")
            bg = gw.sigmoid()
            x = bg * a + torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(gw)) * res
            # feed-forward
            res = x
            h = _rms(x, self.g(p + "ffn_norm.weight"), c.rms_norm_eps)
            f = p + "feed_forward."
            if i < c.num_dense_blocks:
                y = torch.relu(h @ self.g(f + "up.weight").T) ** 2 @ self.g(f + "down.weight").T
            else:
                logits = h @ self.g(f + "gate_kernel")
                scores = logits.sigmoid()
                idx = (scores + self.g(f + "router_bias")).topk(c.num_experts_per_tok, sorted=False).indices
                wts = scores.gather(1, idx)
                wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * c.moe_routed_scaling_factor
                up = mxfp4.dequant_torch(self.ck.get(f + "up_proj"), self.ck.get(f + "up_proj_scale"))  # [E, I, H]
                dn = mxfp4.dequant_torch(self.ck.get(f + "down_proj"), self.ck.get(f + "down_proj_scale"))
                hn = self.g(f + "expert_output_norm.scale")
                rows = h.repeat_interleave(c.num_experts_per_tok, dim=0)
                flat = idx.reshape(-1)
                outs = torch.zeros_like(rows)
                for e in flat.unique():
                    msk = flat == e
                    outs[msk] = (torch.relu(rows[msk] @ up[e].T) ** 2) @ dn[e].T
                outs = F.rms_norm(outs, (outs.shape[-1],), eps=c.rms_norm_eps) * hn[flat]
                y = (outs.view(T, c.num_experts_per_tok, -1) * wts.unsqueeze(-1)).sum(1)
                sh = torch.relu(h @ self.g(f + "shared_up_proj")) ** 2 @ self.g(f + "shared_down_proj")
                y = y + _rms(sh, self.g(f + "shared_expert_output_norm.scale"), c.rms_norm_eps)
            y = _rms(y, self.g(p + "post_ffn_norm.weight"), c.rms_norm_eps)
            gw = self.g(p + "post_ffn_residual.scale")
            bg = gw.sigmoid()
            x = bg * y + torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(gw)) * res
        x = _rms(x, self.g("norm.weight"), c.rms_norm_eps)
        return x @ self.g("output.weight").T
