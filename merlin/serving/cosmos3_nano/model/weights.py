"""Checkpoint -> per-layer ``PathW`` tuples (optionally one tensor-parallel rank's shard).

TP split (``tp`` ranks, rank ``r``): Q heads, KV heads and FFN features are split evenly (column-parallel
q/k/v/gate/up, row-parallel o/down); norms are replicated. lm_head is split by vocab rows.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch

from .config import Cosmos3Config
from .core import BF16, PathW

UND = dict(ln1="input_layernorm", wq="self_attn.to_q", wk="self_attn.to_k", wv="self_attn.to_v",
           qn="self_attn.norm_q", kn="self_attn.norm_k", wo="self_attn.to_out", ln2="post_attention_layernorm",
           wg="mlp.gate_proj", wu="mlp.up_proj", wd="mlp.down_proj")
GEN = dict(ln1="input_layernorm_moe_gen", wq="self_attn.add_q_proj", wk="self_attn.add_k_proj",
           wv="self_attn.add_v_proj", qn="self_attn.norm_added_q", kn="self_attn.norm_added_k",
           wo="self_attn.to_add_out", ln2="post_attention_layernorm_moe_gen", wg="mlp_moe_gen.gate_proj",
           wu="mlp_moe_gen.up_proj", wd="mlp_moe_gen.down_proj")
COL = ("wq", "wk", "wv", "wg", "wu")  # nn.Linear weight [out, in]: split out (rows), then transpose
ROW = ("wo", "wd")  # split in (columns), then transpose


class Source:
    """Tensor getter over a diffusers transformer directory (safetensors shards) or an in-memory state dict."""

    def __init__(self, src):
        self.sd = None
        self.files: dict[str, str] = {}
        self._open: dict[str, object] = {}
        if isinstance(src, dict):
            self.sd = src
            return
        d = src
        if os.path.isdir(os.path.join(d, "transformer")):
            d = os.path.join(d, "transformer")
        idx = os.path.join(d, "diffusion_pytorch_model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                wm = json.load(f)["weight_map"]
            self.files = {k: os.path.join(d, v.split("/")[-1]) for k, v in wm.items()}
        else:
            from safetensors import safe_open

            p = os.path.join(d, "diffusion_pytorch_model.safetensors")
            with safe_open(p, "pt") as f:
                self.files = {k: p for k in f.keys()}

    def keys(self):
        return self.sd.keys() if self.sd is not None else self.files.keys()

    def __contains__(self, k):
        return k in self.keys()

    def get(self, k: str) -> torch.Tensor:
        if self.sd is not None:
            return self.sd[k]
        from safetensors import safe_open

        p = self.files[k]
        if p not in self._open:
            self._open[p] = safe_open(p, "pt")
        return self._open[p].get_tensor(k)

    def get_slice(self, k: str, dim: int, a: int, b: int) -> torch.Tensor:
        if self.sd is not None:
            return self.sd[k].narrow(dim, a, b - a)
        from safetensors import safe_open

        p = self.files[k]
        if p not in self._open:
            self._open[p] = safe_open(p, "pt")
        s = self._open[p].get_slice(k)
        return s[a:b] if dim == 0 else s[:, a:b]


def _shard(cfg: Cosmos3Config, name: str, tp: int, r: int) -> tuple[int, int]:
    """Output-row range (COL) or input-column range (ROW) of this rank for projection ``name``."""
    if name in ("wq", "wo"):
        n = cfg.q_dim
    elif name in ("wk", "wv"):
        n = cfg.kv_dim
    else:
        n = cfg.intermediate_size
    m = n // tp
    return r * m, (r + 1) * m


def load_path(src: Source, cfg: Cosmos3Config, layer: int, names: dict, dtype=BF16, tp: int = 1, rank: int = 0,
              device=None) -> PathW:
    out = {}
    for f, k in names.items():
        key = f"layers.{layer}.{k}.weight"
        if f in COL:
            a, b = _shard(cfg, f, tp, rank)
            t = src.get_slice(key, 0, a, b).t()
        elif f in ROW:
            a, b = _shard(cfg, f, tp, rank)
            t = src.get_slice(key, 1, a, b).t()
        else:
            t = src.get(key)
        out[f] = t.to(dtype).contiguous().to(device) if device is not None else t.to(dtype).contiguous()
    return PathW(**out)


@dataclass
class Heads:
    """Embedding / modality projection heads (replicated; small except embed_tokens and lm_head)."""

    embed: torch.Tensor  # [V, H]
    norm_und: torch.Tensor
    norm_gen: torch.Tensor
    lm_head: torch.Tensor  # [H, V/tp] transposed (this rank's vocab rows)
    proj_in_w: torch.Tensor  # [P, H]
    proj_in_b: torch.Tensor
    proj_out_w: torch.Tensor  # [H, P]
    proj_out_b: torch.Tensor
    time1_w: torch.Tensor  # FP32 [256, H]
    time1_b: torch.Tensor
    time2_w: torch.Tensor  # FP32 [H, H]
    time2_b: torch.Tensor
    extra: dict = field(default_factory=dict)  # audio / action heads (diffusers key -> tensor)


def load_heads(src: Source, cfg: Cosmos3Config, dtype=BF16, tp: int = 1, rank: int = 0,
               with_lm_head: bool = True, with_embed: bool = True) -> Heads:
    f32 = torch.float32
    vs = cfg.vocab_size // tp
    lm = src.get_slice("lm_head.weight", 0, rank * vs, (rank + 1) * vs).t().to(dtype).contiguous() \
        if with_lm_head else torch.empty(0)
    extra = {k: src.get(k) for k in src.keys()
             if k.startswith(("audio_", "action_")) and not k.startswith("layers.")}
    return Heads(
        embed=src.get("embed_tokens.weight").to(dtype) if with_embed else torch.empty(0),
        norm_und=src.get("norm.weight").to(dtype),
        norm_gen=src.get("norm_moe_gen.weight").to(dtype),
        lm_head=lm,
        proj_in_w=src.get("proj_in.weight").t().to(dtype).contiguous(),
        proj_in_b=src.get("proj_in.bias").to(dtype),
        proj_out_w=src.get("proj_out.weight").t().to(dtype).contiguous(),
        proj_out_b=src.get("proj_out.bias").to(dtype),
        time1_w=src.get("time_embedder.linear_1.weight").t().to(f32).contiguous(),
        time1_b=src.get("time_embedder.linear_1.bias").to(f32),
        time2_w=src.get("time_embedder.linear_2.weight").t().to(f32).contiguous(),
        time2_b=src.get("time_embedder.linear_2.bias").to(f32),
        extra={k: (v.to(f32) if "time" in k else v.to(dtype)) for k, v in extra.items()},
    )
