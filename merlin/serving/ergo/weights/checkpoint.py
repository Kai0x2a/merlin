"""Read Ergo checkpoints: the published MXFP4 directory and converted fp8-<gran>-<layout> directories.

    ck = Checkpoint("/scratch/models/ergo/fp8-row-kn")
    ck.variant                       # {"gran": "row", "layout": "kn", "shift": 5, "scale_dtype": "f32", ...} or None
    w, s = ck.experts(5, "up_proj", slice(0, 32))   # FP8 [32, K, N] (kn) + fp32 scale [32, N]  (row)
    ck.expert_weight_f32(5, "down_proj", 7)          # [N, K] fp32 (exact MXFP4 value), either checkpoint kind
    ck.get("layers.5.attention.wqkv.weight")         # any non-expert tensor, as stored (BF16 / F32)
"""

from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

from . import mxfp4 as M


def is_global_layer(layer: int, every: int = 4) -> bool:
    """Full-attention (global, NoPE) layer: (layer + 1) % every == 0 -> 3, 7, ..., 63. Others: sliding window + RoPE."""
    return (layer + 1) % every == 0


class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self.index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.config = json.load(open(os.path.join(path, "config.json")))
        mp = os.path.join(path, "fp8_manifest.json")
        self.variant = json.load(open(mp))["variant"] if os.path.exists(mp) else None
        self._files: dict[str, object] = {}

    def _f(self, name: str):
        fn = self.index[name]
        if fn not in self._files:
            self._files[fn] = safe_open(os.path.join(self.path, fn), "pt")
        return self._files[fn]

    def get(self, name: str, sl: slice | None = None) -> torch.Tensor:
        f = self._f(name)
        return f.get_tensor(name) if sl is None else f.get_slice(name)[sl]

    def experts(self, layer: int, proj: str, sl: slice = slice(None)):
        """FP8 checkpoint: (w float8_e4m3fn, scale) for experts `sl`. MXFP4 checkpoint: (blocks U8, scales U8)."""
        base = f"layers.{layer}.feed_forward.{proj}"
        if self.variant is None:
            return self.get(base, sl), self.get(base + "_scale", sl)
        return self.get(base + "_fp8", sl), self.get(base + "_fp8_scale", sl)

    def expert_weight_f32(self, layer: int, proj: str, e: int) -> torch.Tensor:
        """Expert e's weight in the checkpoint's [N(out), K(in)] orientation, fp32."""
        a, b = self.experts(layer, proj, slice(e, e + 1))
        if self.variant is None:
            return M.dequant(a, b)[0]
        v = self.variant
        return M.decode_fp8(M.Fp8Encoded(a, b, v["gran"], v["layout"], v["shift"]))[0]
