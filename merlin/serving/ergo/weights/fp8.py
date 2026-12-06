"""Reader for converted FP8 expert checkpoints (API requested by the reference workstream).

    r = FP8ExpertReader("/scratch/models/ergo/fp8-row-kn")
    up, down = r.dequant_expert(layer, e)     # up [I, H], down [H, I] fp32 ([out, in], exact MXFP4 values)
    w, s = r.raw(layer, "up_proj", slice(0, 8))   # stored FP8 + scales (kn/row: [8, H, I] fp8, [8, I] fp32)
"""

from __future__ import annotations

import torch

from .checkpoint import Checkpoint


class FP8ExpertReader:
    def __init__(self, path: str):
        self.ck = Checkpoint(path)
        if self.ck.variant is None:
            raise ValueError(f"{path} has no fp8_manifest.json (not a converted FP8 checkpoint)")
        self.variant = self.ck.variant

    def raw(self, layer: int, proj: str, sl: slice = slice(None)):
        return self.ck.experts(layer, proj, sl)

    def dequant_expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ck.expert_weight_f32(layer, "up_proj", e), self.ck.expert_weight_f32(layer, "down_proj", e)
