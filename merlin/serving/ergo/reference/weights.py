"""Zero-copy checkpoint access (safetensors via mmap) and routed-expert sources.

Tensor names are the checkpoint's own (the "export" layout of Amazon-FMR/Ergo, see docs/MODEL.md "Weights"):

  tok_embeddings.weight [V, H] f32 | norm.weight [H] f32 | output.weight [V, H] bf16 (untied LM head)
  layers.i.attention_norm / post_attention_norm / ffn_norm / post_ffn_norm .weight [H] f32
  layers.i.post_attention_residual.scale / post_ffn_residual.scale [H] f32       (residual gates)
  layers.i.attention.wqkv.weight [(Hq + 2 Hkv) * D, H] bf16  (rows: q heads, k heads, v heads)
  layers.i.attention.wo.weight [H, Hq * D] bf16 | q_norm.weight / k_norm.weight [D] f32
  layer 0:  feed_forward.up.weight [Fd, H] bf16, feed_forward.down.weight [H, Fd] bf16 (nn.Linear layout)
  MoE:      feed_forward.gate_kernel [H, E] bf16 (x @ W), router_bias [E] f32,
            shared_up_proj [H, Fs] bf16 (x @ W), shared_down_proj [Fs, H] bf16 (x @ W),
            shared_expert_output_norm.scale [H] f32, expert_output_norm.scale [E, H] f32,
            up_proj / down_proj (+ _scale): MXFP4, see mxfp4.py
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np
import torch

from . import mxfp4

_DT = {"F32": (np.float32, torch.float32), "F16": (np.float16, torch.float16), "BF16": (np.uint16, torch.bfloat16),
       "U8": (np.uint8, torch.uint8), "I8": (np.int8, torch.int8), "I32": (np.int32, torch.int32),
       "I64": (np.int64, torch.int64), "F8_E4M3": (np.uint8, torch.float8_e4m3fn), "BOOL": (np.bool_, torch.bool)}


class SafeTensorsFile:
    """mmap of one .safetensors file; ``get(name)`` returns a read-only-by-convention torch view (no copy)."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.offset = 8 + n
        self.header.pop("__metadata__", None)
        self._mm = None

    def _map(self):
        if self._mm is None:
            with open(self.path, "rb") as f:
                self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)  # copy-on-write: never writes the file
        return self._mm

    def keys(self):
        return list(self.header)

    def get(self, name) -> torch.Tensor:
        h = self.header[name]
        npdt, tdt = _DT[h["dtype"]]
        a, b = h["data_offsets"]
        arr = np.frombuffer(self._map(), dtype=npdt, count=(b - a) // np.dtype(npdt).itemsize, offset=self.offset + a)
        t = torch.from_numpy(arr)
        if tdt in (torch.bfloat16, torch.float8_e4m3fn):
            t = t.view(tdt)
        return t.view(h["shape"])


class Checkpoint:
    """All tensors of a model directory (``model.safetensors.index.json`` or a single ``model.safetensors``)."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map = json.loads(idx.read_text())["weight_map"]
        else:
            f = SafeTensorsFile(self.dir / "model.safetensors")
            self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._files: dict = {}

    def __contains__(self, name):
        return name in self.weight_map

    def file(self, name) -> SafeTensorsFile:
        shard = self.weight_map[name]
        if shard not in self._files:
            self._files[shard] = SafeTensorsFile(self.dir / shard)
        return self._files[shard]

    def get(self, name) -> torch.Tensor:
        return self.file(name).get(name)

    def f32(self, name) -> torch.Tensor:
        """The tensor as a fresh contiguous fp32 tensor (exact for bf16/f32)."""
        return self.get(name).to(torch.float32).contiguous()


# ------------------------------------------------------------------------------------------------ expert sources
class ExpertSource:
    """Routed-expert weights of one MoE layer, fp32 ``nn.Linear`` layout: up [I, H], down [H, I]."""

    name = "abstract"

    def get(self, layer: int, e: int, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def ffn(self, layer: int, e: int, x: torch.Tensor, rnd=lambda t, tag=None: t) -> torch.Tensor:
        """down(relu2(up(x))) of expert e for rows x [R, H] (fp32); ``rnd`` = optional activation rounding."""
        up, down = self.get(layer, e)
        return rnd(rnd(torch.relu(x @ up.T).square(), "ffn_h") @ down.T, "ffn_y")


class MXFP4Experts(ExpertSource):
    """The checkpoint's MXFP4 experts, dequantized exactly per expert on demand (mmap: only touched bytes are read).
    ``slot`` selects a reusable output buffer pair, so up to ``slots`` dequantized experts can be alive at once."""

    name = "mxfp4"

    def __init__(self, ckpt: Checkpoint, slots: int = 2):
        self.ckpt = ckpt
        self._buf: dict = {}
        self.slots = slots

    def _out(self, key, shape):
        b = self._buf.get(key)
        if b is None or b.shape != shape:
            b = self._buf[key] = torch.empty(shape, dtype=torch.float32)
        return b

    def raw(self, layer: int, e: int):
        p = f"layers.{layer}.feed_forward."
        g = self.ckpt.get
        return (g(p + "up_proj")[e], g(p + "up_proj_scale")[e], g(p + "down_proj")[e], g(p + "down_proj_scale")[e])

    small_rows = 8   # up to this many rows: fused C GEMM on the MXFP4 bytes (no fp32 weight materialized)

    def ffn(self, layer, e, x, rnd=lambda t, tag=None: t):
        if x.shape[0] <= self.small_rows:
            uq, us, dq, ds = self.raw(layer, e)
            h = mxfp4.gemm(x, uq, us)
            if h is not None:
                h = rnd(torch.relu(h).square(), "ffn_h")
                y = mxfp4.gemm(h, dq, ds)
                if y is not None:
                    return rnd(y, "ffn_y")
        return super().ffn(layer, e, x, rnd)

    def get(self, layer, e, slot=0):
        uq, us, dq, ds = self.raw(layer, e)
        up = mxfp4.dequant(uq, us, self._out(("up", slot), (uq.shape[0], 2 * uq.shape[1])))
        down = mxfp4.dequant(dq, ds, self._out(("down", slot), (dq.shape[0], 2 * dq.shape[1])))
        return up, down


class TransformedExperts(ExpertSource):
    """Another source with a weight transform applied (e.g. an FP8 re-encoding to measure its error)."""

    def __init__(self, base: ExpertSource, fn, name: str):
        self.base, self.fn, self.name = base, fn, name

    def get(self, layer, e, slot=0):
        up, down = self.base.get(layer, e, slot)
        return self.fn(up), self.fn(down)


def fp8_e4m3_reencode(w: torch.Tensor, block: int | None = 128, axis_k: bool = True) -> torch.Tensor:
    """Re-encode fp32 W [N, K] as FP8 E4M3 with one fp32 power-of-two scale per ``block`` contraction elements of a row
    (``block=None``: one scale per row), returning the dequantized fp32 values. The scale is the smallest power of two
    with ``amax / scale <= 448`` (power-of-two scales keep E2M1 * 2^k values exact whenever a block's exponent spread
    fits E4M3). This is a *stand-in* for the weights workstream's converter until its format is fixed
    (docs/INTERFACES.md "Weights format"); ``ergo.reference.fp8`` loads the converted files themselves."""
    N, K = w.shape
    b = K if block is None else block
    blocks = w.reshape(N, K // b, b)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    ex = torch.ceil(torch.log2(amax / 448.0))
    sc = torch.exp2(ex)
    q = (blocks / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * sc).reshape(N, K)
