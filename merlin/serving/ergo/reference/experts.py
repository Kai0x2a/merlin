"""Expert-source selection by name (``--experts``):

  mxfp4            the checkpoint's MXFP4 experts, exact (the oracle)
  fp8:b<N>         stand-in FP8 E4M3 re-encoding of the MXFP4 values, one power-of-two scale per N contraction
                   elements of a row (fp8:row = one per row), see weights.fp8_e4m3_reencode
  fp8file:<dir>    the weights workstream's converted FP8 experts (docs/INTERFACES.md "Weights format"), via
                   ``ergo.weights`` when that package provides ``load_fp8_expert`` (dequantized to fp32)
"""

from __future__ import annotations

import torch

from . import mxfp4
from .weights import Checkpoint, ExpertSource, MXFP4Experts, TransformedExperts, fp8_e4m3_reencode


class MXFP4toFP8Experts(MXFP4Experts):
    """Stand-in FP8 conversion computed from the MXFP4 bytes: per group of ``block`` contraction elements of a row
    (None = whole row) one power-of-two scale 2^Gexp with Gexp = max UE8M0 exponent of the group - 127 - 6 (so the
    largest code, 6 * 2^(smax-127), maps to 384 <= 448); every value becomes fp8_e4m3(v / 2^Gexp) * 2^Gexp.
    E2M1 values have 2 significant bits, so a 32-block is exact iff its exponent is >= smax - 14 (else it rounds in
    the E4M3 subnormal range or flushes to zero). Exact blocks are taken as they are; only the others are re-cast."""

    def __init__(self, ckpt, block: int | None):
        super().__init__(ckpt)
        self.block = block
        self.name = f"fp8:{'row' if block is None else 'b%d' % block}"
        self.stats = {"blocks": 0, "inexact_blocks": 0}

    def ffn(self, layer, e, x, rnd=lambda t, tag=None: t):
        return ExpertSource.ffn(self, layer, e, x, rnd)

    def _conv(self, q, s, out):
        w = mxfp4.dequant(q, s, out)
        N, G = s.shape
        per = G if self.block is None else self.block // mxfp4.GROUP
        sg = s.view(N, G // per, per).int()
        smax = sg.amax(-1, keepdim=True)
        bad = (sg < smax - 14) & (sg > 0)        # s == 0: 2^-127 scale, values are 0 / denormal anyway
        self.stats["blocks"] += sg.numel()
        nb = int(bad.sum())
        if nb:
            self.stats["inexact_blocks"] += nb
            gexp = (smax - 127 - 6).expand_as(sg)[bad].float()
            idx = bad.view(N, G).nonzero()
            wb = w.view(N, G, mxfp4.GROUP)
            v = wb[idx[:, 0], idx[:, 1]]
            sc = torch.exp2(gexp)[:, None]
            wb[idx[:, 0], idx[:, 1]] = (v / sc).to(torch.float8_e4m3fn).float() * sc
        return w

    def get(self, layer, e, slot=0):
        uq, us, dq, ds = self.raw(layer, e)
        up = self._conv(uq, us, self._out(("up", slot), (uq.shape[0], 2 * uq.shape[1])))
        down = self._conv(dq, ds, self._out(("down", slot), (dq.shape[0], 2 * dq.shape[1])))
        return up, down


class FP8FileExperts(ExpertSource):
    def __init__(self, path: str, ckpt: Checkpoint):
        from merlin.serving.ergo.weights import fp8 as W  # noqa: PLC0415 - owned by the weights workstream
        self.src = W.FP8ExpertReader(path)
        self.name = f"fp8file:{path}"

    def get(self, layer, e, slot=0):
        return self.src.dequant_expert(layer, e)       # (up [I, H], down [H, I]) fp32


def expert_source(spec: str, ckpt: Checkpoint) -> ExpertSource:
    if spec == "mxfp4":
        return MXFP4Experts(ckpt)
    if spec.startswith("fp8:"):
        g = spec.split(":", 1)[1]
        return MXFP4toFP8Experts(ckpt, None if g == "row" else int(g.lstrip("b")))
    if spec.startswith("fp8slow:"):   # generic re-encode of the fp32 values (reference for the fast path)
        g = spec.split(":", 1)[1]
        block = None if g == "row" else int(g.lstrip("b"))
        return TransformedExperts(MXFP4Experts(ckpt), lambda w: fp8_e4m3_reencode(w, block), spec)
    if spec.startswith("fp8file:"):
        return FP8FileExperts(spec.split(":", 1)[1], ckpt)
    raise ValueError(f"unknown expert source {spec!r}")
