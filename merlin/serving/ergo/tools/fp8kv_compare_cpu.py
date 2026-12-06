#!/usr/bin/env python3
"""The tiered teacher-forced comparison of the CPU reference with an FP8 global KV cache (engine2): the reference's
`make_oracle compare` (oracle records' prompt + golden tokens in one forward; flips by margin tier A / B / C), with
every global layer's K and V passed through kvquant.roundtrip (E4M3, per-token scale: what the engine's FP8 pools
read back) before attention. Local layers untouched. Host only (no device).

    python tools/fp8kv_compare_cpu.py --records ergo/reference/golden/oracle --out logs/fp8kv_compare.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

from merlin.serving.ergo.neuron.engine.kvquant import roundtrip  # noqa: E402
from merlin.serving.ergo.reference import make_oracle as MO  # noqa: E402
from merlin.serving.ergo.reference import model as RM  # noqa: E402

_attention = RM.ops.attention


def attention(q, K, V, pos, kpos, window, scale):
    if window is None:  # global layer (NoPE, full causal): FP8 KV semantics
        K, V = roundtrip(K), roundtrip(V)
    return _attention(q, K, V, pos, kpos, window, scale)


RM.ops.attention = attention

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "compare"] + sys.argv[1:]
    MO.main()
