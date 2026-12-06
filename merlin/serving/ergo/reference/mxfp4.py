"""MXFP4 routed-expert format of Amazon-FMR/Ergo and its exact dequantization.

Checkpoint layout (per MoE layer ``L``, verified against the safetensors headers and sglang-neuron's
``models/ergo/pack.py``):

  layers.L.feed_forward.up_proj         uint8 [E, I, H/2]   (N = I = 4096 outputs, K = H = 8192 contraction)
  layers.L.feed_forward.up_proj_scale   uint8 [E, I, H/32]
  layers.L.feed_forward.down_proj       uint8 [E, H, I/2]   (N = H outputs, K = I contraction)
  layers.L.feed_forward.down_proj_scale uint8 [E, H, I/32]

i.e. each expert matrix is stored *output-major* ``q4 [N, K/2]``: contraction element ``2i`` in the LOW nibble of byte
``i`` and ``2i+1`` in the high nibble. A nibble is an E2M1 code (bit 3 sign, bits 0-2 index into
{0, .5, 1, 1.5, 2, 3, 4, 6}); ``s [N, K/32]`` is a UE8M0 exponent (value ``2^(s-127)``) shared by 32 consecutive
contraction elements. Dequantized, ``W [N, K]`` is an ``nn.Linear`` weight: ``y = x @ W.T``.

Every dequantized value ``e2m1 * 2^(s-127)`` is exactly representable in fp32 and in bf16 (8-bit exponent), so
dequantization is lossless in either dtype.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

GROUP = 32
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
# byte -> (low-nibble value, high-nibble value)
_BYTE_LUT = torch.stack([E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]], -1).contiguous()


def dequant_torch(q4: torch.Tensor, s: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """(q4 [..., N, K/2] uint8, s [..., N, K/32] uint8) -> fp32 [..., N, K]. Pure torch (reference path)."""
    lead, (N, K2) = q4.shape[:-2], q4.shape[-2:]
    K = 2 * K2
    v = _BYTE_LUT.index_select(0, q4.reshape(-1).int()).view(*lead, N, K // GROUP, GROUP)
    v.mul_(torch.exp2(s.float() - 127.0).view(*lead, N, K // GROUP, 1))
    v = v.view(*lead, N, K)
    if out is not None:
        out.copy_(v)
        return out
    return v


def quantize_ref(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W [N, K] float -> checkpoint-style (q4 [N, K/2], s [N, K/32]): smallest power-of-two scale keeping the block
    amax within 6, E2M1 round-to-nearest-even (sglang's quantize_to_mxfp4 rule, as sglang-neuron's
    ``mx4_quantize_ref``). For synthetic test checkpoints only; serving uses the checkpoint's bytes."""
    N, K = w.shape
    blocks = w.float().reshape(N, K // GROUP, GROUP)
    man, ex = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    ex = torch.where(man == 0.5, ex - 1, ex)
    mag = torch.ldexp(blocks.abs(), -ex.unsqueeze(-1))
    code = ((mag > 0.25).to(torch.uint8) + (mag >= 0.75) + (mag > 1.25) + (mag >= 1.75) + (mag > 2.5)
            + (mag >= 3.5) + (mag > 5.0))
    code = code | (((blocks < 0) & (code != 0)).to(torch.uint8) << 3)
    nib = code.reshape(N, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous(), (ex + 127).to(torch.uint8).contiguous()


# ---------------------------------------------------------------- fast path (OpenMP C, built on first use)
_C_SRC = r"""
#include <stdint.h>
#include <math.h>
static const float E[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
void mxfp4_deq_f32(const uint8_t* q, const uint8_t* s, float* o, int64_t N, int64_t K) {
  int64_t K2 = K / 2, G = K / 32;
  #pragma omp parallel for schedule(static)
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t g = 0; g < G; ++g) {
      float sc = ldexpf(1.0f, (int)s[n * G + g] - 127);
      const uint8_t* b = q + n * K2 + g * 16; float* d = o + n * K + g * 32;
      for (int j = 0; j < 16; ++j) { d[2 * j] = E[b[j] & 15] * sc; d[2 * j + 1] = E[b[j] >> 4] * sc; }
    }
  }
}
/* y[r, n] = sum_k x[r, k] * W[n, k] for few rows: decodes each 32-group once, fp32 accumulation per group, groups
   summed in order (fixed order: deterministic). */
void mxfp4_gemm_f32(const uint8_t* q, const uint8_t* s, const float* x, float* y, int64_t R, int64_t N, int64_t K) {
  int64_t K2 = K / 2, G = K / 32;
  #pragma omp parallel for schedule(static)
  for (int64_t n = 0; n < N; ++n) {
    float acc[64];
    float w[32];
    for (int64_t r = 0; r < R; ++r) acc[r] = 0.f;
    for (int64_t g = 0; g < G; ++g) {
      float sc = ldexpf(1.0f, (int)s[n * G + g] - 127);
      const uint8_t* b = q + n * K2 + g * 16;
      for (int j = 0; j < 16; ++j) { w[2 * j] = E[b[j] & 15]; w[2 * j + 1] = E[b[j] >> 4]; }
      for (int64_t r = 0; r < R; ++r) {
        const float* xr = x + r * K + g * 32;
        float p = 0.f;
        for (int j = 0; j < 32; ++j) p += xr[j] * w[j];
        acc[r] += p * sc;
      }
    }
    for (int64_t r = 0; r < R; ++r) y[r * N + n] = acc[r];
  }
}
"""
_lib = None
_lib_lock = threading.Lock()


def _load_lib():
    """Compile the C kernel into a cache dir (gcc + OpenMP); None if unavailable (ERGO_REF_NO_C=1 disables it)."""
    global _lib
    if _lib is not None or os.environ.get("ERGO_REF_NO_C") == "1":
        return _lib or None
    with _lib_lock:
        if _lib is not None:
            return _lib
        try:
            h = hashlib.sha256(_C_SRC.encode()).hexdigest()[:12]
            d = Path(os.environ.get("ERGO_REF_CACHE", Path(tempfile.gettempdir()) / f"ergo-ref-{os.getuid()}"))
            d.mkdir(parents=True, exist_ok=True)
            so = d / f"mxfp4_{h}.so"
            if not so.exists():
                src = d / f"mxfp4_{h}.c"
                src.write_text(_C_SRC)
                tmp = d / f"mxfp4_{h}.{os.getpid()}.so"
                subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(tmp),
                                "-lm"], check=True, capture_output=True)
                os.replace(tmp, so)
            lib = ctypes.CDLL(str(so))
            lib.mxfp4_deq_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                          ctypes.c_int64]
            lib.mxfp4_gemm_f32.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 3
            _lib = lib
        except Exception:  # noqa: BLE001 - no compiler / no OpenMP: torch path
            _lib = False
    return _lib or None


def dequant(q4: torch.Tensor, s: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """(q4 [N, K/2], s [N, K/32]) -> fp32 [N, K]; bit-identical to ``dequant_torch`` (unit test), ~30x faster when the
    C path is available. ``out`` (fp32, contiguous) is reused when given."""
    N, K2 = q4.shape
    K = 2 * K2
    lib = _load_lib() if q4.is_contiguous() and s.is_contiguous() else None
    if out is None:
        out = torch.empty(N, K, dtype=torch.float32)
    if lib is None:
        return dequant_torch(q4, s, out)
    assert out.is_contiguous() and out.dtype == torch.float32 and out.shape == (N, K)
    lib.mxfp4_deq_f32(q4.data_ptr(), s.data_ptr(), out.data_ptr(), N, K)
    return out


GEMM_MAX_ROWS = 64


def gemm(x: torch.Tensor, q4: torch.Tensor, s: torch.Tensor) -> torch.Tensor | None:
    """x [R, K] fp32 @ W^T for the MXFP4 W [N, K] without materializing W (R <= 64 rows, C path only); None when
    unavailable (callers then dequantize). Same products as ``x @ dequant(q4, s).T``; summation order differs
    (fp32 rounding only)."""
    lib = _load_lib()
    if lib is None or x.shape[0] > GEMM_MAX_ROWS or not (q4.is_contiguous() and s.is_contiguous()):
        return None
    x = x.float().contiguous()
    N, K = q4.shape[0], 2 * q4.shape[1]
    y = torch.empty(x.shape[0], N, dtype=torch.float32)
    lib.mxfp4_gemm_f32(q4.data_ptr(), s.data_ptr(), x.data_ptr(), y.data_ptr(), x.shape[0], N, K)
    return y
