"""Issue 17 item 1 (CPU, no NKI SDK needed): the opt-in M <= 8192 prefill MoE kernel choice GLM_MOE_PREFILL_SMALL_M.

Default (unset): main's dispatch (ipz at M <= 8192 with the fp32 kernel + one cast on the bf16 partial; ipr / its bf16
twin iprbh above). "ipr": ipr at 2048 < M <= 8192 (bitwise ipz), the bf16 partial still fp32 + one cast. "iprbh": ipr
and the bf16 twin iprbh at 2048 < M <= 8192 too. M <= 2048 keeps ipz either way. The flag is read at import, so the opt-in cases run in a subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from merlin.serving.glm5_flash.neuron.ops import moe

MS = (1025, 2048, 2049, 4096, 8192, 8193, 16384, 32768)
PROBE = ("import json; from merlin.serving.glm5_flash.neuron.ops import moe; "
         f"print(json.dumps({{str(M): [moe.prefill_kernel_name(M), moe.bf16_twin_served(M)] for M in {MS!r}}}))")


def _probe(value):
    env = dict(os.environ)
    env.pop("GLM_MOE_PREFILL_SMALL_M", None)
    if value is not None:
        env["GLM_MOE_PREFILL_SMALL_M"] = value
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True)
    return r


def _table(value):
    r = _probe(value)
    assert r.returncode == 0, r.stderr[-2000:]
    return {int(k): tuple(v) for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()}


MAIN = {1025: ("fp8_prefill_ipz", False), 2048: ("fp8_prefill_ipz", False), 2049: ("fp8_prefill_ipz", False),
        4096: ("fp8_prefill_ipz", False),
        8192: ("fp8_prefill_ipz", False), 8193: ("fp8_prefill_ipr", True), 16384: ("fp8_prefill_ipr", True),
        32768: ("fp8_prefill_ipr", True)}


def test_default_is_main():
    if os.environ.get("GLM_MOE_PREFILL_SMALL_M"):
        pytest.skip("GLM_MOE_PREFILL_SMALL_M is set in this environment")
    assert moe.PREFILL_SMALL_M == "" and moe.PREFILL_SMALL_M_BF16 is False
    assert {M: (moe.prefill_kernel_name(M), moe.bf16_twin_served(M)) for M in MS} == MAIN
    assert _table(None) == MAIN


def test_ipr_keeps_the_bf16_path_bitwise_main():
    t = _table("ipr")
    for M in MS:
        if moe.PREFILL_SMALL_M_MIN < M <= moe.PREFILL_SMALL_M_MAX:
            assert t[M] == ("fp8_prefill_ipr", False), (M, t[M])  # ipr fp32 + one cast, as main's ipz + one cast
        else:
            assert t[M] == MAIN[M]


def test_iprbh_serves_the_bf16_twin_at_small_m():
    t = _table("iprbh")
    for M in MS:
        small = moe.PREFILL_SMALL_M_MIN < M <= moe.PREFILL_SMALL_M_MAX
        assert t[M] == (("fp8_prefill_ipr", True) if small else MAIN[M]), (M, t[M])
    assert moe.PREFILL_BF16["fp8_prefill_ipr"] == "fp8_prefill_iprbh"


def test_bad_value_raises():
    r = _probe("ipz2")
    assert r.returncode != 0 and "GLM_MOE_PREFILL_SMALL_M" in r.stderr


def test_explicit_kernel_unchanged(monkeypatch):
    """A PREFILL_KERNEL named explicitly (benches, tests) is served at every M, with its bf16 twin if it has one."""
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipr")
    assert moe.prefill_kernel_name(700) == "fp8_prefill_ipr" and moe.bf16_twin_served(700)
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipz")
    assert not moe.bf16_twin_served(700)


def test_ffn_takes_the_fp32_kernel_plus_cast_unless_twin_served(monkeypatch):
    """`ffn_fp8_prefill(bf16=True)` falls back to the fp32 FFN + one cast exactly when `bf16_twin_served` is False."""
    import torch

    seen = []

    def fp32_ffn(x_all, w, routing=None, keep=None, bf16=False):
        seen.append(bf16)
        return torch.zeros(x_all.shape[0], 4)

    real = moe.ffn_fp8_prefill
    monkeypatch.setattr(moe, "ffn_fp8_prefill", lambda x_all, w, routing=None, keep=None, bf16=False:
                        fp32_ffn(x_all, w, routing, keep, bf16) if not bf16 else real(x_all, w, routing, keep, bf16))
    monkeypatch.setattr(moe, "is_pc", lambda w: False)
    for twin in (False, True):
        monkeypatch.setattr(moe, "bf16_twin_served", lambda M, twin=twin: twin)
        monkeypatch.setattr(moe, "shared_partial", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("twin path")))
        seen.clear()
        x = torch.zeros(1024, 4)
        if twin:
            with pytest.raises(RuntimeError, match="twin path"):
                moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
        else:
            out = moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
            assert out.dtype == torch.bfloat16 and seen == [False]
