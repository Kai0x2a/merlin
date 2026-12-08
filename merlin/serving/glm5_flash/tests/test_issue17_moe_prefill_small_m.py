"""Issue 17 item 1 (CPU, no NKI SDK needed): opt-in `GLM_MOE_PREFILL_SMALL_M=1` for 2048 < M <= 8192 prefill MoE.

Default (unset / "0"): main's dispatch (ipz at M <= 8192 with fp32 kernel + one cast on bf16 partial; ipr / iprbh
above). `GLM_MOE_PREFILL_SMALL_M=1`: ipr / bf16 twin iprbh at 2048 < M <= 8192 too. M <= 2048 keeps ipz either way.
The flag is read at import, so the opt-in case runs in a subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from merlin.serving.glm5_flash.neuron.ops import moe

MS = (1025, 2048, 2049, 4096, 8192, 8193, 16384, 32768)
PROBE = (
    "import json; from merlin.serving.glm5_flash.neuron.ops import moe; "
    f"print(json.dumps({{str(M): [moe.prefill_kernel_name(M), moe.prefill_kernel_name(M) in moe.PREFILL_BF16] for M in {MS!r}}}))"
)


def _table(value: str | None) -> dict[int, tuple[str, bool]]:
    env = dict(os.environ)
    env.pop("GLM_MOE_PREFILL_SMALL_M", None)
    if value is not None:
        env["GLM_MOE_PREFILL_SMALL_M"] = value
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return {int(k): tuple(v) for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()}


MAIN = {
    1025: ("fp8_prefill_ipz", False),
    2048: ("fp8_prefill_ipz", False),
    2049: ("fp8_prefill_ipz", False),
    4096: ("fp8_prefill_ipz", False),
    8192: ("fp8_prefill_ipz", False),
    8193: ("fp8_prefill_ipr", True),
    16384: ("fp8_prefill_ipr", True),
    32768: ("fp8_prefill_ipr", True),
}


def test_default_is_main():
    if os.environ.get("GLM_MOE_PREFILL_SMALL_M") == "1":
        pytest.skip("GLM_MOE_PREFILL_SMALL_M=1 is set in this environment")
    assert moe.PREFILL_SMALL_M is False
    assert {M: (moe.prefill_kernel_name(M), moe.prefill_kernel_name(M) in moe.PREFILL_BF16) for M in MS} == MAIN
    assert _table(None) == MAIN
    assert _table("0") == MAIN


def test_small_m_flag_serves_ipr_and_bf16_twin():
    t = _table("1")
    for M in MS:
        small = moe.PREFILL_SMALL_M_MIN < M <= moe.PREFILL_SMALL_M_MAX
        assert t[M] == (("fp8_prefill_ipr", True) if small else MAIN[M]), (M, t[M])
    assert moe.PREFILL_BF16["fp8_prefill_ipr"] == "fp8_prefill_iprbh"


def test_explicit_kernel_unchanged(monkeypatch):
    """A PREFILL_KERNEL named explicitly (benches, tests) is served at every M, with its bf16 twin if it has one."""
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipr")
    assert moe.prefill_kernel_name(700) == "fp8_prefill_ipr"
    assert moe.prefill_kernel_name(700) in moe.PREFILL_BF16
    monkeypatch.setattr(moe, "PREFILL_KERNEL", "fp8_prefill_ipz")
    assert moe.prefill_kernel_name(700) not in moe.PREFILL_BF16


def test_ffn_takes_the_fp32_kernel_plus_cast_unless_twin_available(monkeypatch):
    """`ffn_fp8_prefill(bf16=True)` falls back to fp32 FFN + cast iff `prefill_kernel_name(M)` has no bf16 twin."""
    import torch

    seen = []

    def fp32_ffn(x_all, w, routing=None, keep=None, bf16=False):
        seen.append(bf16)
        return torch.zeros(x_all.shape[0], 4)

    real = moe.ffn_fp8_prefill
    monkeypatch.setattr(
        moe,
        "ffn_fp8_prefill",
        lambda x_all, w, routing=None, keep=None, bf16=False: (
            fp32_ffn(x_all, w, routing, keep, bf16) if not bf16 else real(x_all, w, routing, keep, bf16)
        ),
    )
    monkeypatch.setattr(moe, "is_pc", lambda w: False)
    for kname, has_twin in (("fp8_prefill_ipz", False), ("fp8_prefill_ipr", True)):
        monkeypatch.setattr(moe, "PREFILL_KERNEL", kname)
        monkeypatch.setattr(moe, "shared_partial", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("twin path")))
        seen.clear()
        x = torch.zeros(1024, 4)
        if has_twin:
            with pytest.raises(RuntimeError, match="twin path"):
                moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
        else:
            out = moe.ffn_fp8_prefill(x, {"gate": None}, None, None, True)
            assert out.dtype == torch.bfloat16 and seen == [False]
