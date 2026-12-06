"""The EP decode kernel's variants pass the NKI compiler's verification (CPU, no device): the simulator accepts ops the
hardware lowering rejects (j290: `nl.mod` in tensor_scalar, a max reduction fused into a ScalarE activation)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")


@pytest.mark.parametrize("kw", [dict(), dict(wide_fin=True), dict(fp8_act=True), dict(wide_fin=True, fp8_act=True)],
                         ids=["plain", "wide", "fp8", "wide_fp8"])
def test_ep_decode_compiles(kw, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LIBTORCH_DISABLE_COMPILE_CACHE", "1")
    try:
        from libtorch_neuronx_lite.nki.nki_compile import compile_nki
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no NKI compile bridge: {e!r}")
    from merlin.serving.ergo.neuron.ops import moe, moe_device as MD
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    H, I, E, E_L, T = 8192, 4096, 256, 4, 4  # C1 B1: whole experts, 4 gathered rows (RC 16)
    g = torch.Generator().manual_seed(0)
    up, down = rand_fp8(g, E_L, H, I), rand_fp8(g, E_L, I, H)
    L = MD.ep_layer_weights(up, rand_pow2(g, E_L, I), down, rand_pow2(g, E_L, H), torch.ones(E, H),
                            torch.zeros(H, E, dtype=torch.bfloat16), torch.zeros(E), list(range(E_L)))
    assert L["lr"]
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    ids[:, 0] = 1
    tb = moe.ep_tables(ids, torch.rand(T, 8), L["local"], RC=E_L * T)
    args = dict(x_all=torch.zeros(T + 1, H, dtype=torch.bfloat16), up=L["up"], up_s2t=L["up_s2t"], down=L["down"],
                ds=L["ds"], nw=L["nw"], item_e=tb["item_e"], item_src=tb["item_src"], item_dst=tb["item_dst_tok"],
                n_iter=tb["n_iter"], row_tok=tb["row_tok"], row_w=tb["row_w"], row_slot=tb["row_slot"],
                allrows=True, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4, scratch_out=True,
                wide_fin=False)
    args.update(kw)
    r = compile_nki(moe_ep_decode, args, (2,))
    assert r.return_types[0][1] == (T, H)


def test_ep_decode_wide_fp8_neff_compiles():
    """wide_fin + fp8_act through neuronx-cc (BIR verification + backend: j292's double_row operand-stride rule is
    checked only there). Without a device, nki.jit compiles the NEFF and then fails importing the runtime."""
    import numpy as np  # noqa: F401
    import nki
    from nki.compiler._errors import NCCError
    from merlin.serving.ergo.neuron.ops import moe, moe_device as MD
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
    from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import bf, f8
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    H, I, E, E_L, T = 8192, 4096, 256, 4, 4
    g = torch.Generator().manual_seed(0)
    L = MD.ep_layer_weights(rand_fp8(g, E_L, H, I), rand_pow2(g, E_L, I), rand_fp8(g, E_L, I, H),
                            rand_pow2(g, E_L, H), torch.ones(E, H), torch.zeros(H, E, dtype=torch.bfloat16),
                            torch.zeros(E), list(range(E_L)))
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    ids[:, 0] = 1
    tb = moe.ep_tables(ids, torch.rand(T, 8), L["local"], RC=E_L * T)
    try:
        nki.jit(moe_ep_decode)[2](
            bf(torch.zeros(T + 1, H, dtype=torch.bfloat16)), f8(L["up"]), L["up_s2t"].numpy(), f8(L["down"]),
            L["ds"].numpy(), L["nw"].numpy(), tb["item_e"].numpy(), tb["item_src"].numpy(),
            tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(), tb["row_tok"].numpy(), tb["row_w"].numpy(),
            tb["row_slot"].numpy(), allrows=True, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192, nr_dn=4,
            wide_fin=True, fp8_act=True)
    except NCCError as e:
        pytest.fail(f"neuronx-cc rejected the kernel: {str(e)[:2000]}")
    except ImportError:
        pass  # compiled; no runtime on this host
    except RuntimeError as e:  # a device-less host may fail at load instead
        if "neuronx-cc" in str(e):
            raise


@pytest.mark.parametrize("T,ct", [(64, 2), (128, 1)])
def test_ep_decode_multi_tile_neff_compiles(T, ct):
    """The one-pass decode shapes (ERGO_MOE_DECODE_1PASS; C32 batched verify at 16 / 32 rows per group): RC 256 / 512
    compact rows (multi-tile epilogue with run-time tile skips), the EP layout's kwargs, through neuronx-cc (SBUF
    allocation, register trip counts)."""
    import nki
    from nki.compiler._errors import NCCError
    from merlin.serving.ergo.neuron.ops import moe, moe_device as MD
    from merlin.serving.ergo.neuron.ops.moe_ep_nki import moe_ep_decode
    from merlin.serving.ergo.neuron.tests.test_moe_ep_nki import bf, f8
    from merlin.serving.ergo.neuron.tests.test_moe_ffn_nki import rand_fp8, rand_pow2
    H, I, E, E_L = 8192, 4096, 256, 4
    g = torch.Generator().manual_seed(1)
    L = MD.ep_layer_weights(rand_fp8(g, E_L, H, I), rand_pow2(g, E_L, I), rand_fp8(g, E_L, I, H),
                            rand_pow2(g, E_L, H), torch.ones(E, H), torch.zeros(H, E, dtype=torch.bfloat16),
                            torch.zeros(E), list(range(E_L)))
    ids = torch.stack([torch.randperm(E, generator=g)[:8] for _ in range(T)])
    ids[:, :4] = torch.arange(4)
    tb = moe.ep_tables(ids, torch.rand(T, 8), L["local"], RC=E_L * T)
    try:
        nki.jit(moe_ep_decode)[2](
            bf(torch.zeros(T, H, dtype=torch.bfloat16)), f8(L["up"]), L["up_s2t"].numpy(), f8(L["down"]),
            L["ds"].numpy(), L["nw"].numpy(), tb["item_e"].numpy(), tb["item_src"].numpy(),
            tb["item_dst_tok"].numpy(), tb["n_iter"].numpy(), tb["row_tok"].numpy(), tb["row_w"].numpy(),
            tb["row_slot"].numpy(), allrows=True, x_pad=False, up_run=8192, nr_up=4, dn_qb=True, dn_run=8192,
            nr_dn=4, ctile=ct)
    except NCCError as e:
        pytest.fail(f"neuronx-cc rejected the kernel: {str(e)[:2000]}")
    except ImportError:
        pass  # compiled; no runtime on this host
    except RuntimeError as e:  # a device-less host may fail at load instead
        if "neuronx-cc" in str(e):
            raise
