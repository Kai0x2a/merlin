"""Random-weight Ergo checkpoints with the exact tensor names, dtypes and layouts of Amazon-FMR/Ergo (MXFP4 routed
experts), for tests and for building against before the real weights are present.

    python -m merlin.serving.ergo.reference.synthetic --out /tmp/tiny-ergo            # tiny_config()
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from . import mxfp4
from .config import ErgoConfig, tiny_config


def make_tensors(cfg: ErgoConfig, seed: int = 0, scale: float = 1.0) -> dict:
    g = torch.Generator().manual_seed(seed)

    def rn(*shape, std):
        return torch.randn(*shape, generator=g) * std * scale

    def bf(*shape, std):
        return rn(*shape, std=std).to(torch.bfloat16)

    def near1(*shape):
        return (1.0 + 0.1 * torch.randn(*shape, generator=g)).float()

    H, D, Hq, Hkv, V, E = (cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads,
                           cfg.vocab_size, cfg.num_experts)
    t = {"tok_embeddings.weight": rn(V, H, std=1.0).float(), "norm.weight": near1(H),
         "output.weight": bf(V, H, std=H ** -0.5)}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        t[p + "attention.wqkv.weight"] = bf((Hq + 2 * Hkv) * D, H, std=H ** -0.5)
        t[p + "attention.wo.weight"] = bf(H, Hq * D, std=(Hq * D) ** -0.5)
        t[p + "attention.q_norm.weight"] = near1(D)
        t[p + "attention.k_norm.weight"] = near1(D)
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            t[p + n + ".weight"] = near1(H)
        t[p + "post_attention_residual.scale"] = rn(H, std=1.0).float()
        t[p + "post_ffn_residual.scale"] = rn(H, std=1.0).float()
        f = p + "feed_forward."
        if not cfg.is_moe(i):
            Fd = cfg.first_dense_intermediate_size
            t[f + "up.weight"] = bf(Fd, H, std=H ** -0.5)
            t[f + "down.weight"] = bf(H, Fd, std=Fd ** -0.5)
            continue
        I, Fs = cfg.moe_intermediate_size, cfg.shared_intermediate_size
        t[f + "gate_kernel"] = bf(H, E, std=H ** -0.5)
        t[f + "router_bias"] = rn(E, std=0.1).float()
        t[f + "shared_up_proj"] = bf(H, Fs, std=H ** -0.5)
        t[f + "shared_down_proj"] = bf(Fs, H, std=Fs ** -0.5)
        t[f + "shared_expert_output_norm.scale"] = near1(H)
        t[f + "expert_output_norm.scale"] = near1(E, H)
        ups, ds = [], []
        for e in range(E):
            ups.append(mxfp4.quantize_ref(rn(I, H, std=H ** -0.5)))
            ds.append(mxfp4.quantize_ref(rn(H, I, std=I ** -0.5)))
        t[f + "up_proj"] = torch.stack([u[0] for u in ups])
        t[f + "up_proj_scale"] = torch.stack([u[1] for u in ups])
        t[f + "down_proj"] = torch.stack([d[0] for d in ds])
        t[f + "down_proj_scale"] = torch.stack([d[1] for d in ds])
    return t


def config_json(cfg: ErgoConfig) -> dict:
    d = {k: v for k, v in dataclasses.asdict(cfg).items()
         if k not in ("quant_method", "model_dir", "eos_token_ids", "extra")}
    d["architectures"] = ["ErgoForCausalLM"]
    d["model_type"] = "ergo"
    if cfg.quant_method:
        d["quantization_config"] = {"quant_method": cfg.quant_method}
    return d


def write_checkpoint(out, cfg: ErgoConfig | None = None, seed: int = 0, shards: int = 2) -> Path:
    """Writes config.json, generation_config.json, model-0000k-of-0000n.safetensors + index. Returns the dir."""
    from safetensors.torch import save_file

    cfg = cfg or tiny_config()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tensors = make_tensors(cfg, seed)
    names = sorted(tensors)
    wm = {}
    for s in range(shards):
        part = names[s::shards]
        fn = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        save_file({k: tensors[k].contiguous() for k in part}, str(out / fn), metadata={"format": "pt"})
        wm.update({k: fn for k in part})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=1))
    (out / "config.json").write_text(json.dumps(config_json(cfg), indent=1))
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": list(cfg.eos_token_ids)}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(write_checkpoint(a.out, seed=a.seed))


if __name__ == "__main__":
    main()
