"""Ergo model configuration (``config.json`` of Amazon-FMR/Ergo, ``ErgoForCausalLM``).

Layer kinds follow transformers' ``ErgoConfig.__post_init__``: layer ``i`` is *global* (full causal attention, NoPE)
when ``(i + 1) % global_attention_every_n_layers == 0`` -> layers 3, 7, 11, ..., 63; every other layer is *local*
(sliding window of ``local_attention_window`` keys including the query itself, RoPE). Layers ``< num_dense_blocks``
(layer 0) have a dense ReLU^2 MLP, the rest a MoE.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL_DIR = os.environ.get("ERGO_MODEL_DIR", "/scratch/models/ergo/mxfp4")


@dataclass
class ErgoConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = math.sqrt(8.0)
    moe_routing_method: str = "sigmoid_topk"
    moe_load_balance_strategy: str = "deepseek"
    moe_expert_output_rms_norm: bool = True
    moe_latent_size: int = 0
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    bos_token_id: int = 2
    eos_token_id: int = 1
    pad_token_id: int = 0
    quant_method: str = ""            # "mxfp4" for Amazon-FMR/Ergo (routed experts only), "" for bf16
    model_dir: str = ""
    eos_token_ids: tuple = (1, 248)   # generation_config.json: <eos>, <ctrl100>
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict, model_dir: str = "") -> "ErgoConfig":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in known}
        kw["quant_method"] = (d.get("quantization_config") or {}).get("quant_method", "")
        kw["extra"] = {k: v for k, v in d.items() if k not in known}
        cfg = cls(**kw, model_dir=model_dir)
        cfg.validate()
        return cfg

    @classmethod
    def from_model_dir(cls, model_dir: str | os.PathLike | None = None) -> "ErgoConfig":
        d = Path(model_dir or DEFAULT_MODEL_DIR)
        cfg = cls.from_dict(json.loads((d / "config.json").read_text()), str(d))
        gen = d / "generation_config.json"
        if gen.exists():
            eos = json.loads(gen.read_text()).get("eos_token_id", cfg.eos_token_id)
            cfg.eos_token_ids = tuple(eos) if isinstance(eos, list) else (eos,)
        return cfg

    def validate(self):
        assert self.hidden_size == self.num_attention_heads * self.head_dim, "Ergo: head_dim = hidden / heads"
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.moe_routing_method == "sigmoid_topk", self.moe_routing_method
        assert self.moe_load_balance_strategy == "deepseek", self.moe_load_balance_strategy
        assert self.moe_expert_output_rms_norm, "the reference implements the expert output RMSNorm only"
        assert self.moe_latent_size == 0, "moe_latent_size != 0 is not implemented"
        assert self.head_dim % 2 == 0

    # ---- layer kinds
    def is_global(self, i: int) -> bool:
        return (i + 1) % self.global_attention_every_n_layers == 0

    def is_moe(self, i: int) -> bool:
        return i >= self.num_dense_blocks

    @property
    def global_layers(self) -> list:
        return [i for i in range(self.num_hidden_layers) if self.is_global(i)]

    @property
    def kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5

    def qk_scale(self, i: int) -> float:
        """Extra factor applied to both Q and K of global layers (sqrt(global_attention_scale)); 1 when unset."""
        if self.is_global(i) and self.global_attention_scale is not None:
            return float(self.global_attention_scale) ** 0.5
        return 1.0


def tiny_config(**kw) -> ErgoConfig:
    """A small Ergo for tests: 8 layers (globals 3, 7), 4 heads / 2 KV heads of 32, 16 experts top-4."""
    base = dict(vocab_size=512, hidden_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, first_dense_intermediate_size=256, num_dense_blocks=1, moe_intermediate_size=64,
                shared_intermediate_size=96, num_experts=16, num_experts_per_tok=4, local_attention_window=16,
                global_attention_every_n_layers=4, rms_norm_eps=1e-6, quant_method="mxfp4")
    base.update(kw)
    cfg = ErgoConfig(**base)
    cfg.validate()
    return cfg
