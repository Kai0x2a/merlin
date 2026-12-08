"""Cosmos3-Nano backbone (``Cosmos3OmniTransformer``) configuration."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Cosmos3Config:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 36
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    rope_axes_dim: tuple[int, int, int] = (24, 20, 20)
    latent_channel: int = 48
    latent_patch_size: int = 2
    patch_latent_dim: int = 192
    sound_dim: int | None = 64
    action_dim: int | None = 64
    num_embodiment_domains: int = 32
    timestep_scale: float = 0.001
    time_proj_dim: int = 256
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def check(self) -> None:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert sum(self.rope_axes_dim) * 2 == self.head_dim, (self.rope_axes_dim, self.head_dim)
        assert self.patch_latent_dim == self.latent_channel * self.latent_patch_size**2

    def tp_ok(self, tp: int) -> bool:
        return (
            self.num_attention_heads % tp == 0
            and self.num_key_value_heads % tp == 0
            and self.intermediate_size % tp == 0
            and self.vocab_size % tp == 0
        )

    @classmethod
    def from_json(cls, path: str) -> "Cosmos3Config":
        """``path``: the checkpoint root (reads ``transformer/config.json``) or a config file."""
        if os.path.isdir(path):
            path = os.path.join(path, "transformer", "config.json")
        with open(path) as f:
            c = json.load(f)
        if c.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"hidden_act={c.get('hidden_act')!r} (only the Qwen3 silu backbone)")
        if not c.get("qk_norm_for_text", True) or c.get("use_und_k_norm_for_gen", False):
            raise NotImplementedError("only qk_norm_for_text=True, use_und_k_norm_for_gen=False")
        axes = c.get("rope_axes_dim") or (c.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20])
        cfg = cls(
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c["num_key_value_heads"],
            head_dim=c["head_dim"],
            num_hidden_layers=c["num_hidden_layers"],
            vocab_size=c["vocab_size"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=float(c["rope_theta"]),
            rope_axes_dim=tuple(axes),
            latent_channel=c["latent_channel"],
            latent_patch_size=c["latent_patch_size"],
            patch_latent_dim=c["patch_latent_dim"],
            sound_dim=c.get("sound_dim") if c.get("sound_gen", False) else None,
            action_dim=c.get("action_dim") if c.get("action_gen", False) else None,
            num_embodiment_domains=c.get("num_embodiment_domains", 32),
            timestep_scale=c.get("timestep_scale", 0.001),
            extra={k: c[k] for k in ("base_fps", "enable_fps_modulation", "unified_3d_mrope_temporal_modality_margin",
                                     "unified_3d_mrope_reset_spatial_ids") if k in c},
        )
        cfg.check()
        return cfg

    @classmethod
    def tiny(cls, **kw) -> "Cosmos3Config":
        """A few-MB config with the real head geometry ratios, for CPU tests."""
        base = dict(
            hidden_size=64, intermediate_size=96, num_attention_heads=8, num_key_value_heads=4, head_dim=16,
            num_hidden_layers=3, vocab_size=256, rope_axes_dim=(4, 2, 2), latent_channel=4, latent_patch_size=2,
            patch_latent_dim=16, sound_dim=8, action_dim=8, num_embodiment_domains=4, rope_theta=10000.0,
        )
        base.update(kw)
        cfg = cls(**base)
        cfg.check()
        return cfg

    def diffusers_kwargs(self) -> dict:
        """Constructor kwargs for ``diffusers.Cosmos3OmniTransformer`` with this geometry."""
        d = asdict(self)
        return dict(
            hidden_size=d["hidden_size"], intermediate_size=d["intermediate_size"],
            num_attention_heads=d["num_attention_heads"], num_key_value_heads=d["num_key_value_heads"],
            head_dim=d["head_dim"], num_hidden_layers=d["num_hidden_layers"], vocab_size=d["vocab_size"],
            rms_norm_eps=d["rms_norm_eps"], rope_theta=d["rope_theta"], rope_axes_dim=list(d["rope_axes_dim"]),
            latent_channel=d["latent_channel"], latent_patch_size=d["latent_patch_size"],
            patch_latent_dim=d["patch_latent_dim"], sound_dim=d["sound_dim"], sound_gen=d["sound_dim"] is not None,
            action_dim=d["action_dim"], action_gen=d["action_dim"] is not None,
            num_embodiment_domains=d["num_embodiment_domains"], timestep_scale=d["timestep_scale"],
        )
