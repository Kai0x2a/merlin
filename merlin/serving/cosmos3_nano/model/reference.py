"""Self-contained PyTorch reference of ``Cosmos3OmniTransformer`` (CPU, any dtype).

``Cosmos3Omni.forward`` takes the same arguments and returns the same per-modality predictions as
``diffusers.Cosmos3OmniTransformer.forward``, so it can stand in for it inside ``Cosmos3OmniPipeline``.
The decoder stack is a pluggable ``backbone`` (this module's ``RefBackbone`` on CPU, the TP engine on
Neuron) with two calls:

  und(x_und, cos, sin)          -> (h_und [U, H] before the final norm, kv: per layer (k, v))
  gen(x_gen, cos, sin, kv)      -> h_gen [N, H] before the final norm

With ``cache_und=True`` the und K/V of a prompt are computed once and reused by every later step whose
text prefix is identical (in diffusers every denoising step and CFG pass recomputes them).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import torch

from . import core as C
from . import packing as P
from .config import Cosmos3Config
from .weights import GEN, UND, Heads, Source, load_heads, load_path


class RefBackbone:
    def __init__(self, cfg: Cosmos3Config, und_w: list[C.PathW], gen_w: list[C.PathW]):
        self.cfg, self.und_w, self.gen_w = cfg, und_w, gen_w

    @classmethod
    def load(cls, cfg: Cosmos3Config, src: Source, dtype=C.BF16, layers: int | None = None) -> "RefBackbone":
        n = cfg.num_hidden_layers if layers is None else layers
        return cls(cfg, [load_path(src, cfg, i, UND, dtype) for i in range(n)],
                   [load_path(src, cfg, i, GEN, dtype) for i in range(n)])

    def und(self, x, cos, sin, past=None):
        hd, eps = self.cfg.head_dim, self.cfg.rms_norm_eps
        kv = []
        for i, w in enumerate(self.und_w):
            pk, pv = (None, None) if past is None else past[i]
            x, k, v = C.und_layer(x, w, cos, sin, hd, eps, pk, pv)
            kv.append((k if pk is None else torch.cat([pk, k], 0), v if pv is None else torch.cat([pv, v], 0)))
        return x, kv

    def gen(self, x, cos, sin, kv, key_mask=None):
        hd, eps = self.cfg.head_dim, self.cfg.rms_norm_eps
        for w, (k, v) in zip(self.gen_w, kv):
            x = C.gen_layer(x, w, cos, sin, hd, eps, k, v, key_mask)
        return x


class Cosmos3Omni:
    def __init__(self, cfg: Cosmos3Config, heads: Heads, backbone, cache_und: bool = False, und_slots: int = 4):
        self.cfg, self.heads, self.backbone = cfg, heads, backbone
        self.cache_und, self.und_slots = cache_und, und_slots
        self._und_cache: OrderedDict[str, object] = OrderedDict()  # LRU, same policy as the device K/V slots
        self.stats = {"und_runs": 0, "und_hits": 0}

    @classmethod
    def from_pretrained(cls, path: str, dtype=C.BF16, layers: int | None = None, cache_und=False) -> "Cosmos3Omni":
        cfg = Cosmos3Config.from_json(path)
        src = Source(path)
        return cls(cfg, load_heads(src, cfg, dtype), RefBackbone.load(cfg, src, dtype, layers), cache_und)

    @classmethod
    def from_state_dict(cls, cfg: Cosmos3Config, sd: dict, dtype=C.BF16, cache_und=False) -> "Cosmos3Omni":
        src = Source(sd)
        return cls(cfg, load_heads(src, cfg, dtype), RefBackbone.load(cfg, src, dtype), cache_und)

    # ------------------------------------------------------------------ pieces
    @property
    def dtype(self):
        return self.heads.embed.dtype

    def rope(self, position_ids: torch.Tensor):
        c = self.cfg
        return C.mrope_cos_sin(position_ids, c.head_dim, c.rope_theta, c.rope_axes_dim, self.dtype)

    def time_embed(self, t: torch.Tensor) -> torch.Tensor:
        h = self.heads
        e = C.timestep_embedding(t * self.cfg.timestep_scale, self.cfg.time_proj_dim)
        e = torch.nn.functional.silu(e @ h.time1_w + h.time1_b) @ h.time2_w + h.time2_b
        return e.to(self.dtype)

    def logits(self, h_und: torch.Tensor) -> torch.Tensor:
        return C.rmsnorm(h_und, self.heads.norm_und, self.cfg.rms_norm_eps) @ self.heads.lm_head

    def _und_key(self, input_ids, text_indexes, position_ids, und_len) -> str:
        hs = hashlib.sha1()
        for t in (input_ids, text_indexes, position_ids[..., :und_len]):
            hs.update(t.detach().cpu().contiguous().numpy().tobytes())
        hs.update(str(und_len).encode())
        return hs.hexdigest()

    # ------------------------------------------------------------------ autoregressive (Reasoner) path
    @torch.no_grad()
    def generate_greedy(self, ids: list[int], max_new: int, eos: tuple[int, ...] = ()) -> list[int]:
        """Text-only greedy decoding through the und tower with a KV cache (positions 0..)."""
        x = self.heads.embed[torch.tensor(ids)]
        pos = torch.arange(len(ids))
        cos, sin = self.rope(pos)
        h, kv = self.backbone.und(x, cos, sin)
        out = []
        for _ in range(max_new):
            tok = int(self.logits(h[-1:]).float().argmax(-1))
            out.append(tok)
            if tok in eos:
                break
            p = torch.tensor([len(ids) + len(out) - 1])
            cos, sin = self.rope(p)
            h, kv = self.backbone.und(self.heads.embed[torch.tensor([tok])], cos, sin, past=kv)
        return out

    # ------------------------------------------------------------------ diffusers-compatible step
    @torch.no_grad()
    def forward(self, input_ids, text_indexes, position_ids, und_len, sequence_length, vision_tokens,
                vision_token_shapes, vision_sequence_indexes, vision_mse_loss_indexes, vision_timesteps,
                vision_noisy_frame_indexes, sound_tokens=None, sound_token_shapes=None, sound_sequence_indexes=None,
                sound_mse_loss_indexes=None, sound_timesteps=None, sound_noisy_frame_indexes=None,
                action_tokens=None, action_token_shapes=None, action_sequence_indexes=None,
                action_mse_loss_indexes=None, action_timesteps=None, action_noisy_frame_indexes=None,
                action_domain_ids=None, return_dict=True):
        cfg, h = self.cfg, self.heads
        dt = self.dtype
        has_sound = sound_tokens is not None and sound_sequence_indexes is not None
        has_action = action_tokens is not None and action_sequence_indexes is not None

        hidden = torch.zeros((sequence_length, cfg.hidden_size), dtype=dt)
        hidden[text_indexes] = h.embed[input_ids]

        pv, orig_shapes = P.patchify(vision_tokens, cfg.latent_patch_size, cfg.latent_channel)
        pv = pv.to(dt) @ h.proj_in_w + h.proj_in_b
        pv = P.add_timestep_embeds(pv, self.time_embed(vision_timesteps), vision_noisy_frame_indexes,
                                   vision_token_shapes)
        hidden[vision_sequence_indexes] = pv

        if has_sound:
            ps = P.pack_sound(sound_tokens, sound_token_shapes).to(dt)
            ps = ps @ h.extra["audio_proj_in.weight"].t() + h.extra["audio_proj_in.bias"] + h.extra[
                "audio_modality_embed"]
            ps = P.add_timestep_embeds(ps, self.time_embed(sound_timesteps), sound_noisy_frame_indexes,
                                       sound_token_shapes)
            hidden[sound_sequence_indexes] = ps

        if has_action:
            pa, dom = P.pack_action(action_tokens, action_token_shapes, action_domain_ids)
            pa = P.domain_linear(pa.to(dt), h.extra["action_proj_in.fc.weight"], h.extra["action_proj_in.bias.weight"],
                                 dom, cfg.action_dim, cfg.hidden_size) + h.extra["action_modality_embed"]
            if action_mse_loss_indexes.numel() > 0:
                pa = P.add_timestep_embeds(pa, self.time_embed(action_timesteps), action_noisy_frame_indexes,
                                           action_token_shapes)
            hidden[action_sequence_indexes] = pa

        cos, sin = self.rope(position_ids)

        kv = None
        key = None
        if self.cache_und:
            key = self._und_key(input_ids, text_indexes, position_ids, und_len)
            kv = self._und_cache.get(key)
        if kv is None:
            _, kv = self.backbone.und(hidden[:und_len], cos[:und_len], sin[:und_len])
            self.stats["und_runs"] += 1
            if key is not None:
                self._und_cache[key] = kv
                while len(self._und_cache) > self.und_slots:
                    self._und_cache.popitem(last=False)
        else:
            self._und_cache.move_to_end(key)
            self.stats["und_hits"] += 1
        h_gen = self.backbone.gen(hidden[und_len:], cos[und_len:], sin[und_len:], kv)
        h_gen = C.rmsnorm(h_gen, h.norm_gen, cfg.rms_norm_eps)

        def rows(idx):  # joint-sequence indexes -> gen rows (every prediction index is in the gen part)
            assert int(idx.min()) >= und_len if idx.numel() else True
            return h_gen[idx - und_len]

        preds_v = rows(vision_mse_loss_indexes) @ h.proj_out_w + h.proj_out_b
        preds_vision = P.unpatchify(preds_v, vision_token_shapes, vision_noisy_frame_indexes, orig_shapes,
                                    cfg.latent_patch_size, cfg.latent_channel)
        preds_sound = None
        if has_sound:
            ps = rows(sound_mse_loss_indexes) @ h.extra["audio_proj_out.weight"].t() + h.extra["audio_proj_out.bias"]
            preds_sound = P.unpack_sound(ps, sound_token_shapes, sound_noisy_frame_indexes, cfg.sound_dim)
        preds_action = None
        if has_action:
            dom = torch.cat([d.reshape(1).expand(len(n))
                             for d, n in zip(action_domain_ids, action_noisy_frame_indexes)])
            pa = P.domain_linear(rows(action_mse_loss_indexes), h.extra["action_proj_out.fc.weight"],
                                 h.extra["action_proj_out.bias.weight"], dom, cfg.hidden_size, cfg.action_dim)
            preds_action = P.unpack_action(pa, action_token_shapes, action_noisy_frame_indexes, cfg.action_dim)
        if not return_dict:
            return preds_vision, preds_sound, preds_action
        from types import SimpleNamespace

        return SimpleNamespace(sample=preds_vision, sound=preds_sound, action=preds_action)

    __call__ = forward
