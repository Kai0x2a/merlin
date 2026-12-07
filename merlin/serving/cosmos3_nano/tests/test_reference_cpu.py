"""Tier-1 CPU tests: tiny synthetic configs, no checkpoint, no Neuron SDK.

The diffusers parity tests run when ``diffusers`` (>= 0.43, with ``Cosmos3OmniTransformer``) is installed and
are skipped otherwise; the rest need only torch.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model import core as C  # noqa: E402
from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni  # noqa: E402
from merlin.serving.cosmos3_nano.model.weights import GEN, UND, Source, load_path  # noqa: E402


def _rand_sd(cfg: Cosmos3Config, seed=0) -> dict:
    """Random state dict with diffusers key names (norm weights away from 1 so they matter)."""
    g = torch.Generator().manual_seed(seed)
    H, inter, V, hd = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, cfg.head_dim

    def r(*s, scale=0.08):
        return torch.randn(*s, generator=g) * scale

    def nw(n):
        return 1.0 + 0.2 * torch.randn(n, generator=g)

    sd = {"embed_tokens.weight": r(V, H, scale=1.0), "lm_head.weight": r(V, H), "norm.weight": nw(H),
          "norm_moe_gen.weight": nw(H), "proj_in.weight": r(H, cfg.patch_latent_dim), "proj_in.bias": r(H),
          "proj_out.weight": r(cfg.patch_latent_dim, H), "proj_out.bias": r(cfg.patch_latent_dim),
          "time_embedder.linear_1.weight": r(H, 256), "time_embedder.linear_1.bias": r(H),
          "time_embedder.linear_2.weight": r(H, H), "time_embedder.linear_2.bias": r(H)}
    if cfg.sound_dim:
        sd.update({"audio_proj_in.weight": r(H, cfg.sound_dim), "audio_proj_in.bias": r(H),
                   "audio_proj_out.weight": r(cfg.sound_dim, H), "audio_proj_out.bias": r(cfg.sound_dim),
                   "audio_modality_embed": r(H)})
    if cfg.action_dim:
        D, A = cfg.num_embodiment_domains, cfg.action_dim
        sd.update({"action_proj_in.fc.weight": r(D, H * A), "action_proj_in.bias.weight": r(D, H),
                   "action_proj_out.fc.weight": r(D, A * H), "action_proj_out.bias.weight": r(D, A),
                   "action_modality_embed": r(H)})
    for i in range(cfg.num_hidden_layers):
        for names in (UND, GEN):
            for f, k in names.items():
                key = f"layers.{i}.{k}.weight"
                if f in ("ln1", "ln2"):
                    sd[key] = nw(H)
                elif f in ("qn", "kn"):
                    sd[key] = nw(hd)
                elif f == "wq":
                    sd[key] = r(cfg.q_dim, H)
                elif f in ("wk", "wv"):
                    sd[key] = r(cfg.kv_dim, H)
                elif f == "wo":
                    sd[key] = r(H, cfg.q_dim)
                elif f in ("wg", "wu"):
                    sd[key] = r(inter, H)
                else:
                    sd[key] = r(H, inter)
    return sd


def _inputs(cfg: Cosmos3Config, U=7, T=2, Hl=5, Wl=6, sound=4, action=3, seed=1, fps_float=True):
    """A packed joint sequence like Cosmos3OmniPipeline builds: [text | vision | sound | action]."""
    g = torch.Generator().manual_seed(seed)
    p = cfg.latent_patch_size
    hp, wp = -(-Hl // p), -(-Wl // p)
    nv = T * hp * wp
    S = U + nv + sound + action
    pos_text = torch.arange(U, dtype=torch.float32)[None].expand(3, -1)
    t = (torch.arange(T, dtype=torch.float32) * (1.5 if fps_float else 1.0) + U).repeat_interleave(hp * wp)
    hh = torch.arange(hp).view(1, -1, 1).expand(T, -1, wp).flatten().float()
    ww = torch.arange(wp).view(1, 1, -1).expand(T, hp, -1).flatten().float()
    pos_vis = torch.stack([t, hh, ww])
    rest = torch.arange(sound + action, dtype=torch.float32)[None].expand(3, -1) + U + 2 * T
    position_ids = torch.cat([pos_text, pos_vis, rest], 1)
    a = U + nv
    kw = dict(
        input_ids=torch.randint(0, cfg.vocab_size, (U,), generator=g),
        text_indexes=torch.arange(U),
        position_ids=position_ids,
        und_len=U,
        sequence_length=S,
        vision_tokens=[torch.randn(1, cfg.latent_channel, T, Hl, Wl, generator=g).to(torch.bfloat16)],
        vision_token_shapes=[(T, hp, wp)],
        vision_sequence_indexes=torch.arange(U, a),
        vision_noisy_frame_indexes=[torch.arange(1, T)],  # frame 0 is a clean conditioning frame
        vision_timesteps=torch.full(((T - 1) * hp * wp,), 731.0),
    )
    kw["vision_mse_loss_indexes"] = torch.arange(U + hp * wp, a)
    if sound:
        kw.update(sound_tokens=[torch.randn(cfg.sound_dim, sound, generator=g).to(torch.bfloat16)],
                  sound_token_shapes=[(sound, 1, 1)], sound_sequence_indexes=torch.arange(a, a + sound),
                  sound_mse_loss_indexes=torch.arange(a, a + sound), sound_timesteps=torch.full((sound,), 731.0),
                  sound_noisy_frame_indexes=[torch.arange(sound)])
    if action:
        b = a + sound
        kw.update(action_tokens=[torch.randn(action, cfg.action_dim, generator=g).to(torch.bfloat16)],
                  action_token_shapes=[(action, 1, 1)], action_sequence_indexes=torch.arange(b, b + action),
                  action_mse_loss_indexes=torch.arange(b, b + action),
                  action_timesteps=torch.full((action,), 731.0), action_noisy_frame_indexes=[torch.arange(action)],
                  action_domain_ids=[torch.tensor(2)])
    return kw


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


# ---------------------------------------------------------------------------------------------- pure math


def test_mrope_text_equals_1d_rope():
    """All three axes equal (text) -> interleaved mRoPE is plain 1-D RoPE."""
    cos, sin = C.mrope_cos_sin(torch.arange(40), 16, 10000.0, (4, 2, 2), torch.float32)
    inv = C.rope_inv_freq(16, 10000.0)
    f = torch.arange(40).float()[:, None] * inv[None]
    e = torch.cat([f, f], -1)
    assert torch.allclose(cos, e.cos()) and torch.allclose(sin, e.sin())


def test_attend_matches_sdpa_gqa():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(9, 8, 16, generator=g), torch.randn(12, 2, 16, generator=g),
               torch.randn(12, 2, 16, generator=g))
    mask = C.causal_mask(9, 3)
    o = C.attend(q, k, v, mask)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], attn_mask=mask, enable_gqa=True)
    assert torch.allclose(o, ref[0].transpose(0, 1).reshape(9, -1), atol=1e-5)


def test_tp_shards_sum_to_full_layer():
    """Splitting heads / FFN over 4 ranks and summing the row-parallel partials reproduces TP=1 (FP32)."""
    cfg = Cosmos3Config.tiny()
    src = Source(_rand_sd(cfg))
    tp = 4
    g = torch.Generator().manual_seed(3)
    x = torch.randn(10, cfg.hidden_size, generator=g)
    cos, sin = C.mrope_cos_sin(torch.arange(10), cfg.head_dim, cfg.rope_theta, cfg.rope_axes_dim, torch.float32)
    full = load_path(src, cfg, 1, UND, torch.float32)
    ref, k_ref, _ = C.und_layer(x, full, cos, sin, cfg.head_dim, cfg.rms_norm_eps)

    # emulate the all-reduce: run all ranks "in lockstep" by summing partials explicitly
    shards = [load_path(src, cfg, 1, UND, torch.float32, tp=tp, rank=r) for r in range(tp)]
    qkv = [C.project_qkv(x, w, cos, sin, cfg.head_dim, cfg.rms_norm_eps) for w in shards]
    att = [C.attend(q, k, v, C.causal_mask(10, 0)) for q, k, v in qkv]
    x1 = x + sum(a @ w.wo for a, w in zip(att, shards))
    hmid = C.rmsnorm(x1, shards[0].ln2, cfg.rms_norm_eps)
    out = x1 + sum(C.mlp(hmid, w) for w in shards)
    assert _rel(out, ref) < 1e-5
    assert _rel(torch.cat([q[1] for q in qkv], 1), k_ref) < 1e-6


def test_und_kv_cache_decode_equals_full_prefill():
    cfg = Cosmos3Config.tiny()
    m = Cosmos3Omni.from_state_dict(cfg, _rand_sd(cfg), dtype=torch.float32)
    ids = torch.randint(0, cfg.vocab_size, (11,), generator=torch.Generator().manual_seed(5))
    x = m.heads.embed[ids]
    cos, sin = m.rope(torch.arange(11))
    h_full, kv_full = m.backbone.und(x, cos, sin)
    h_a, kv = m.backbone.und(x[:6], cos[:6], sin[:6])
    hs = [h_a]
    for i in range(6, 11):
        h_i, kv = m.backbone.und(x[i:i + 1], cos[i:i + 1], sin[i:i + 1], past=kv)
        hs.append(h_i)
    assert _rel(torch.cat(hs), h_full) < 1e-5
    assert all(_rel(a[0], b[0]) < 1e-5 for a, b in zip(kv, kv_full))


def test_generate_greedy_matches_recompute():
    cfg = Cosmos3Config.tiny()
    m = Cosmos3Omni.from_state_dict(cfg, _rand_sd(cfg), dtype=torch.float32)
    prompt = [3, 17, 99, 4, 250]
    out = m.generate_greedy(prompt, 6)
    seq = list(prompt)
    for _ in range(6):  # no cache: full prefill each step
        x = m.heads.embed[torch.tensor(seq)]
        cos, sin = m.rope(torch.arange(len(seq)))
        h, _ = m.backbone.und(x, cos, sin)
        seq.append(int(m.logits(h[-1:]).argmax(-1)))
    assert out == seq[len(prompt):]


def test_und_cache_reuse_is_exact():
    cfg = Cosmos3Config.tiny()
    sd = _rand_sd(cfg)
    m0 = Cosmos3Omni.from_state_dict(cfg, sd)
    m1 = Cosmos3Omni.from_state_dict(cfg, sd, cache_und=True)
    kw = _inputs(cfg)
    a = m0(**kw)
    m1(**kw)
    kw2 = dict(kw, vision_timesteps=kw["vision_timesteps"] * 0.5,
               vision_tokens=[kw["vision_tokens"][0] * 0.7])
    b = m1(**kw2)
    c = m0(**kw2)
    assert m1.stats == {"und_runs": 1, "und_hits": 1}
    assert torch.equal(b.sample[0], c.sample[0]) and torch.equal(b.action[0], c.action[0])
    assert not torch.equal(a.sample[0], b.sample[0])


# ---------------------------------------------------------------------------------------------- diffusers parity


def _diffusers_model(cfg, sd, dtype):
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "Cosmos3OmniTransformer"):
        pytest.skip("diffusers without Cosmos3OmniTransformer")
    m = diffusers.Cosmos3OmniTransformer(**cfg.diffusers_kwargs())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and not [k for k in missing if "rotary" not in k], (missing, unexpected)
    return m.to(dtype).eval()


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5), (torch.bfloat16, 2.5e-2)])
def test_forward_matches_diffusers(dtype, tol):
    cfg = Cosmos3Config.tiny()
    sd = _rand_sd(cfg)
    ref = _diffusers_model(cfg, sd, dtype)
    if dtype == torch.float32:
        ref.time_embedder.float()
    ref.time_embedder.float()  # diffusers keeps time_embedder in FP32 (_keep_in_fp32_modules)
    ours = Cosmos3Omni.from_state_dict(cfg, sd, dtype=dtype, cache_und=True)
    for seed in (1, 2):
        kw = _inputs(cfg, seed=seed)
        if dtype == torch.float32:
            kw["vision_tokens"] = [t.float() for t in kw["vision_tokens"]]
            kw["sound_tokens"] = [t.float() for t in kw["sound_tokens"]]
            kw["action_tokens"] = [t.float() for t in kw["action_tokens"]]
        with torch.no_grad():
            want = ref(**kw, return_dict=False)
        got = ours(**kw, return_dict=False)
        for w, o in zip(want, got):
            assert w is not None and o is not None
            assert _rel(o[0], w[0]) < tol, (_rel(o[0], w[0]), dtype)


def test_und_hidden_matches_diffusers_text_path():
    """The AR path's last hidden state equals the und half of diffusers' decoder stack (FP32)."""
    cfg = Cosmos3Config.tiny()
    sd = _rand_sd(cfg)
    ref = _diffusers_model(cfg, sd, torch.float32)
    ours = Cosmos3Omni.from_state_dict(cfg, sd, dtype=torch.float32)
    kw = _inputs(cfg, sound=0, action=0)
    U = kw["und_len"]
    pos = kw["position_ids"]
    with torch.no_grad():
        x = ref.embed_tokens(kw["input_ids"])
        cos, sin = ref.rotary_emb(pos.unsqueeze(1), x.device, x.dtype)
        cos, sin = cos.squeeze(0), sin.squeeze(0)
        S = kw["sequence_length"]
        gen = torch.zeros(S - U, cfg.hidden_size)
        und_out, _ = ref._run_decoder_stack(x, gen, (cos[:U], sin[:U], cos[U:], sin[U:]))
    h, _ = ours.backbone.und(ours.heads.embed[kw["input_ids"]], *ours.rope(pos[:, :U]))
    h = C.rmsnorm(h, ours.heads.norm_und, cfg.rms_norm_eps)
    assert _rel(h, und_out) < 2e-5
