"""Host-side token packing for the joint sequence (vision patchify, sound/action packing), as diffusers does it."""

from __future__ import annotations

import math

import torch


def patchify(latents: list[torch.Tensor], p: int, c: int) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """[1, C, T, H, W] latents -> packed [sum T*h*w, p*p*C] (t, h, w, p, q, c order), original (T, H, W)."""
    packed, shapes = [], []
    for lat in latents:
        lat = lat.squeeze(0)
        _, t, h, w = lat.shape
        shapes.append((t, h, w))
        hp, wp = -(-h // p) * p, -(-w // p) * p
        if (hp, wp) != (h, w):
            pad = lat.new_zeros((c, t, hp, wp))
            pad[:, :, :h, :w] = lat
            lat = pad
        lat = lat.reshape(c, t, hp // p, p, wp // p, p)
        packed.append(torch.einsum("cthpwq->thwpqc", lat).reshape(-1, p * p * c))
    return torch.cat(packed, 0), shapes


def unpatchify(preds: torch.Tensor, token_shapes, noisy_frames, orig_shapes, p: int, c: int) -> list[torch.Tensor]:
    out, start = [], 0
    for tshape, noisy, (_, h, w) in zip(token_shapes, noisy_frames, orig_shapes):
        hp, wp = -(-h // p), -(-w // p)
        res = preds.new_zeros((c, tshape[0], h, w))
        n = len(noisy) * hp * wp
        if n > 0:
            x = preds[start:start + n].reshape(len(noisy), hp, wp, p, p, c)
            x = torch.einsum("thwpqc->cthpwq", x).reshape(c, len(noisy), hp * p, wp * p)[:, :, :h, :w]
            res[:, noisy] = x
            start += n
        out.append(res.unsqueeze(0))
    return out


def noisy_token_index(noisy_frames: list[torch.Tensor], token_shapes) -> torch.Tensor:
    """Flat indexes (into the packed modality tokens) of every token of every noisy frame."""
    idx, start = [], 0
    for noisy, shape in zip(noisy_frames, token_shapes):
        sp = math.prod(shape[1:])
        offs = (noisy * sp).unsqueeze(-1) + torch.arange(sp, device=noisy.device) + start
        idx.append(offs.flatten())
        start += shape[0] * sp
    return torch.cat(idx, 0)


def add_timestep_embeds(tokens: torch.Tensor, embeds: torch.Tensor, noisy_frames, token_shapes) -> torch.Tensor:
    idx = noisy_token_index(noisy_frames, token_shapes).unsqueeze(-1).expand(-1, tokens.shape[1])
    return tokens.scatter_add(0, idx, embeds)


def pack_sound(sound: list[torch.Tensor], shapes) -> torch.Tensor:
    return torch.cat([s[:, :sh[0]].permute(1, 0) for s, sh in zip(sound, shapes)], 0)


def unpack_sound(preds: torch.Tensor, shapes, noisy_frames, dim: int) -> list[torch.Tensor]:
    out, start = [], 0
    for sh, noisy in zip(shapes, noisy_frames):
        o = preds.new_zeros((dim, sh[0]))
        if len(noisy):
            o[:, noisy] = preds[start:start + len(noisy)].T
            start += len(noisy)
        out.append(o)
    return out


def pack_action(action: list[torch.Tensor], shapes, domain_ids) -> tuple[torch.Tensor, torch.Tensor]:
    packed, dom = [], []
    for a, sh, d in zip(action, shapes, domain_ids):
        packed.append(a[:sh[0]])
        dom.append(d.reshape(1).expand(sh[0]))
    return torch.cat(packed, 0), torch.cat(dom, 0)


def unpack_action(preds: torch.Tensor, shapes, noisy_frames, dim: int) -> list[torch.Tensor]:
    out, start = [], 0
    for sh, noisy in zip(shapes, noisy_frames):
        o = preds.new_zeros((sh[0], dim))
        if len(noisy):
            o[noisy] = preds[start:start + len(noisy)]
            start += len(noisy)
        out.append(o)
    return out


def domain_linear(x: torch.Tensor, fc: torch.Tensor, bias: torch.Tensor, domain: torch.Tensor,
                  n_in: int, n_out: int) -> torch.Tensor:
    """``DomainAwareLinear``: per-token weight fc[domain].view(n_in, n_out)."""
    d = domain.to(device=x.device, dtype=torch.long).reshape(-1)
    w = fc[d].view(d.shape[0], n_in, n_out)
    return torch.bmm(x.unsqueeze(1), w).squeeze(1) + bias[d].view(d.shape[0], n_out)
