"""Compiled Trainium2 VibeVoice causal audio codec (single-frame batched encode & decode)."""

from __future__ import annotations

import torch
from torch import nn

from ..codec import VibeVoiceCodec
from ..config import CodecConfig
from .runtime import compile_fn

BF16 = torch.bfloat16


class _EncodeFrameModule(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, audio: torch.Tensor, *states: torch.Tensor):
        # audio: [B, 1, frame_samples] BF16
        mean, new_states = self.encoder(audio, list(states))
        return (mean, *new_states)


class _DecodeFrameModule(nn.Module):
    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, latents: torch.Tensor, *states: torch.Tensor):
        # latents: [B, 1, latent_dim] BF16
        audio, new_states = self.decoder(latents, list(states))
        return (audio, *new_states)


class NeuronVibeVoiceCodec:
    """Static-shape compiled VibeVoice streaming encoder + decoder for batch size ``B``."""

    def __init__(
        self,
        cfg: CodecConfig,
        state_dict: dict[str, torch.Tensor],
        dev: torch.device,
        batch_size: int = 1,
        compile_graphs: bool = True,
    ):
        self.cfg = cfg
        self.dev = dev
        self.batch_size = batch_size

        codec = VibeVoiceCodec(cfg)
        codec_state = {k[len("codec.") :]: v.to(BF16) for k, v in state_dict.items() if k.startswith("codec.")}
        codec.load_state_dict(codec_state, strict=True, assign=True)
        self.codec = codec.to(dev).eval().requires_grad_(False)

        self._enc_mod = _EncodeFrameModule(self.codec.encoder).eval()
        self._dec_mod = _DecodeFrameModule(self.codec.decoder).eval()

        if compile_graphs and dev.type == "neuron":
            self._enc_fn = compile_fn(self._enc_mod)
            self._dec_fn = compile_fn(self._dec_mod)
        else:
            self._enc_fn = self._enc_mod
            self._dec_fn = self._dec_mod

    def init_states(self, batch_size: int | None = None) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        b = batch_size or self.batch_size
        enc_st = self.codec.encoder.init_state(b, device=self.dev, dtype=BF16)
        dec_st = self.codec.decoder.init_state(b, device=self.dev, dtype=BF16)
        return enc_st, dec_st

    @torch.inference_mode()
    def encode_frame(
        self, audio: torch.Tensor, enc_state: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``audio [B, frame_samples]`` -> ``(mean [B, 1, 64] BF16, new_enc_state)``."""
        if audio.device.type == "neuron":
            x = audio
        else:
            x = audio[:, None, :].to(BF16).contiguous().to(self.dev)
        out = self._enc_fn(x, *enc_state)
        return out[0], list(out[1:])

    @torch.inference_mode()
    def decode_frame(
        self, latents: torch.Tensor, dec_state: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``latents [B, 1, 64]`` -> ``(audio [B, frame_samples] BF16, new_dec_state)``."""
        if latents.device.type == "neuron":
            x = latents
        else:
            x = latents.to(BF16).contiguous().to(self.dev)
        out = self._dec_fn(x, *dec_state)
        return out[0], list(out[1:])
