"""Run diffusers' ``Cosmos3OmniPipeline`` with our backbone in place of ``Cosmos3OmniTransformer``.

The pipeline keeps the host stages (prompt templates + tokenizer, joint-sequence packing, mRoPE ids, CFG,
UniPC, Wan2.2 VAE decode, audio decode); every transformer call goes to ``model.reference.Cosmos3Omni``, whose
backbone is the CPU reference or the TP=4 Neuron engine, with the prompt's und K/V cached across steps.
"""

from __future__ import annotations

import contextlib
import time

import torch

# diffusers is a host-pipeline dependency of this module only (the reference / engine do not need it).


def _model_mixin():
    from diffusers.models.modeling_utils import ModelMixin

    return ModelMixin


class TransformerShim(_model_mixin()):
    """Duck-types the parts of ``Cosmos3OmniTransformer`` the pipeline touches (config, dtype, device,
    cache_context, action_dim, __call__) without holding its 31 GB of weights."""

    def __init__(self, omni, model_path: str):
        super().__init__()
        from diffusers import Cosmos3OmniTransformer
        from diffusers.configuration_utils import FrozenDict

        cfg = dict(Cosmos3OmniTransformer.load_config(model_path, subfolder="transformer"))
        cfg.setdefault("rope_axes_dim", (cfg.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20]))
        self._internal_dict = FrozenDict(cfg)
        self.omni = omni
        self.action_dim = cfg.get("action_dim")
        self._anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)
        self.calls: list[float] = []

    @property
    def config(self):
        return self._internal_dict

    @property
    def dtype(self):
        return torch.bfloat16

    def cache_context(self, *a, **k):
        return contextlib.nullcontext()

    def forward(self, **kw):
        t = time.perf_counter()
        out = self.omni(**kw)
        self.calls.append(time.perf_counter() - t)
        return out


def build_pipeline(model_path: str, omni):
    from diffusers import Cosmos3OmniPipeline

    shim = TransformerShim(omni, model_path)
    pipe = Cosmos3OmniPipeline.from_pretrained(model_path, transformer=shim, torch_dtype=torch.bfloat16,
                                               enable_safety_checker=False)
    return pipe, shim
