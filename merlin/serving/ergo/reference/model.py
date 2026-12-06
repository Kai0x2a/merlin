"""CPU reference model of Amazon Ergo (the correctness oracle). docs/MODEL.md is the math spec.

Numerics: fp32 activations, fp32 accumulation, exact weights (bf16 -> fp32, MXFP4 experts dequantized exactly).
``act_bf16=True`` additionally rounds activations to bf16 at the points where transformers' ErgoForCausalLM (bf16
branch dtype) does, to estimate the deviation a bf16 serving engine shows by construction.

Streaming: non-expert weights (~92 GB as fp32) are converted on first use and kept (``keep_weights``); routed experts
are dequantized one at a time from the mmap'd MXFP4 checkpoint, only those the current rows route to. Every forward is
layer-wise over all rows of all sequences in the batch, so each touched expert is dequantized once per layer and call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import ops
from .config import ErgoConfig
from .weights import Checkpoint, ExpertSource, MXFP4Experts

ROW_CHUNK = 8192


@dataclass
class SeqState:
    """KV cache of one sequence: global layers keep every position, local layers the last ``window - 1``."""
    length: int = 0
    k: dict = field(default_factory=dict)
    v: dict = field(default_factory=dict)

    def clone(self) -> "SeqState":
        return SeqState(self.length, {i: t.clone() for i, t in self.k.items()}, {i: t.clone() for i, t in self.v.items()})


class ErgoReference:
    def __init__(self, model_dir=None, cfg: ErgoConfig | None = None, experts: ExpertSource | None = None,
                 keep_weights: bool = True, act_bf16: bool = False, act_bf16_skip=None, kv_dtype=torch.float32, log=None,
                 layers: int | None = None):
        self.cfg = cfg or ErgoConfig.from_model_dir(model_dir)
        self.ckpt = Checkpoint(model_dir or self.cfg.model_dir)
        self.experts = experts or MXFP4Experts(self.ckpt)
        self.keep = keep_weights
        self.act_bf16 = act_bf16
        self.act_bf16_skip = set(act_bf16_skip or ())
        self.kv_dtype = kv_dtype
        self.log = log
        self.n_layers = layers or self.cfg.num_hidden_layers   # truncated models for tests / timing
        self._w: dict = {}
        self.stats = {"experts_dequantized": 0, "layer_s": []}

    # ------------------------------------------------------------------ weights
    def w(self, name: str) -> torch.Tensor:
        t = self._w.get(name)
        if t is None:
            t = self.ckpt.f32(name)
            if self.keep:
                self._w[name] = t
        return t

    def _r(self, tag, x: torch.Tensor | None = None) -> torch.Tensor:
        """bf16 rounding point: ``_r(tag, x)`` (active with act_bf16 unless the tag is in act_bf16_skip) or the
        untagged ``_r(x)`` (used by ergo.neuron.engine)."""
        if x is None:
            tag, x = None, tag
        return x.to(torch.bfloat16).float() if self.act_bf16 and tag not in self.act_bf16_skip else x

    def _rr(self, x: torch.Tensor, tag: str = "ffn_y") -> torch.Tensor:
        return self._r(tag, x)

    def new_state(self) -> SeqState:
        return SeqState()

    # ------------------------------------------------------------------ blocks
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.ckpt.get("tok_embeddings.weight")).float()

    def attn_block(self, i: int, h: torch.Tensor, seqs: list, spans: list) -> torch.Tensor:
        c, p = self.cfg, f"layers.{i}.attention."
        D, Hq, Hkv = c.head_dim, c.num_attention_heads, c.num_key_value_heads
        qkv = self._r("qkv", h @ self.w(p + "wqkv.weight").T)
        q, k, v = qkv.split([Hq * D, Hkv * D, Hkv * D], dim=-1)
        q = ops.rms_norm(q.view(-1, Hq, D), self.w(p + "q_norm.weight"), c.rms_norm_eps)
        k = ops.rms_norm(k.reshape(-1, Hkv, D), self.w(p + "k_norm.weight"), c.rms_norm_eps)
        v = v.reshape(-1, Hkv, D)
        glob = c.is_global(i)
        out = torch.empty(h.shape[0], Hq, D)
        for st, (r0, r1) in zip(seqs, spans):
            pos = torch.arange(st.length, st.length + (r1 - r0))
            qs, ks = q[r0:r1], k[r0:r1]
            if not glob:
                cos, sin = ops.rope_cos_sin(pos, D, c.rope_theta)
                qs, ks = ops.apply_rope(qs, cos, sin), ops.apply_rope(ks, cos, sin)
            s = c.qk_scale(i)
            if s != 1.0:
                qs, ks = qs * s, ks * s
            qs, ks, vs = self._r("qk", qs), self._r("qk", ks).to(self.kv_dtype), self._r("qk", v[r0:r1]).to(self.kv_dtype)
            K = torch.cat([st.k[i], ks]) if i in st.k else ks
            V = torch.cat([st.v[i], vs]) if i in st.v else vs
            kpos = torch.arange(st.length + (r1 - r0) - K.shape[0], st.length + (r1 - r0))
            win = None if glob else c.local_attention_window
            out[r0:r1] = ops.attention(qs, K, V, pos, kpos, win, c.attn_scale)
            keep = K.shape[0] if glob else c.local_attention_window - 1
            st.k[i], st.v[i] = K[-keep:].clone(), V[-keep:].clone()
        o = self._r("attn", out.view(h.shape[0], Hq * D))
        return self._r("o", o @ self.w(p + "wo.weight").T)

    def dense_ffn(self, i: int, h: torch.Tensor) -> torch.Tensor:
        p = f"layers.{i}.feed_forward."
        up, down = self.w(p + "up.weight"), self.w(p + "down.weight")
        out = torch.empty_like(h)
        for r0 in range(0, h.shape[0], ROW_CHUNK // 2):
            r1 = min(h.shape[0], r0 + ROW_CHUNK // 2)
            out[r0:r1] = self._r("ffn_y", self._r("ffn_h", ops.relu2(h[r0:r1] @ up.T)) @ down.T)
        return out

    def moe(self, i: int, h: torch.Tensor) -> torch.Tensor:
        c, p = self.cfg, f"layers.{i}.feed_forward."
        T, H = h.shape
        wts, ids, _ = ops.router(h, self.w(p + "gate_kernel"), self.w(p + "router_bias"), c.num_experts_per_tok,
                                 c.moe_routed_scaling_factor)
        wts = self._r("router", wts)
        enorm = self.ckpt.get(p + "expert_output_norm.scale")
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=c.num_experts).tolist()
        out = torch.zeros(T, H)
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            sel = order[start:start + n]
            start += n
            tok, wt = sel // c.num_experts_per_tok, wts.reshape(-1)[sel]
            self.stats["experts_dequantized"] += 1
            for r0 in range(0, n, ROW_CHUNK):
                t, ww = tok[r0:r0 + ROW_CHUNK], wt[r0:r0 + ROW_CHUNK]
                y = self._expert_ffn(i, e, h.index_select(0, t))
                y = self._r("ffn_norm", ops.rms_norm(y, enorm[e], c.rms_norm_eps))
                out.index_add_(0, t, y * ww[:, None])
        sh_up, sh_down = self.w(p + "shared_up_proj"), self.w(p + "shared_down_proj")
        sh_norm = self.w(p + "shared_expert_output_norm.scale")
        for r0 in range(0, T, ROW_CHUNK):
            r1 = min(T, r0 + ROW_CHUNK)
            s = self._r("ffn_y", self._r("ffn_h", ops.relu2(h[r0:r1] @ sh_up)) @ sh_down)
            out[r0:r1] += self._r("ffn_norm", ops.rms_norm(s, sh_norm, c.rms_norm_eps))
        return self._r("moe_out", out)

    def _expert_ffn(self, i: int, e: int, x: torch.Tensor) -> torch.Tensor:
        """Routed expert e on rows x. Any object with ``get(layer, e) -> (up, down)`` works as an expert source
        (ergo.neuron.engine substitutes its own); ExpertSource adds a fused small-row path."""
        if hasattr(self.experts, "ffn"):
            return self.experts.ffn(i, e, x, self._rr)
        return ExpertSource.ffn(self.experts, i, e, x, self._rr)

    def layer(self, i: int, x: torch.Tensor, seqs: list, spans: list) -> torch.Tensor:
        c, p = self.cfg, f"layers.{i}."
        eps = c.rms_norm_eps
        h = self._r("branch_in", ops.rms_norm(x, self.w(p + "attention_norm.weight"), eps))
        a = self.attn_block(i, h, seqs, spans)
        a = ops.rms_norm(a, self.w(p + "post_attention_norm.weight"), eps)
        x = ops.residual_gate(a, x, self.w(p + "post_attention_residual.scale"))
        h = self._r("branch_in", ops.rms_norm(x, self.w(p + "ffn_norm.weight"), eps))
        f = self.moe(i, h) if c.is_moe(i) else self.dense_ffn(i, h)
        f = ops.rms_norm(f, self.w(p + "post_ffn_norm.weight"), eps)
        return ops.residual_gate(f, x, self.w(p + "post_ffn_residual.scale"))

    def head(self, x: torch.Tensor) -> torch.Tensor:
        """Final RMSNorm + untied LM head -> fp32 logits [T, V]."""
        h = self._r("head_in", ops.rms_norm(x, self.w("norm.weight"), self.cfg.rms_norm_eps))
        W = self.w("output.weight")
        return torch.cat([h[r0:r0 + 1024] @ W.T for r0 in range(0, h.shape[0], 1024)]) if h.shape[0] else h @ W.T

    # ------------------------------------------------------------------ driver
    @torch.no_grad()
    def forward(self, batch: list, rows=None) -> list:
        """batch: [(ids, SeqState)], each state advanced in place. rows: per sequence, which rows' logits to return:
        "last" (default), "all", or a list/range of row indices. Returns a list of fp32 logits [n_rows, V]."""
        ids_all, seqs, spans, r = [], [], [], 0
        for ids, st in batch:
            ids = torch.as_tensor(ids, dtype=torch.long).view(-1)
            ids_all.append(ids)
            seqs.append(st)
            spans.append((r, r + ids.numel()))
            r += ids.numel()
        x = self.embed(torch.cat(ids_all))
        t0 = time.time()
        for i in range(self.n_layers):
            tl = time.time()
            x = self.layer(i, x, seqs, spans)
            self.stats["layer_s"].append(time.time() - tl)
            if self.log and r >= 2048:
                self.log(f"  layer {i} ({r} rows) {time.time() - tl:.1f} s, total {time.time() - t0:.0f} s")
        for st, (r0, r1) in zip(seqs, spans):
            st.length += r1 - r0
        rows = rows or ["last"] * len(batch)
        sel = []
        for (r0, r1), want in zip(spans, rows):
            if want == "last":
                sel.append(torch.tensor([r1 - 1]))
            elif want == "all":
                sel.append(torch.arange(r0, r1))
            else:
                sel.append(torch.as_tensor(list(want), dtype=torch.long) + r0)
        logits = self.head(x[torch.cat(sel)])
        out, o = [], 0
        for s in sel:
            out.append(logits[o:o + len(s)])
            o += len(s)
        return out

    # ------------------------------------------------------------------ oracle helpers
    @torch.no_grad()
    def generate(self, prompts: list, max_new, stop_on_eos=True, eos=None, topk: int = 8, states=None,
                 keep_prefill_states: bool = False, first_logits=None):
        """Greedy decode of several prompts together (one decode row per live sequence per step).
        With ``first_logits`` (per prompt: the last prompt row's logits) the prompts are already in ``states`` and
        are not fed again (prompts may then be None). Returns per prompt dict(output_ids, margins, topk_ids, topk_vals, stopped_on_eos[, prefill_state,
        prefill_logits])."""
        eos = set(eos if eos is not None else self.cfg.eos_token_ids)
        n = len(prompts)
        max_new = max_new if isinstance(max_new, (list, tuple)) else [max_new] * n
        states = states or [self.new_state() for _ in range(n)]
        res = [dict(output_ids=[], margins=[], topk_ids=[], topk_vals=[], stopped_on_eos=False) for _ in range(n)]
        if first_logits is not None:
            last = [lg.view(-1) for lg in first_logits]
        elif sum(len(p) for p in prompts) <= ROW_CHUNK:   # short prompts: one batched prefill
            last = [lg[-1] for lg in self.forward([(p, st) for p, st in zip(prompts, states)])]
        else:                                             # long prompts: one at a time (memory)
            last = [self.forward([(p, st)])[0][-1] for p, st in zip(prompts, states)]
        for j in range(n):
            if keep_prefill_states:
                res[j]["prefill_state"] = states[j].clone()
                res[j]["prefill_logits"] = last[j].clone()
        live = list(range(n))
        while live:
            nxt = []
            for j in live:
                ti, tv, m = ops.topk_with_margin(last[j][None], topk)
                tok = int(ti[0, 0])
                r = res[j]
                r["output_ids"].append(tok)
                r["margins"].append(float(m[0]))
                r["topk_ids"].append(ti[0].tolist())
                r["topk_vals"].append([round(float(v), 4) for v in tv[0]])
                if stop_on_eos and tok in eos:
                    r["stopped_on_eos"] = True
                elif len(r["output_ids"]) < max_new[j]:
                    nxt.append(j)
            if not nxt:
                break
            ts = time.time()
            outs = self.forward([([res[j]["output_ids"][-1]], states[j]) for j in nxt])
            step = len(res[nxt[0]]["output_ids"])
            if self.log and (step % 16 == 0 or step < 4):
                self.log(f"  decode step {step}: {len(nxt)} rows, {time.time() - ts:.2f} s")
            for j, lg in zip(nxt, outs):
                last[j] = lg[-1]
            live = nxt
        return res

    @torch.no_grad()
    def teacher_force(self, prompt_ids, cont_ids, topk: int = 8):
        """Logits at every continuation position in ONE multi-row forward of prompt + cont[:-1] from an empty state:
        row j predicts cont_ids[j] (row 0 = the last prompt token). Returns dict(argmax, margins, topk_ids,
        topk_vals)."""
        ids = list(prompt_ids) + list(cont_ids[:-1])
        lg = self.forward([(ids, self.new_state())], rows=[range(len(prompt_ids) - 1, len(ids))])[0]
        return _tf_record(lg, topk)

    @torch.no_grad()
    def teacher_force_after(self, state: SeqState, first_logits: torch.Tensor, cont_ids, topk: int = 8):
        """As teacher_force, from a post-prompt state (cloned, not modified) and the prompt's last-row logits."""
        st = state.clone()
        rows = [first_logits.view(1, -1)]
        if len(cont_ids) > 1:
            rows.append(self.forward([(list(cont_ids[:-1]), st)], rows=["all"])[0])
        return _tf_record(torch.cat(rows), topk)


def _tf_record(lg: torch.Tensor, topk: int) -> dict:
    ti, tv, m = ops.topk_with_margin(lg, topk)
    return dict(argmax=ti[:, 0].tolist(), margins=[float(x) for x in m], topk_ids=ti.tolist(),
                topk_vals=[[round(float(x), 4) for x in r] for r in tv])
