"""Real-weight probe for issue #16 (pool-union gather): how many 512-pool tiles does each 128-row block's union of
selected pools need, against the superblocks the scan reads?

Runs GLM-5.3-Flash's first layers on real text (CPU reference), takes the first sparse-attention layer's indexer
selection (top-512 pools of 4 keys per row, the model's own rule), and reports per-chunk union statistics.

  python -m merlin.serving.glm5_flash.bench.union_probe --model-dir DIR --text a.txt b.txt --tokens 32768 --layers 0 1 2 3 --out stats.json

CPU only (~50 s per 2048-token chunk with all 12 cores at 130k tokens; needs `tokenizers`). The union statistics need no
device: tiles = ceil(|union of the block rows' selected pools + open pools| / 512) against the scan's superblocks.
"""
import argparse, json, sys, time
import torch, torch.nn.functional as F
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--text", nargs="+", required=True)
ap.add_argument("--tokens", type=int, default=32768)
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--dsa-layer", type=int, default=3)
ap.add_argument("--out", default="stats.json")
a = ap.parse_args()
import os
os.environ["GLM_MODEL_DIR"] = a.model_dir
from merlin.serving.glm5_flash.reference import ops
from merlin.serving.glm5_flash.reference.model import GLMReference
from merlin.serving.glm5_flash.reference.config import TextConfig
from tokenizers import Tokenizer

tok = Tokenizer.from_file(str(Path(a.model_dir) / "tokenizer.json"))
ids = []
for f in a.text:
    ids += tok.encode(open(f, errors="ignore").read()).ids
    if len(ids) >= a.tokens: break
ids = torch.tensor(ids[:a.tokens]); N = len(ids)
assert N % a.chunk == 0, N
cfg = TextConfig.from_model_dir(a.model_dir)
m = GLMReference(layers=a.layers, model_dir=a.model_dir)
st = m.new_state()
c = cfg
KP, TOPK, PB, BLK = c.idx_kpool, c.idx_pools, 512, 128
ASB = 2048  # arena superblock (tokens)
sel_chunks, stats = [], []
torch.set_num_threads(12)

def sel_mask(scores, pos):
    """[T, P] bool: the model's rule (visible pools j: 4j+3 <= p; <= 512 visible keeps all; else top-512 by score)."""
    T, P = scores.shape
    vis = torch.div(pos + 1, KP, rounding_mode="floor")
    j = torch.arange(P)[None]
    ok = j < vis[:, None]
    sc = scores.masked_fill(~ok, float("-inf"))
    k = min(TOPK, P)
    top = sc.topk(k, dim=1).indices
    out = torch.zeros(T, P, dtype=torch.bool).scatter_(1, top, True)
    return out & ok

t0 = time.time()
with torch.no_grad():
    for s in range(0, N, a.chunk):
        x_ids = ids[s:s + a.chunk]
        pos = torch.arange(s, s + a.chunk)
        streams = m.embed(x_ids).unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()
        for i in m.layers:
            ls = st.layers[i]
            if i == a.dsa_layer:
                pre, post, comb = m.hc(i, "attn", streams)
                h = ops.rms_norm(ops.hc_collapse(streams, pre), m.w(f"layers.{i}.input_layernorm.weight"), c.rms_norm_eps)
                p = f"layers.{i}.self_attn."; ip = p + "indexer."
                q_resid = ops.rms_norm(F.linear(h, m.w(p + "q_a_proj.weight")), m.w(p + "q_a_layernorm.weight"), c.rms_norm_eps)
                iq = F.linear(q_resid, m.w(ip + "wq_b.weight")).view(h.shape[0], c.idx_heads, c.idx_head_dim)
                ik = ops.layer_norm(F.linear(h, m.w(ip + "wk.weight")), m.w(ip + "k_norm.weight"), m.w(ip + "k_norm.bias"))
                ig = F.linear(h, m.w(ip + "index_kpool_compress_gate"))
                ls.idx_k = torch.cat([ls.idx_k, ik]); ls.idx_gate = torch.cat([ls.idx_gate, ig])
                pool_k = ops.indexer_pool_keys(ls.idx_k, ls.idx_gate, m.w(ip + "index_kpool_compress_ape"))
                wts = F.linear(h, m.w(ip + "weights_proj.weight")).float() * c.idx_heads ** -0.5
                scores = ops.indexer_scores(iq, wts, pool_k, c.idx_head_dim ** -0.5)
                sel = sel_mask(scores, pos)
                sel_chunks.append(sel.numpy())
                break
            streams = m.layer_forward(i, streams, ls, pos)
        # union statistics of this chunk (blocks of 128 consecutive rows)
        P = sel.shape[1]
        vis = torch.div(pos + 1, KP, rounding_mode="floor"); cnt = pos + 1 - KP * vis
        tiles, fr = [], []
        for b in range(a.chunk // BLK):
            r = slice(b * BLK, (b + 1) * BLK)
            U = sel[r].any(0).clone()
            o = vis[r][cnt[r] > 0].clamp(max=P - 1); U[o] = True
            tiles.append(max(1, -(-int(U.sum()) // PB))); fr.append(float(U.sum()) / max(1, int(vis[r][-1])))
        end = s + a.chunk
        scan = -(-end // ASB)
        stats.append(dict(start=s, scan_sb=scan, tiles_max=max(tiles), tiles_mean=sum(tiles) / len(tiles),
                          union_frac_of_visible=sum(fr) / len(fr)))
        print(f"chunk@{s}: scan {scan} sb, union tiles max {max(tiles)} mean {sum(tiles)/len(tiles):.1f} "
              f"({stats[-1]['union_frac_of_visible']:.2f} of visible pools)  [{time.time()-t0:.0f}s]", flush=True)
        json.dump(stats, open(a.out, "w"), indent=1)
