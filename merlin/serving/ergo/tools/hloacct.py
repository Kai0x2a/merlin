"""Op accounting, step 2 (scaffold): count a region graph dumped by tools/fxdump.py per layer kind (local attention,
global / CP attention, MoE, glue, head) and per category (collectives, NKI calls, matmuls, compute, casts, layout,
index ops), then list the cast / layout / index ops by source line. Plain Python (no torch), runs on the host.

    python3 tools/hloacct.py OUT/g1.mlir             # StableHLO (top-level ops; source lines from the locations)
    python3 tools/hloacct.py OUT/graphs.json -g 1    # the FX graph of region 1

A layer kind is the outermost engine frame an op came from (head_body > block_moe_kl > _cp_attn > attn_body);
counts are divided by --n (layers of each kind in the region; default = fxdump's g1: 12 local, 4 global, 16 MoE).
HLO counts are before neuronx-cc fusion: elementwise chains fuse and reshapes are mostly free; collectives, NKI
calls and materialized copies (transpose, convert of large tensors, gather / scatter, concat) are what costs."""
import argparse
import ast
import collections
import functools
import json
import os
from pathlib import Path
import re

CATS = ["coll", "nki", "custom", "matmul", "compute", "cast", "layout", "index", "const"]
SUBS = ("decode_partial", "_exchange", "_merge", "lse_merge", "_qkv", "_scatter", "_combine", "_rope", "_rms", "_gate",
        "place_rows", "consume_scratch", "red", "gath", "ag", "ar", "a2a", "moe_decode_kl_body", "cp_decode_body",
        "attn_body", "_cp_attn")


def kind(funcs):
    if "head_body" in funcs:
        return "head"
    if "block_moe_kl" in funcs or "moe_decode_kl_body" in funcs:
        return "moe"
    if "_cp_attn" in funcs or "cp_decode_body" in funcs:
        return "global"
    if "attn_body" in funcs:
        return "local"
    return "glue"


def sub(funcs):
    for k in SUBS:
        if k in funcs:
            return k
    return "-"


# ------------------------------------------------------------------------------------------------ StableHLO
def hlo_cat(o):
    if o in ("all_gather", "all_reduce", "reduce_scatter", "all_to_all", "collective_permute"):
        return "coll"
    if o == "cc:AwsNeuronCustomNativeKernel":
        return "nki"
    if o.startswith("cc:"):
        return "custom"
    if o in ("dot_general", "dot"):
        return "matmul"
    if o in ("convert", "bitcast_convert"):
        return "cast"
    if o in ("reshape", "transpose", "broadcast_in_dim", "slice", "concatenate", "pad", "reverse"):
        return "layout"
    if o in ("gather", "scatter", "dynamic_slice", "dynamic_update_slice", "iota", "dynamic_iota", "compare", "select",
             "sort"):
        return "index"
    return "const" if o == "constant" else "compute"


def hlo_ops(path, root):
    """-> [(op, [(func, file:line) outer -> inner])] for the top-level ops of the module's function."""
    txt = open(path).read().splitlines()
    LOC = {}
    for ln in txt:
        m = re.match(r"^#loc(\d+) = loc\((.*)\)$", ln)
        if m:
            LOC[m.group(1)] = m.group(2)

    @functools.cache
    def funcs_of(f):
        try:
            tree = ast.parse(open(f).read())
        except Exception:
            return ()
        return tuple((n.lineno, n.end_lineno, n.name) for n in ast.walk(tree)
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))

    def fn_at(f, line):
        f = f.replace("/work/", root + "/")
        best = None
        for a, b, nm in funcs_of(f):
            if a <= line <= b and (best is None or a >= best[0]):
                best = (a, nm)
        return best[1] if best else "?"

    @functools.cache
    def frames(body):
        body = body.strip()
        m = re.fullmatch(r"#loc(\d+)", body)
        if m:
            return frames(LOC[m.group(1)]) if m.group(1) in LOC else ()
        if body.startswith("loc(") and body.endswith(")"):
            return frames(body[4:-1])
        m = re.fullmatch(r'"([^"]+)":(\d+):\d+', body)
        if m:
            f, ln = m.group(1), int(m.group(2))
            return ((fn_at(f, ln), f.split("/")[-1] + ":" + str(ln)),)
        m = re.fullmatch(r"callsite\((#loc\d+) at (#loc\d+)\)", body)
        if m:
            return frames(m.group(2)) + frames(m.group(1))  # caller frames, then the callee's
        m = re.fullmatch(r"fused\[(.*)\]", body)
        if m:
            return tuple(x for part in m.group(1).split(", ") for x in frames(part))
        return ()  # a name location (the FX node: hierarchy / aten op) or unknown

    ops, pending = [], None
    for ln in txt:
        if not ln.startswith("    ") or ln.startswith("     "):  # top-level ops of the function body only
            continue
        s = ln.strip()
        m = re.match(r'^(?:%[\w:#]+ = )?"?(?:stablehlo|mhlo|chlo)\.(\w+)', s)
        lm = re.search(r"loc\((#loc\d+)\)\s*$", s)
        if m:
            name = m.group(1)
            if name == "custom_call":
                cm = re.search(r'custom_call @(\w+)|call_target_name = "(\w+)"', s)
                name = "cc:" + ((cm.group(1) or cm.group(2)) if cm else "?")
            if lm and not s.endswith("({"):
                ops.append((name, frames(lm.group(1))))
            else:
                pending = name  # an op with a region: its location is on the closing line
        elif s.startswith("})") and pending and lm:
            ops.append((pending, frames(lm.group(1))))
            pending = None
    return ops


# ------------------------------------------------------------------------------------------------ FX
FX_LAYOUT = ("view", "_unsafe_view", "unsqueeze", "squeeze", "permute", "expand", "t", "transpose", "slice", "select",
             "repeat", "cat", "stack", "reshape", "contiguous", "split", "alias")
FX_INDEX = ("index_select", "index", "gather", "scatter", "index_copy", "index_copy_", "index_put", "arange", "cumsum",
            "where", "eq", "gt", "ge", "lt", "le", "ne", "new_zeros", "zeros", "full_like", "full", "ones",
            "scatter_add", "topk", "sort", "argsort", "masked_fill", "logical_and", "bitwise_and", "clamp",
            "lift_fresh_copy", "scalar_tensor")


def fx_cat(t):
    if "_c10d_functional" in t:
        return "coll"
    if "nki" in t:
        return "nki"
    if t in ("aten._to_copy.default", "aten.copy_.default", "aten.clone.default"):
        return "cast"
    if t == "<built-in function getitem>":
        return "layout"
    if not t.startswith("aten."):
        return "compute"
    op = t.split(".")[1]
    if op in FX_LAYOUT:
        return "layout"
    if op in FX_INDEX:
        return "index"
    if op in ("mm", "mv", "bmm", "addmm", "einsum"):
        return "matmul"
    return "compute"


def fx_ops(path, g):
    out = []
    for n in json.load(open(path))[g]["nodes"]:
        fr = tuple((x.split("@")[0], x.split("@")[1] if "@" in x else "?") for x in n["st"])
        out.append((n["t"], fr))
    return out


# ------------------------------------------------------------------------------------------------ report
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("path", help="g{i}.mlir (StableHLO) or graphs.json (FX)")
    p.add_argument("-g", "--graph", type=int, default=1, help="graphs.json: which region graph")
    p.add_argument("--n", default="local=12,global=4,moe=16", help="layers of each kind in the region")
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[4]),
                   help="source tree the trace ran on (/work in the container)")
    p.add_argument("--top", type=int, default=25)
    a = p.parse_args()
    fx = a.path.endswith(".json")
    ops = fx_ops(a.path, a.graph) if fx else hlo_ops(a.path, a.root)
    cat = fx_cat if fx else hlo_cat
    N = dict(glue=1, head=1, **{k: int(v) for k, v in (x.split("=") for x in a.n.split(","))})
    rec = [(kind([f for f, _ in fr]), sub([f for f, _ in fr]), o, fr) for o, fr in ops]
    tab = collections.defaultdict(collections.Counter)
    for k, _, o, _ in rec:
        tab[k][cat(o)] += 1
    print(f"{'FX nodes' if fx else 'top-level StableHLO ops'}: {len(ops)}",
          dict(collections.Counter(cat(o) for o, _ in ops).most_common()))
    print("per layer (glue / head: per region)")
    print("kind".ljust(7), "total".rjust(7), *[c.rjust(8) for c in CATS])
    for k in ("local", "global", "moe", "glue", "head"):
        c = tab[k]
        print(k.ljust(7), f"{sum(c.values()) / N[k]:7.1f}", *[f"{c[x] / N[k]:8.1f}" for x in CATS])
    for k in ("local", "global", "moe", "glue"):
        d = collections.defaultdict(collections.Counter)
        for kk, s, o, _ in rec:
            if kk == k:
                d[s][cat(o)] += 1
        if d:
            print(f"\n{k}: by function, per layer")
            for s, c in sorted(d.items(), key=lambda x: -sum(x[1].values())):
                print("  ", s.ljust(18), f"{sum(c.values()) / N[k]:6.1f}",
                      {x: round(v / N[k], 1) for x, v in c.most_common(6)})
    for k in ("local", "global", "moe"):
        c = collections.Counter()
        for kk, _, o, fr in rec:
            if kk == k and cat(o) in ("cast", "layout", "index"):
                inner = [x for x in fr if x[1].split(":")[0].endswith(".py")
                         and not x[1].startswith(("_functional", "nki_hop", "functional"))]
                c[(o.replace("aten.", ""), f"{inner[-1][0]}@{inner[-1][1]}" if inner else "?")] += 1
        if c:
            print(f"\n{k}: cast / layout / index ops by innermost source line, per layer")
            for (o, w), v in c.most_common(a.top):
                print(f"   {v / N[k]:5.1f}  {o:22s} {w}")


if __name__ == "__main__":
    main()
