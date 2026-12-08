"""Kernel layout of native-MXFP4 routed experts for `moe_mxfp4_probe_nki.expert_ffn_mxfp4` (issue #46; see
docs/MXFP4_EXPERTS_TRN2.md). Host side, numpy only (no SDK import).

Checkpoint format (`reference.mxfp4`): per expert `up_q4 [I, H/2]`, `up_s [I, H/32]`, `down_q4 [H, I/2]`,
`down_s [H, I/32]` (uint8; output-major, contraction element 2i in the low nibble; nibble = sign | 3-bit E2M1 index;
`s` = E8M0, scale 2^(s - 127) per 32 contraction elements). One LNC2 program owns half of the intermediate dim
(Ih = I / 2 = 2048): up output channels [p Ih, (p + 1) Ih) and the matching down contraction rows.

Per program, with K-permuted tiles so a block scale needs only one [128, N] tile for 32 weight tiles:
  up    K = H: partition p, h-set h (H / 4096), element j: k = (p + 128 h) 32 + j, tile kt = 32 h + j (H / 128 tiles);
        scale tile S_h[p, n] = group (p + 128 h) of column n.
  down  K = Ih: partition p, tile j' (16): row 16 p + j' (group p // 2), N = H in passes of 2048 columns.
  A weight tile is [128, 2048] columns = 1024 B per partition = 256 int32 words; word i holds, for each of 4 outputs k
  and 2 lanes l, the element of column 512 k + 2 i + l, its (sign, e1, e0, m) bits at `src_bits(k, l)`.
  The kernel's column c of an up tile holds intermediate channel `channel_of_column(c)` = 16 (c % 128) + c // 128 (so
  that the transposed hidden tile j' has partition p = channel 16 p + j': the down scale layout above).
"""
from __future__ import annotations

import numpy as np

P = 128
IH = 2048  # intermediate channels per program
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def src_bits(k: int, lane: int) -> tuple[int, int, int, int]:
    """Bit positions in the int32 word of (sign, e1, e0, m) of output k, lane l (see the kernel docstring)."""
    base = {0: (15, 8, 7, 6), 1: (12, 5, 4, 3), 2: (9, 2, 1, 0), 3: (14, 13, 11, 10)}[k]
    return tuple(b + 16 * lane for b in base)


def channel_of_column(c):
    c = np.asarray(c)
    return 16 * (c % P) + c // P


def pack_tiles(code4: np.ndarray) -> np.ndarray:
    """[T, 2048] nibbles (bit 3 sign, bits 2..0 = e1 e0 m) -> [T, 1024] uint8 (256 int32 words per tile)."""
    code4 = np.asarray(code4)
    T = code4.shape[0]
    w = np.zeros((T, 256), np.uint32)
    i = np.arange(256)
    for k in range(4):
        for lane in range(2):
            c = code4[:, k * 512 + 2 * i + lane].astype(np.uint32)
            fields = ((c >> 3) & 1, (c >> 2) & 1, (c >> 1) & 1, c & 1)
            for val, b in zip(fields, src_bits(k, lane)):
                w |= val << np.uint32(b)
    return w.view(np.uint8).reshape(T, 1024)


def unpack_tiles(packed: np.ndarray) -> np.ndarray:
    """Inverse of `pack_tiles` (tests): [T, 1024] uint8 -> [T, 2048] nibbles."""
    w = np.ascontiguousarray(packed).view(np.uint32).reshape(packed.shape[0], 256)
    out = np.zeros((packed.shape[0], IH), np.uint8)
    i = np.arange(256)
    for k in range(4):
        for lane in range(2):
            s, e1, e0, m = ((w >> np.uint32(b)) & 1 for b in src_bits(k, lane))
            out[:, k * 512 + 2 * i + lane] = (s << 3 | e1 << 2 | e0 << 1 | m).astype(np.uint8)
    return out


def unpack_nibbles(q4: np.ndarray) -> np.ndarray:
    """Checkpoint bytes [..., K/2] -> nibbles [..., K] (element 2i in the low nibble)."""
    q4 = np.asarray(q4, np.uint8)
    out = np.empty(q4.shape[:-1] + (q4.shape[-1] * 2,), np.uint8)
    out[..., 0::2] = q4 & 15
    out[..., 1::2] = q4 >> 4
    return out


def dequant(code4: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """Nibbles and E8M0 bytes (broadcastable) -> exact fp32 weights."""
    mag = E2M1[code4 & 7]
    return np.where(code4 >> 3, -mag, mag) * np.exp2(np.asarray(sb).astype(np.float32) - 127.0)


def pack_program(cu: np.ndarray, su: np.ndarray, cd: np.ndarray, sd: np.ndarray) -> dict:
    """One program's logical codes / scales -> kernel arrays.
    cu [H, 2048] up nibbles by (k, kernel column c), su [H/32, 2048] its E8M0 bytes by (group, c);
    cd [2048, H] down nibbles by (channel, n), sd [64, H] E8M0 bytes by (channel // 32, n)."""
    H = cu.shape[0]
    KBU, NHS, NQ, KBD = H // P, H // 4096, H // IH, 16
    up_pk = np.zeros((P, KBU, 1024), np.uint8)
    for kt in range(KBU):
        h, j = divmod(kt, 32)
        up_pk[:, kt] = pack_tiles(cu[(np.arange(P) + 128 * h) * 32 + j])
    up_sc = np.stack([su[h * 128:(h + 1) * 128] for h in range(NHS)], 1)  # [128, NHS, 2048]
    dn_pk = np.zeros((P, NQ, KBD, 1024), np.uint8)
    for q in range(NQ):
        for ib in range(KBD):
            dn_pk[:, q, ib] = pack_tiles(cd[16 * np.arange(P) + ib][:, q * IH:(q + 1) * IH])
    dn_sc = np.repeat(sd, 2, axis=0)  # partition p reads group p // 2: [128, H]
    return dict(upq=up_pk.reshape(-1), ups=up_sc.reshape(-1), dnq=dn_pk.reshape(-1), dns=dn_sc.reshape(-1))


def pack_expert(up_q4, up_s, down_q4, down_s, nprog: int = 2) -> dict:
    """One expert's checkpoint tensors -> {name: [nprog * per-program bytes]} (concatenated over programs)."""
    up_q4, up_s, down_q4, down_s = (np.asarray(a, np.uint8) for a in (up_q4, up_s, down_q4, down_s))
    I, H = up_q4.shape[0], up_q4.shape[1] * 2
    assert I == nprog * IH and down_q4.shape == (H, I // 2) and H % 4096 == 0
    cu_all, cd_all = unpack_nibbles(up_q4), unpack_nibbles(down_q4)  # [I, H], [H, I]
    cols = channel_of_column(np.arange(IH))
    parts = []
    for p in range(nprog):
        ch = p * IH + cols  # global intermediate channel of kernel column c
        cu = cu_all[ch].T  # [H, 2048]
        su = up_s[ch].T  # [H/32, 2048]
        cd = cd_all[:, p * IH:(p + 1) * IH].T  # [2048 channels, H]
        sd = down_s[:, p * IH // 32:(p + 1) * IH // 32].T  # [64, H]
        parts.append(pack_program(cu, su, cd, sd))
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def x_perm(x: np.ndarray) -> np.ndarray:
    """x [Tb, H] -> the kernel's K order: tile kt = 32 h + j, partition p holds k = (p + 128 h) 32 + j."""
    Tb, H = x.shape
    out = np.empty_like(x)
    for kt in range(H // P):
        h, j = divmod(kt, 32)
        out[:, kt * P:(kt + 1) * P] = x[:, (np.arange(P) + 128 * h) * 32 + j]
    return out


def reference(x, up_q4, up_s, down_q4, down_s) -> np.ndarray:
    """fp32 oracle of one expert on rows x [Tb, H] (any dtype): z = x W_up^T, h = bf16(relu(z)^2), y = h W_down^T,
    from the exact MXFP4 dequantization (the sum of the two programs' kernel partials)."""
    import ml_dtypes

    wu = dequant(unpack_nibbles(up_q4), np.repeat(np.asarray(up_s), 32, -1))  # [I, H]
    wd = dequant(unpack_nibbles(down_q4), np.repeat(np.asarray(down_s), 32, -1))  # [H, I]
    z = np.asarray(x, np.float32) @ wu.T
    h = (np.maximum(z, 0) ** 2).astype(ml_dtypes.bfloat16).astype(np.float32)
    return h @ wd.T
