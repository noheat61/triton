"""Dynamic 2:4 activation sparsity in a transformer FFN: speed upper bound.

y = act(x W1 [, x W3]) W2. The up kernel computes act(...) and, in the sparse
variant, prunes it to 2:4 along the hidden (F) dim in its epilogue (top-2 of
every 4 consecutive features per token, ties to the lower index) and writes the
compressed values [M, F/2] + tl.dot_sparse metadata [M, F/16]. The down kernel
then runs tl.dot_sparse on them. Only the down GEMM gets cheaper:
  2-GEMM FFN (relu^2):  bound (1 + 1) / (1 + 0.5)   = 1.33x
  SwiGLU (gate+up+down): bound (2 + 1) / (2 + 0.5)  = 1.20x
Dense and sparse kernels share the same autotune config set.

Speed only: random weights/inputs, no claim about model quality.

Usage: python ffn_2to4.py [--m 2048 8192] [--models qwen0.5b qwen1.5b llama7b]
"""
import argparse

import torch
import triton
import triton.language as tl

MODELS = {  # name: (d_model, d_ffn)
    "qwen0.5b": (896, 4864),
    "qwen1.5b": (1536, 8960),
    "llama7b": (4096, 11008),
}


def configs():
    out = []
    for bm, bn, bk, w, s in [
        (128, 128, 32, 4, 3), (128, 128, 32, 8, 3), (128, 128, 32, 4, 4),
        (128, 64, 32, 4, 4), (64, 128, 32, 4, 4), (128, 128, 64, 8, 3),
        (128, 64, 64, 4, 3), (64, 128, 64, 4, 3), (64, 64, 64, 4, 4),
        (128, 256, 32, 8, 3), (256, 128, 32, 8, 3),
        (128, 128, 128, 8, 2), (128, 64, 128, 4, 3), (64, 128, 128, 4, 3), (128, 128, 64, 4, 3),
        (128, 256, 64, 8, 2),
    ]:
        out.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8}, num_warps=w, num_stages=s))
    return out


@triton.jit
def _tile_ids(M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    per_group = GROUP_M * num_n
    first_m = (pid // per_group) * GROUP_M
    gsz = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % per_group) % gsz
    pid_n = (pid % per_group) // gsz
    return pid_m, pid_n


@triton.jit
def _prune_2_4(s, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Top-2 of every 4 consecutive columns (ties -> lower index); same as dfss_flash_naive."""
    G: tl.constexpr = BLOCK_N // 4
    t = tl.reshape(s, (BLOCK_M, G, 2, 2))
    ev, od = tl.split(t)
    x0, x2 = tl.split(ev)
    x1, x3 = tl.split(od)
    r0 = (x1 > x0).to(tl.int32) + (x2 > x0).to(tl.int32) + (x3 > x0).to(tl.int32)
    r1 = (x0 >= x1).to(tl.int32) + (x2 > x1).to(tl.int32) + (x3 > x1).to(tl.int32)
    r2 = (x0 >= x2).to(tl.int32) + (x1 >= x2).to(tl.int32) + (x3 > x2).to(tl.int32)
    k0 = r0 < 2
    k1 = r1 < 2
    k2 = r2 < 2
    i0 = tl.where(k0, 0, tl.where(k1, 1, 2))
    i1 = tl.where(k0, tl.where(k1, 1, tl.where(k2, 2, 3)), tl.where(k1, tl.where(k2, 2, 3), 3))
    v0 = tl.where(i0 == 0, x0, tl.where(i0 == 1, x1, x2))
    v1 = tl.where(i1 == 1, x1, tl.where(i1 == 2, x2, x3))
    vals = tl.reshape(tl.join(v0, v1), (BLOCK_M, BLOCK_N // 2))
    nib = i0 | (i1 << 2)
    n = tl.reshape(nib, (BLOCK_M, G // 4, 2, 2))
    ne, no = tl.split(n)
    n0, n2 = tl.split(ne)
    n1, n3 = tl.split(no)
    meta = (n0 | (n1 << 4) | (n2 << 8) | (n3 << 12)).to(tl.int16)
    return vals, meta


def _divides(n_name, k_name):
    def prune(cfgs, named_args, **kw):
        M, N, K = named_args["M"], named_args[n_name], named_args[k_name]
        return [c for c in cfgs if M % c.kwargs["BM"] == 0 and N % c.kwargs["BN"] == 0 and K % c.kwargs["BK"] == 0]
    return {"early_config_prune": prune}


@triton.autotune(configs(), key=["M", "F", "D", "GLU", "PRUNE"], prune_configs_by=_divides("F", "D"))
@triton.jit
def ffn_up(x, w1, w3, h, meta, M, F, D, GLU: tl.constexpr, PRUNE: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile_ids(M, F, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x + rm[:, None] * D + rk[None, :]
    wp = w1 + rk[:, None] * F + rn[None, :]
    vp = w3 + rk[:, None] * F + rn[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    acc2 = tl.zeros((BM, BN), tl.float32)
    for _ in range(0, D, BK):
        a = tl.load(xp)
        acc = tl.dot(a, tl.load(wp), acc)
        if GLU:
            acc2 = tl.dot(a, tl.load(vp), acc2)
            vp += BK * F
        xp += BK
        wp += BK * F
    if GLU:
        hv = acc * tl.sigmoid(acc) * acc2
    else:
        r = tl.maximum(acc, 0.0)
        hv = r * r
    if PRUNE:
        vals, m = _prune_2_4(hv, BM, BN)
        rc = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        rmeta = pid_n * (BN // 16) + tl.arange(0, BN // 16)
        tl.store(h + rm[:, None] * (F // 2) + rc[None, :], vals.to(tl.float16))
        tl.store(meta + rm[:, None] * (F // 16) + rmeta[None, :], m)
    else:
        tl.store(h + rm[:, None] * F + rn[None, :], hv.to(tl.float16))


@triton.autotune(configs(), key=["M", "D", "F", "SPARSE"], prune_configs_by=_divides("D", "F"))
@triton.jit
def ffn_down(h, meta, w2, y, M, D, F, SPARSE: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile_ids(M, D, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    wp = w2 + rk[:, None] * D + rn[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    if SPARSE:
        hp = h + rm[:, None] * (F // 2) + tl.arange(0, BK // 2)[None, :]
        mp = meta + rm[:, None] * (F // 16) + tl.arange(0, BK // 16)[None, :]
        for _ in range(0, F, BK):
            acc = tl.dot_sparse(tl.load(hp), tl.load(wp), tl.load(mp), acc)
            hp += BK // 2
            mp += BK // 16
            wp += BK * D
    else:
        hp = h + rm[:, None] * F + rk[None, :]
        for _ in range(0, F, BK):
            acc = tl.dot(tl.load(hp), tl.load(wp), acc)
            hp += BK
            wp += BK * D
    tl.store(y + rm[:, None] * D + rn[None, :], acc.to(tl.float16))


def grid_fn(M, N):
    return lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)


class FFN:
    def __init__(self, M, D, F, glu):
        assert M % 256 == 0 and D % 128 == 0 and F % 128 == 0
        self.M, self.D, self.F, self.glu = M, D, F, glu
        dev, dt = "cuda", torch.float16
        self.x = torch.randn(M, D, device=dev, dtype=dt)
        self.w1 = torch.randn(D, F, device=dev, dtype=dt) / D ** 0.5
        self.w3 = torch.randn(D, F, device=dev, dtype=dt) / D ** 0.5 if glu else self.w1
        self.w2 = torch.randn(F, D, device=dev, dtype=dt) / F ** 0.5
        self.h = torch.empty(M, F, device=dev, dtype=dt)
        self.hc = torch.empty(M, F // 2, device=dev, dtype=dt)
        self.meta = torch.empty(M, F // 16, device=dev, dtype=torch.int16)
        self.y = torch.empty(M, D, device=dev, dtype=dt)
        self.ys = torch.empty(M, D, device=dev, dtype=dt)

    def up(self, sparse):
        M, D, F = self.M, self.D, self.F
        out = self.hc if sparse else self.h
        ffn_up[grid_fn(M, F)](self.x, self.w1, self.w3, out, self.meta, M, F, D, GLU=self.glu, PRUNE=sparse)

    def down(self, sparse):
        M, D, F = self.M, self.D, self.F
        hin, out = (self.hc, self.ys) if sparse else (self.h, self.y)
        ffn_down[grid_fn(M, D)](hin, self.meta, self.w2, out, M, D, F, SPARSE=sparse)

    def torch_ffn(self):
        a = self.x @ self.w1
        hh = torch.nn.functional.silu(a) * (self.x @ self.w3) if self.glu else torch.relu(a).square()
        return hh @ self.w2


def decompress(hc, meta):
    M, half = hc.shape
    G = half // 2
    m = meta.to(torch.int32) & 0xFFFF
    nib = torch.stack([(m >> (4 * j)) & 0xF for j in range(4)], dim=-1).reshape(M, G)
    i0, i1 = (nib & 3).long(), (nib >> 2).long()
    v = hc.view(M, G, 2)
    out = torch.zeros(M, G, 4, device=hc.device, dtype=hc.dtype)
    out.scatter_(-1, i0[..., None], v[..., 0:1])
    out.scatter_(-1, i1[..., None], v[..., 1:2])
    return out.view(M, 4 * G), torch.zeros(M, G, 4, device=hc.device, dtype=torch.bool).scatter_(
        -1, i0[..., None], True).scatter_(-1, i1[..., None], True)


def ref_keep(h):
    M, F = h.shape
    g = h.float().view(M, F // 4, 4)
    x0, x1, x2, x3 = g.unbind(-1)
    r0 = (x1 > x0).int() + (x2 > x0).int() + (x3 > x0).int()
    r1 = (x0 >= x1).int() + (x2 > x1).int() + (x3 > x1).int()
    r2 = (x0 >= x2).int() + (x1 >= x2).int() + (x3 > x2).int()
    r3 = (x0 >= x3).int() + (x1 >= x3).int() + (x2 >= x3).int()
    return torch.stack([r0 < 2, r1 < 2, r2 < 2, r3 < 2], -1)


def check(f):
    f.up(False); f.down(False); f.up(True); f.down(True)
    torch.cuda.synchronize()
    ref = f.torch_ffn().float()
    rel = lambda a, b: ((a.float() - b).norm() / b.norm()).item()
    e_dense = rel(f.y, ref)
    hs, keep = decompress(f.hc, f.meta)
    assert (keep.sum(-1) == 2).all(), "metadata does not keep exactly 2 of 4"
    e_down = rel(f.ys, (hs.float() @ f.w2.float()))          # sparse GEMM vs its own decompressed input
    flip = (keep != ref_keep(f.h)).any(-1).float().mean().item()  # selection vs dense h (fp16-rounded)
    e_vs_dense = rel(f.ys, f.y.float())                        # pruning error in the output
    return e_dense, e_down, flip, e_vs_dense


def bench(fn):
    return triton.testing.do_bench(fn, warmup=50, rep=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--act", nargs="+", default=["swiglu", "relu2"], choices=["swiglu", "relu2"])
    args = ap.parse_args()
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(0))
    hdr = (f"{'act':7s}{'model':10s}{'M':>6s} | {'cuBLAS':>7s} | {'up':>6s}{'down':>7s}{'sum':>7s} | "
           f"{'up':>6s}{'down':>7s}{'sum':>7s} | {'down x':>7s}{'up x':>6s}{'FFN x':>7s}{'bound':>6s} | checks")
    print(f"{'':23s}   {'ms':>7s}   {'---- dense ----':^20s}   {'--- 2:4 act ---':^20s}")
    print(hdr)
    print("-" * len(hdr))
    for act in args.act:
        glu = act == "swiglu"
        for name in args.models:
            D, F = MODELS[name]
            for M in args.m:
                f = FFN(M, D, F, glu)
                e_dense, e_down, flip, e_prune = check(f)
                t_torch = bench(f.torch_ffn)
                t = {}
                for sp in (False, True):
                    t[("up", sp)] = bench(lambda: f.up(sp))
                    t[("down", sp)] = bench(lambda: f.down(sp))
                    t[("ffn", sp)] = bench(lambda: (f.up(sp), f.down(sp)))
                bound = 3 / 2.5 if glu else 2 / 1.5
                print(f"{act:7s}{name:10s}{M:6d} | {t_torch:7.3f} | "
                      f"{t['up', False]:6.3f}{t['down', False]:7.3f}{t['ffn', False]:7.3f} | "
                      f"{t['up', True]:6.3f}{t['down', True]:7.3f}{t['ffn', True]:7.3f} | "
                      f"{t['down', False] / t['down', True]:6.2f}x{t['up', False] / t['up', True]:5.2f}x"
                      f"{t['ffn', False] / t['ffn', True]:6.2f}x{bound:5.2f}x | "
                      f"dense err {e_dense:.1e}, sp-gemm err {e_down:.1e}, sel flip {flip:.1e}, prune err {e_prune:.2f}",
                      flush=True)
                del f
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
