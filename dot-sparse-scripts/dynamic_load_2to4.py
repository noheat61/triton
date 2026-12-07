"""Dynamic 2:4 on a loaded operand: prune A inside the GEMM kernel.

C = prune_2_4(A) @ B, where A [M, K] is read dense from memory and every tile is
pruned to 2:4 along K (tl.sparsify_2_4, by magnitude) right before tl.dot_sparse.
This is the "load -> prune -> sparse MMA in one kernel" form of dynamic 2:4
(e.g. activation sparsity without a separate compression pass). Compared with

  dense    C = A @ B with tl.dot (what one runs without sparsity)
  static   C = tl.dot_sparse(Ac, B, meta) on A compressed beforehand (Step 1,
           the speed bound: half of A's bytes, no selection)
  dynamic  the kernel above

All three share one autotune config set. Speed is the median of interleaved
rounds of triton.testing.do_bench.

Usage: python dynamic_load_2to4.py [--shapes MxNxK ...] [--rounds 3] [--dtype float16|bfloat16] [--b-kmajor]
"""
import argparse
import statistics

import torch
import triton
import triton.language as tl

# (M, N, K): square GEMMs, then Qwen2.5-0.5B / 1.5B / Llama-7B FFN up and down
# projections at 8192 tokens, with the pruned operand being the activation.
SHAPES = [
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (8192, 4864, 896),
    (8192, 896, 4864),
    (8192, 8960, 1536),
    (8192, 1536, 8960),
    (8192, 11008, 4096),
    (8192, 4096, 11008),
]


def configs():
    out = []
    for bm, bn, bk, w, s in [
        (128, 128, 32, 4, 3), (128, 128, 32, 8, 3), (128, 128, 32, 4, 4),
        (128, 64, 32, 4, 4), (64, 128, 32, 4, 4), (128, 128, 64, 8, 3),
        (128, 64, 64, 4, 3), (64, 128, 64, 4, 3), (64, 64, 64, 4, 4),
        (128, 256, 32, 8, 3), (256, 128, 32, 8, 3),
        (128, 128, 128, 8, 2), (128, 64, 128, 4, 3), (64, 128, 128, 4, 3), (128, 128, 64, 4, 3),
        (128, 256, 64, 8, 2),
        # small M (decode-like batches); pruned by _divides for M >= 1024
        (16, 64, 64, 4, 4), (16, 128, 64, 4, 4), (16, 64, 128, 4, 3), (16, 128, 128, 4, 3),
        (32, 64, 64, 4, 4), (32, 128, 64, 4, 4), (32, 64, 128, 4, 3), (32, 128, 128, 4, 3),
        (64, 64, 128, 4, 3), (16, 256, 64, 4, 3), (32, 256, 64, 8, 3),
    ]:
        out.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8}, num_warps=w, num_stages=s))
    return out


def _divides(cfgs, named_args, **kw):
    M = named_args["M"]
    return [c for c in cfgs if named_args["K"] % c.kwargs["BK"] == 0 and named_args["N"] % c.kwargs["BN"] == 0
            and M % c.kwargs["BM"] == 0 and (M < 1024 or c.kwargs["BM"] >= 64)]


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


# MODE 0 dense, 1 static (A pre-compressed), 2 dynamic (prune the loaded A tile)
@triton.autotune(configs(), key=["M", "N", "K", "MODE"], prune_configs_by={"early_config_prune": _divides})
@triton.jit
def gemm(a, ac, meta, b, c, M, N, K, sbk, sbn, MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
         GROUP_M: tl.constexpr):
    pid_m, pid_n = _tile_ids(M, N, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    bp = b + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), tl.float32)
    if MODE == 1:
        ap = ac + rm[:, None] * (K // 2) + tl.arange(0, BK // 2)[None, :]
        mp = meta + rm[:, None] * (K // 16) + tl.arange(0, BK // 16)[None, :]
        for _ in range(0, K, BK):
            acc = tl.dot_sparse(tl.load(ap), tl.load(bp), tl.load(mp), acc)
            ap += BK // 2
            mp += BK // 16
            bp += BK * sbk
    else:
        ap = a + rm[:, None] * K + rk[None, :]
        for _ in range(0, K, BK):
            x = tl.load(ap)
            if MODE == 2:
                vals, m = tl.sparsify_2_4(x, by_magnitude=True)
                acc = tl.dot_sparse(vals, tl.load(bp), m, acc)
            else:
                acc = tl.dot(x, tl.load(bp), acc)
            ap += BK
            bp += BK * sbk
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(c.dtype.element_ty))


def keep_mask(a):
    """2:4 by magnitude along the last dim, ties to the lower index (tl.sparsify_2_4 semantics)."""
    M, K = a.shape
    g = a.float().abs().view(M, K // 4, 4)
    beats = (g[..., None, :] > g[..., :, None]) | ((g[..., None, :] == g[..., :, None]) &
                                                     (torch.arange(4, device=a.device)[None, :] <
                                                      torch.arange(4, device=a.device)[:, None]))
    return beats.sum(-1) < 2  # [M, K/4, 4]: element i is kept iff fewer than two others beat it


def compress(a):
    M, K = a.shape
    keep = keep_mask(a)
    idx = torch.arange(4, device=a.device).expand_as(keep)
    big = torch.full_like(idx, 99)
    i0 = torch.where(keep, idx, big).min(-1).values
    i1 = torch.where(keep, idx, -big).max(-1).values
    g = a.view(M, K // 4, 4)
    vals = torch.stack([g.gather(-1, i0[..., None])[..., 0], g.gather(-1, i1[..., None])[..., 0]], -1)
    nib = (i0 | (i1 << 2)).view(M, K // 16, 4)
    packed = (nib << torch.tensor([0, 4, 8, 12], device=a.device)).sum(-1)
    packed = torch.where(packed >= 32768, packed - 65536, packed).to(torch.int16)
    return vals.reshape(M, K // 2).contiguous(), packed.contiguous(), keep


def run(mode, a, ac, meta, b, c):
    M, K = a.shape
    N = b.shape[1]
    grid = lambda m: (triton.cdiv(M, m["BM"]) * triton.cdiv(N, m["BN"]), )
    gemm[grid](a, ac, meta, b, c, M, N, K, b.stride(0), b.stride(1), MODE=mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=None, help="MxNxK")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--b-kmajor", action="store_true",
                    help="B stored [N, K] (K contiguous), as nn.Linear weights and as x for W @ x^T")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes] if args.shapes else SHAPES
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(0), args.dtype, "B k-major" if args.b_kmajor else "B n-major", f"(median of {args.rounds} interleaved rounds, ms)")
    print(f"{'M x N x K':>20s} | {'dense':>7s} {'static':>7s} {'dynamic':>7s} | {'static/dense':>12s} "
          f"{'dyn/dense':>9s} {'dyn/static':>10s} | err")
    for M, N, K in shapes:
        a = torch.randn(M, K, device="cuda", dtype=dtype)
        b = (torch.randn(K, N, device="cuda") / K**0.5).to(dtype)
        if args.b_kmajor:
            b = b.t().contiguous().t()
        ac, meta, keep = compress(a)
        outs = {m: torch.empty(M, N, device="cuda", dtype=dtype) for m in range(3)}
        for m in range(3):
            run(m, a, ac, meta, b, outs[m])
        torch.cuda.synchronize()
        ref = (a.float() * keep.view(M, K)) @ b.float()
        rel = lambda x: ((x.float() - ref).norm() / ref.norm()).item()
        err = max(rel(outs[1]), rel(outs[2]))
        assert err < 1e-2, (M, N, K, rel(outs[1]), rel(outs[2]))
        times = {m: [] for m in range(3)}
        for _ in range(args.rounds):
            for m in range(3):
                times[m].append(triton.testing.do_bench(lambda: run(m, a, ac, meta, b, outs[m]), warmup=50,
                                                        rep=300))
        t = {m: statistics.median(v) for m, v in times.items()}
        print(f"{f'{M} x {N} x {K}':>20s} | {t[0]:7.3f} {t[1]:7.3f} {t[2]:7.3f} | {t[0] / t[1]:11.2f}x "
              f"{t[0] / t[2]:8.2f}x {t[1] / t[2]:9.2f}x | {err:.1e}")


if __name__ == "__main__":
    main()
