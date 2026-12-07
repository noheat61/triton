"""DFSS FlashAttention with a key permutation that keeps 2:4 selection in registers.

In dfss_flash_naive.py every group of four consecutive keys is split across two
lanes of the MMAv2 accumulator (a thread holds columns 2t, 2t+1, 2t+8, 2t+9 of
each 16-column chunk), so the top-2 selection forces layout conversions and the
compressed P goes through shared memory before tl.dot_sparse.

Here K is loaded with its rows permuted so that physical score column

    p = 32c + 16a1 + 8a0 + 2t + b      holds key   32c + 16a1 + 4t + 2a0 + b.

A thread then owns all four keys of groups 8c + t and 8c + 4 + t, the compressed
values land in exactly the MMAv2 A-operand layout (compressed column 2g + j),
and V is read in its natural order. The result is the same DFSS semantics
(groups of four consecutive keys) as the naive kernel.

Usage:
    python dfss_flash_perm.py ir  [--cc 86 89 120] [--out DIR]
    python dfss_flash_perm.py run
    python dfss_flash_perm.py sweep  [--head-dim 64]                  # best config of each kernel
"""
import argparse
import math
import os

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import dfss_flash_naive as naive


@triton.jit
def _key_perm(BLOCK_N: tl.constexpr):
    """Key index stored at each physical score column (see module docstring)."""
    p = tl.arange(0, BLOCK_N)
    r = p % 32
    return p - r + ((r >> 4) & 1) * 16 + ((r >> 1) & 3) * 4 + ((r >> 3) & 1) * 2 + (r & 1)


@triton.jit
def _prune_2_4_perm(s, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, TOURNAMENT: tl.constexpr):
    """Top-2 of every group of four keys of s, whose columns are in _key_perm order.

    Ties go to the lower key index. TOURNAMENT picks the same pair as the rank
    count of dfss_flash_naive.py with five comparisons instead of nine.

    Returns the kept values [BLOCK_M, BLOCK_N // 2] in key order and the
    tl.dot_sparse metadata [BLOCK_M, BLOCK_N // 16] int16.
    """
    G: tl.constexpr = BLOCK_N // 4
    # [M, c, a1, a0, t, b] -> [M, c, a1, t, a0, b] -> [M, G, 2, 2]; g = 8c + 4a1 + t, key 4g + 2a0 + b.
    t = tl.reshape(s, (BLOCK_M, BLOCK_N // 32, 2, 2, 4, 2))
    t = tl.permute(t, (0, 1, 2, 4, 3, 5))
    t = tl.reshape(t, (BLOCK_M, G, 2, 2))
    ev, od = tl.split(t)          # ev = (x0, x2), od = (x1, x3)
    x0, x2 = tl.split(ev)
    x1, x3 = tl.split(od)

    if TOURNAMENT:
        # Winner and loser of (x0, x1) and of (x2, x3); the pair winners meet for first
        # place, and second place is the loser of that match's own pair or the other winner.
        h01 = x1 > x0
        h23 = x3 > x2
        w01 = tl.maximum(x0, x1)
        l01 = tl.minimum(x0, x1)
        w23 = tl.maximum(x2, x3)
        l23 = tl.minimum(x2, x3)
        a_wins = w01 >= w23
        both01 = a_wins & (l01 >= w23)
        both23 = (w01 < w23) & (l23 > w01)
        i0 = tl.where(both01, 0, tl.where(both23, 2, h01.to(tl.int32)))
        i1 = tl.where(both01, 1, tl.where(both23, 3, 2 + h23.to(tl.int32)))
        v0 = tl.where(both01, x0, tl.where(both23, x2, w01))
        v1 = tl.where(both01, x1, tl.where(both23, x3, w23))
    else:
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

    # Groups 4q..4q+3 sit in four different lanes; OR their nibbles with a reduction.
    nib = tl.reshape(i0 | (i1 << 2), (BLOCK_M, G // 4, 4))
    shift = (tl.arange(0, 4) * 4)[None, None, :]
    meta = tl.sum(nib << shift, axis=2).to(tl.int16)
    return vals, meta


@triton.jit
def attn_fwd(Q, K, V, O, sm_scale, N_CTX,
             stride_qz, stride_qm, stride_kz, stride_kn, stride_vz, stride_vn, stride_oz, stride_om,
             HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPARSE: tl.constexpr,
             TOURNAMENT: tl.constexpr):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + off_z * stride_qz + offs_m[:, None] * stride_qm + offs_d[None, :])
    k_ptrs = K + off_z * stride_kz + _key_perm(BLOCK_N)[None, :] * stride_kn + offs_d[:, None]
    v_ptrs = V + off_z * stride_vz + offs_n[:, None] * stride_vn + offs_d[None, :]

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504

    for start_n in range(0, N_CTX, BLOCK_N):
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)
        s = tl.dot(q, k) * qk_scale
        sv, meta = _prune_2_4_perm(s, BLOCK_M, BLOCK_N, TOURNAMENT)
        m_new = tl.maximum(m_i, tl.max(sv, 1))
        p = tl.math.exp2(sv - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot_sparse(p.to(tl.float16), v, meta, acc)
        m_i = m_new
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn

    acc = acc / l_i[:, None]
    tl.store(O + off_z * stride_oz + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(tl.float16))


def compile_only(cc, head_dim=64, block_m=64, block_n=64, num_warps=4, num_stages=2, tournament=False):
    src = ASTSource(fn=attn_fwd, signature={**naive.SIG, "TOURNAMENT": "constexpr"}, constexprs={
        "HEAD_DIM": head_dim, "BLOCK_M": block_m, "BLOCK_N": block_n, "SPARSE": True,
        "TOURNAMENT": tournament})
    return triton.compile(src, target=GPUTarget("cuda", cc, 32),
                          options={"num_warps": num_warps, "num_stages": num_stages})


def launch(q, k, v, block_m, block_n, num_warps, num_stages, tournament=False):
    Z, N, D = q.shape
    o = torch.empty_like(q)
    attn_fwd[(N // block_m, Z)](q, k, v, o, 1.0 / math.sqrt(D), N,
                                q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                                v.stride(0), v.stride(1), o.stride(0), o.stride(1),
                                HEAD_DIM=D, BLOCK_M=block_m, BLOCK_N=block_n, SPARSE=True,
                                TOURNAMENT=tournament, num_warps=num_warps, num_stages=num_stages)
    return o


def cmd_ir(args):
    os.makedirs(args.out, exist_ok=True)
    for cc in args.cc:
        cfg = (args.head_dim, args.block_m, args.block_n, args.num_warps)
        rows = {
            "dense": naive.ir_stats(naive.compile_only(cc, False, *cfg)),
            "naive": naive.ir_stats(naive.compile_only(cc, True, *cfg)),
        }
        for name, tournament in (("perm", False), ("perm+tour", True)):
            k = compile_only(cc, *cfg, tournament=tournament)
            for ext in ("ttgir", "llir", "ptx"):
                with open(os.path.join(args.out, f"sm{cc}_{name}.{ext}"), "w") as f:
                    f.write(k.asm[ext])
            rows[name] = naive.ir_stats(k)
        print(f"\n=== sm_{cc}  (D={args.head_dim}, BLOCK={args.block_m}x{args.block_n}, warps={args.num_warps}) ===")
        print(f"{'':32s}" + "".join(f"{name:>12s}" for name in rows))
        for key in rows["dense"]:
            print(f"{key:32s}" + "".join(f"{str(r[key]):>12s}" for r in rows.values()))
    print(f"\nIR written to {os.path.abspath(args.out)}")


def cmd_run(args):
    torch.manual_seed(0)
    D = args.head_dim
    cfg = (args.block_m, args.block_n, args.num_warps, args.num_stages)
    for Z, N in [(16, 1024), (8, 4096), (2, 16384)]:
        q, k, v = (torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
        ref = naive.ref_attention(q, k, v, 1.0 / math.sqrt(D), True)
        runs = {
            "dense": lambda: naive.launch(q, k, v, False, *cfg),
            "naive": lambda: naive.launch(q, k, v, True, *cfg),
            "perm": lambda: launch(q, k, v, *cfg),
            "perm+tour": lambda: launch(q, k, v, *cfg, tournament=True),
        }
        times = {name: triton.testing.do_bench(fn) for name, fn in runs.items()}
        err = max((runs[n]().float() - ref.float()).abs().max().item() for n in ("perm", "perm+tour"))
        print(f"Z={Z:3d} N={N:6d} D={D}:  " + "  ".join(f"{n} {t:7.3f} ms" for n, t in times.items())
              + f"  (perm max err {err:.1e})  perm+tour/dense = {times['dense'] / times['perm+tour']:.2f}x")


SWEEP = [(bm, bn, w, st) for bm in (64, 128) for bn in (32, 64, 128) for w in (4, 8) for st in (1, 2, 3)]


def cmd_sweep(args):
    """Best config of each kernel per shape, so the speedup is not an artifact of one config."""
    torch.manual_seed(0)
    D = args.head_dim
    for Z, N in [(16, 1024), (8, 4096), (2, 16384)]:
        q, k, v = (torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
        best = {}
        for name, fn in (("dense", lambda c: naive.launch(q, k, v, False, *c)),
                         ("naive", lambda c: naive.launch(q, k, v, True, *c)),
                         ("perm", lambda c: launch(q, k, v, *c)),
                         ("perm+tour", lambda c: launch(q, k, v, *c, tournament=True))):
            for cfg in SWEEP:
                try:
                    ms = triton.testing.do_bench(lambda: fn(cfg))
                except Exception:  # out of shared memory / registers
                    continue
                if name not in best or ms < best[name][0]:
                    best[name] = (ms, cfg)
        print(f"Z={Z:3d} N={N:6d} D={D}:  " + "  ".join(
            f"{n} {ms:7.3f} ms {cfg}" for n, (ms, cfg) in best.items())
            + f"  perm+tour/dense = {best['dense'][0] / best['perm+tour'][0]:.2f}x", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ir", "run", "sweep"])
    ap.add_argument("--cc", type=int, nargs="+", default=[86, 89, 120])
    ap.add_argument("--out", default="dfss_flash_ir")
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--block-m", type=int, default=64)
    ap.add_argument("--block-n", type=int, default=64)
    ap.add_argument("--num-warps", type=int, default=4)
    ap.add_argument("--num-stages", type=int, default=2)
    args = ap.parse_args()
    {"ir": cmd_ir, "run": cmd_run, "sweep": cmd_sweep}[args.cmd](args)
