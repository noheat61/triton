"""DFSS (dynamic 2:4 attention) fused into a FlashAttention forward, written naively.

"Naive" means: only existing Triton ops plus tl.dot_sparse, no compiler changes.
The point is to see what the compiler makes of the 2:4 selection / compression /
metadata packing that sits between the two dots, compared with the same kernel
using a dense P @ V.

DFSS semantics (per query row): split the scores of one KV block into groups of
four consecutive keys, keep the two largest of each group, softmax over the kept
ones only, and multiply by V with the 2:4 sparse P.

On mma.sp targets triton-sparse-group-permute rewrites this kernel so that each
group of four keys sits in one thread and packs the metadata with a reduction
(see dfss_flash_perm.py for the same thing done by hand). Set TRITON_DISABLE_SPARSE_GROUP_PERMUTE=1 to see the kernel as
written. `ir` compiles without the divisibility hints a launch adds, so its
counts are indicative only.

Usage:
    python dfss_flash_naive.py ir   [--cc 86 89 120] [--out DIR]   # compile only, dump IR + stats
    python dfss_flash_naive.py run                                   # correctness + timing on local GPU
"""
import argparse
import math
import os
import re

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _prune_2_4(s, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Top-2 of every 4 consecutive columns of s.

    Returns the kept values in increasing column order, [BLOCK_M, BLOCK_N // 2],
    and the tl.dot_sparse metadata, [BLOCK_M, BLOCK_N // 16] int16.
    """
    G: tl.constexpr = BLOCK_N // 4
    # [M, G, 4] -> four [M, G] tensors x0..x3 (column 4g + i).
    t = tl.reshape(s, (BLOCK_M, G, 2, 2))
    ev, od = tl.split(t)          # ev = (x0, x2), od = (x1, x3)
    x0, x2 = tl.split(ev)
    x1, x3 = tl.split(od)

    # x_i is kept iff fewer than two others beat it (ties go to the lower index).
    r0 = (x1 > x0).to(tl.int32) + (x2 > x0).to(tl.int32) + (x3 > x0).to(tl.int32)
    r1 = (x0 >= x1).to(tl.int32) + (x2 > x1).to(tl.int32) + (x3 > x1).to(tl.int32)
    r2 = (x0 >= x2).to(tl.int32) + (x1 >= x2).to(tl.int32) + (x3 > x2).to(tl.int32)
    k0 = r0 < 2
    k1 = r1 < 2
    k2 = r2 < 2

    # Lower kept index i0 and upper kept index i1, and their values.
    i0 = tl.where(k0, 0, tl.where(k1, 1, 2))
    i1 = tl.where(k0, tl.where(k1, 1, tl.where(k2, 2, 3)), tl.where(k1, tl.where(k2, 2, 3), 3))
    v0 = tl.where(i0 == 0, x0, tl.where(i0 == 1, x1, x2))
    v1 = tl.where(i1 == 1, x1, tl.where(i1 == 2, x2, x3))

    # Values: interleave (v0, v1) per group -> [M, 2G] = [M, BLOCK_N // 2].
    vals = tl.reshape(tl.join(v0, v1), (BLOCK_M, BLOCK_N // 2))

    # Metadata: nibble = i0 | i1 << 2, four nibbles per int16 (group 4q+j at bits 4j).
    nib = i0 | (i1 << 2)
    n = tl.reshape(nib, (BLOCK_M, G // 4, 2, 2))
    ne, no = tl.split(n)          # ne = (n0, n2), no = (n1, n3)
    n0, n2 = tl.split(ne)
    n1, n3 = tl.split(no)
    meta = (n0 | (n1 << 4) | (n2 << 8) | (n3 << 12)).to(tl.int16)
    return vals, meta


@triton.jit
def attn_fwd(Q, K, V, O, sm_scale, N_CTX,
             stride_qz, stride_qm, stride_kz, stride_kn, stride_vz, stride_vn, stride_oz, stride_om,
             HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPARSE: tl.constexpr):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + off_z * stride_qz + offs_m[:, None] * stride_qm + offs_d[None, :])
    k_ptrs = K + off_z * stride_kz + offs_n[None, :] * stride_kn + offs_d[:, None]
    v_ptrs = V + off_z * stride_vz + offs_n[:, None] * stride_vn + offs_d[None, :]

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504

    for start_n in range(0, N_CTX, BLOCK_N):
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)
        s = tl.dot(q, k) * qk_scale
        if SPARSE:
            sv, meta = _prune_2_4(s, BLOCK_M, BLOCK_N)
            m_new = tl.maximum(m_i, tl.max(sv, 1))
            p = tl.math.exp2(sv - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot_sparse(p.to(tl.float16), v, meta, acc)
        else:
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.math.exp2(s - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn

    acc = acc / l_i[:, None]
    tl.store(O + off_z * stride_oz + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(tl.float16))


SIG = {
    "Q": "*fp16", "K": "*fp16", "V": "*fp16", "O": "*fp16", "sm_scale": "fp32", "N_CTX": "i32",
    "stride_qz": "i32", "stride_qm": "i32", "stride_kz": "i32", "stride_kn": "i32",
    "stride_vz": "i32", "stride_vn": "i32", "stride_oz": "i32", "stride_om": "i32",
    "HEAD_DIM": "constexpr", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "SPARSE": "constexpr",
}


def compile_only(cc, sparse, head_dim=64, block_m=64, block_n=64, num_warps=4, num_stages=2):
    src = ASTSource(fn=attn_fwd, signature=SIG, constexprs={
        "HEAD_DIM": head_dim, "BLOCK_M": block_m, "BLOCK_N": block_n, "SPARSE": sparse})
    return triton.compile(src, target=GPUTarget("cuda", cc, 32),
                          options={"num_warps": num_warps, "num_stages": num_stages})


def ir_stats(k):
    ttgir, ptx = k.asm["ttgir"], k.asm["ptx"]
    loop = ttgir[ttgir.find("scf.for"):]
    return {
        "ttgir convert_layout (loop)": loop.count("ttg.convert_layout"),
        "ttgir local_alloc (all)": ttgir.count("ttg.local_alloc"),
        "ptx mma.sp": len(re.findall(r"mma\.sp", ptx)),
        "ptx mma (dense)": len(re.findall(r"mma\.sync\.aligned", ptx)),
        "ptx st.shared": len(re.findall(r"\bst\.shared", ptx)),
        "ptx ld.shared": len(re.findall(r"\bld\.shared", ptx)),
        "ptx ldmatrix": ptx.count("ldmatrix"),
        "ptx shfl": ptx.count("shfl.sync"),
        "ptx bar.sync": len(re.findall(r"\bbar\.sync|barrier\.sync", ptx)),
        "shared mem (B)": k.metadata.shared,
        "regs/spills": f"{getattr(k, 'n_regs', '?')}/{getattr(k, 'n_spills', '?')}",
    }


def cmd_ir(args):
    os.makedirs(args.out, exist_ok=True)
    for cc in args.cc:
        rows = {}
        for sparse in (False, True):
            k = compile_only(cc, sparse, args.head_dim, args.block_m, args.block_n, args.num_warps)
            tag = f"sm{cc}_{'sparse' if sparse else 'dense'}"
            for ext in ("ttgir", "llir", "ptx"):
                with open(os.path.join(args.out, f"{tag}.{ext}"), "w") as f:
                    f.write(k.asm[ext])
            rows["sparse" if sparse else "dense"] = ir_stats(k)
        print(f"\n=== sm_{cc}  (D={args.head_dim}, BLOCK={args.block_m}x{args.block_n}, warps={args.num_warps}) ===")
        print(f"{'':32s}{'dense':>12s}{'naive sparse':>14s}")
        for key in rows["dense"]:
            print(f"{key:32s}{str(rows['dense'][key]):>12s}{str(rows['sparse'][key]):>14s}")
    print(f"\nIR written to {os.path.abspath(args.out)}")


def ref_attention(q, k, v, sm_scale, sparse):
    s = (q.float() @ k.float().transpose(-1, -2)) * sm_scale
    if sparse:
        g = s.view(*s.shape[:-1], -1, 4)
        idx = g.topk(2, dim=-1).indices
        mask = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, idx, True)
        s = g.masked_fill(~mask, float("-inf")).view_as(s)
    p = torch.softmax(s, -1)
    return (p.half().float() @ v.float()).half()


def launch(q, k, v, sparse, block_m, block_n, num_warps, num_stages):
    Z, N, D = q.shape
    o = torch.empty_like(q)
    grid = (N // block_m, Z)
    attn_fwd[grid](q, k, v, o, 1.0 / math.sqrt(D), N,
                   q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                   v.stride(0), v.stride(1), o.stride(0), o.stride(1),
                   HEAD_DIM=D, BLOCK_M=block_m, BLOCK_N=block_n, SPARSE=sparse,
                   num_warps=num_warps, num_stages=num_stages)
    return o


def cmd_run(args):
    torch.manual_seed(0)
    D = args.head_dim
    for Z, N in [(16, 1024), (8, 4096), (2, 16384)]:
        q, k, v = (torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
        line = f"Z={Z:3d} N={N:6d} D={D}:"
        times = {}
        for sparse in (False, True):
            o = launch(q, k, v, sparse, args.block_m, args.block_n, args.num_warps, args.num_stages)
            ref = ref_attention(q, k, v, 1.0 / math.sqrt(D), sparse)
            err = (o.float() - ref.float()).abs().max().item()
            ms = triton.testing.do_bench(
                lambda: launch(q, k, v, sparse, args.block_m, args.block_n, args.num_warps, args.num_stages))
            times[sparse] = ms
            line += f"  {'sparse' if sparse else 'dense'} {ms:7.3f} ms (max err {err:.1e})"
        line += f"  sparse/dense = {times[False] / times[True]:.2f}x"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ir", "run"])
    ap.add_argument("--cc", type=int, nargs="+", default=[86, 89, 120])
    ap.add_argument("--out", default="dfss_flash_ir")
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--block-m", type=int, default=64)
    ap.add_argument("--block-n", type=int, default=64)
    ap.add_argument("--num-warps", type=int, default=4)
    ap.add_argument("--num-stages", type=int, default=2)
    args = ap.parse_args()
    cmd_ir(args) if args.cmd == "ir" else cmd_run(args)
