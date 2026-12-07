"""Causal GQA DFSS kernel with each hand-tuning step of dfss_llm_prefill.py as a switch.

fwd_naive with every switch off is the kernel as one would first write it:
pointers rebuilt from the key index every iteration (K1), a masked q load (K2),
(row block, head) launch order (K3), every score scaled before selection (K4),
K/V loads masked in every iteration, and rank-based 2:4 selection (K5,
dfss_flash_naive._prune_2_4). The switches:

  SEL      0 rank selection, 1 hand tournament of dfss_llm_prefill.py,
           2 tl.sparsify_2_4
  LATE     K4: select and take the max on unscaled scores, scale inside exp2
  KVMASK   mask the K/V loads off the diagonal too (False: diagonal only)
  GROUPED  K3: the query heads that share a K/V head go out back to back

K1 and K2 are not switches here: with the current compiler they make no
difference to the sparse kernel (DFSS_FLASH_ATTN.md, 11/17), and K1 slows the
dense one. launch(kind="opt") runs dfss_llm_prefill.py's own kernel, which has
all of K1-K5.

Used by dfss_ablation.py; `python dfss_causal_naive.py` checks every variant
against the hand-tuned kernel.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import dfss_llm_prefill as P  # noqa: E402
from dfss_flash_naive import _prune_2_4  # noqa: E402


@triton.jit
def _blocks_naive(acc, l_i, m_i, q, k_base, v_base, lo, hi, offs_m, offs_n, offs_d, stride_kn, stride_vn, qk_scale,
                  N_CTX, MASK: tl.constexpr, SPARSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  SEL: tl.constexpr, LATE: tl.constexpr, KVMASK: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = k_base + cols[None, :] * stride_kn + offs_d[:, None]
        v_ptrs = v_base + cols[:, None] * stride_vn + offs_d[None, :]
        if MASK or KVMASK:
            k = tl.load(k_ptrs, mask=cols[None, :] < N_CTX, other=0.0)
            v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX, other=0.0)
        else:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        s = tl.dot(q, k)
        if not LATE:
            s = s * qk_scale
        if MASK:
            s = tl.where((cols[None, :] <= offs_m[:, None]) & (cols[None, :] < N_CTX), s, float("-inf"))
        if SPARSE:
            if SEL == 2:
                s, meta = tl.sparsify_2_4(s)
                rmax = tl.max(s, 1)
            elif SEL == 1:
                s, meta, rmax = P._prune_2_4_tournament(s, BLOCK_M, BLOCK_N)
            else:
                s, meta = _prune_2_4(s, BLOCK_M, BLOCK_N)
                rmax = tl.max(s, 1)
        else:
            rmax = tl.max(s, 1)
        if LATE:
            m_new = tl.maximum(m_i, rmax * qk_scale)
            p = tl.math.exp2(s * qk_scale - m_new[:, None])
        else:
            m_new = tl.maximum(m_i, rmax)
            p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if SPARSE:
            acc = tl.dot_sparse(p.to(v.dtype), v, meta, acc)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def fwd_naive(Q, K, V, O, sm_scale, N_CTX, H, GROUP, sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, sob, soh, som,
              HEAD_DIM: tl.constexpr, SPARSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              SEL: tl.constexpr, LATE: tl.constexpr, KVMASK: tl.constexpr, GROUPED: tl.constexpr):
    if GROUPED:
        num_m = tl.num_programs(0) // GROUP
        pid = tl.program_id(0)
        g = pid % GROUP
        start_m = num_m - 1 - (pid // GROUP) % num_m
        off_bkh = tl.program_id(1)
        off_b = off_bkh // (H // GROUP)
        off_kh = off_bkh % (H // GROUP)
        off_h = off_kh * GROUP + g
    else:
        start_m = tl.program_id(0)
        off_b = tl.program_id(1) // H
        off_h = tl.program_id(1) % H
        off_kh = off_h // GROUP
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_b * sqb + off_h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=offs_m[:, None] < N_CTX,
                other=0.0)
    k_base = K + off_b * skb + off_kh * skh
    v_base = V + off_b * svb + off_kh * svh
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504
    lo = start_m * BLOCK_M
    acc, l_i, m_i = _blocks_naive(acc, l_i, m_i, q, k_base, v_base, 0, lo, offs_m, offs_n, offs_d, skn, svn, qk_scale,
                                  N_CTX, False, SPARSE, BLOCK_M, BLOCK_N, SEL, LATE, KVMASK)
    acc, l_i, m_i = _blocks_naive(acc, l_i, m_i, q, k_base, v_base, lo, lo + BLOCK_M, offs_m, offs_n, offs_d, skn, svn,
                                  qk_scale, N_CTX, True, SPARSE, BLOCK_M, BLOCK_N, SEL, LATE, KVMASK)
    acc = acc / l_i[:, None]
    tl.store(O + off_b * sob + off_h * soh + offs_m[:, None] * som + offs_d[None, :], acc.to(O.dtype.element_ty),
             mask=offs_m[:, None] < N_CTX)


CFG = (P.CFG["BLOCK_M"], P.CFG["BLOCK_N"], P.CFG["num_warps"], P.CFG["num_stages"])


def launch(q, k, v, sparse, cfg=CFG, kind="naive", sel=0, late=False, kvmask=True, grouped=False):
    """q [B, H, N, D], k/v [B, Hkv, N, D]."""
    B, H, N, D = q.shape
    bm, bn, w, s = cfg
    o = torch.empty_like(q)
    G = H // k.shape[1]
    args = (q, k, v, o, D**-0.5, N, H, G, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *o.stride()[:3])
    if kind == "naive":
        grid = (triton.cdiv(N, bm) * G, B * k.shape[1]) if grouped else (triton.cdiv(N, bm), B * H)
        fwd_naive[grid](*args, HEAD_DIM=D, SPARSE=sparse, BLOCK_M=bm, BLOCK_N=bn, SEL=sel, LATE=late, KVMASK=kvmask,
                        GROUPED=grouped, num_warps=w, num_stages=s)
    else:
        P.causal_attn_fwd[(triton.cdiv(N, bm) * G, B * k.shape[1])](*args, HEAD_DIM=D, SPARSE=sparse, GROUPED=True,
                                                                        BLOCK_M=bm, BLOCK_N=bn, num_warps=w,
                                                                        num_stages=s)
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    N, H, D = 1000, 12, 64
    q = torch.randn(1, H, N, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, N, D, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 2, N, D, device="cuda", dtype=torch.float16)
    cfg = CFG
    for sparse in (False, True):
        ref = launch(q, k, v, sparse, cfg, kind="opt").float()
        for sel in ((0, 1, 2) if sparse else (0, )):
            for late in (False, True):
                for kvmask in (False, True):
                    for grouped in (False, True):
                        o = launch(q, k, v, sparse, cfg, sel=sel, late=late, kvmask=kvmask, grouped=grouped).float()
                        err = (o - ref).abs().max().item()
                        # Scaling before or after selection rounds differently, which
                        # can flip near-ties; everything else is exact.
                        assert err < 2e-2, (sparse, sel, late, kvmask, grouped, err)
    print("all variants match dfss_llm_prefill's kernel")
