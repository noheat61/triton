"""Causal DFSS FlashAttention and its end-to-end effect on LLM prefill.

The kernel is the naive DFSS kernel of dfss_flash_naive.py made causal, with
GQA and any sequence length: blocks strictly below the diagonal run without
masks, the BLOCK_M // BLOCK_N blocks on the diagonal mask key > query (and
key >= N_CTX) to -inf before the 2:4 selection, as dfss_quality.py does.

`check` compares the kernel with the PyTorch reference of dfss_quality.py.
`prefill` registers the kernel as a transformers attention implementation and
times one prefill forward (batch 1, logits for the last token only) against
the same kernel with a dense P @ V and against SDPA.

Usage:
    python dfss_llm_prefill.py check
    python dfss_llm_prefill.py prefill [--models Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B] [--lens 1024 ...]
"""
import argparse
import math

import torch
import triton
import triton.language as tl
from transformers import AttentionInterface, AutoModelForCausalLM

from dfss_quality import make_attention

GROUPED_ORDER = True
# causal_attention uses dfss_causal_naive's simple kernel unless this is set.
HAND_TUNED = False

# One fixed launch config for every kernel and shape, no autotuning: so that a
# comparison measures the kernels, not which config each one happened to pick.
# 64x32, 4 warps, 3 stages was the most frequent winner of an earlier per-kernel
# search over 9 configs (dense and sparse, D=64/128, 8K/32K).
CFG = dict(BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=3)


@triton.jit
def _prune_2_4_tournament(s, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """_prune_2_4 of dfss_flash_naive.py (same pairs, ties to the lower key) with
    fewer ALU ops: the winners of (x0, x1) and (x2, x3) are kept unless one pair
    holds both of the top two, and the metadata nibble i0 | i1 << 2 comes straight
    from the comparisons rather than from the two indices (which compiled to ~50
    predicated moves per block). Also returns the row max, the max of the winners.
    """
    G: tl.constexpr = BLOCK_N // 4
    ev, od = tl.split(tl.reshape(s, (BLOCK_M, G, 2, 2)))
    x0, x2 = tl.split(ev)
    x1, x3 = tl.split(od)
    h01 = x1 > x0
    h23 = x3 > x2
    w01 = tl.maximum(x0, x1)
    l01 = tl.minimum(x0, x1)
    w23 = tl.maximum(x2, x3)
    l23 = tl.minimum(x2, x3)
    both01 = l01 >= w23  # implies w01 >= w23
    both23 = l23 > w01   # implies w23 > w01
    v0 = tl.where(both01, x0, tl.where(both23, x2, w01))
    v1 = tl.where(both01, x1, tl.where(both23, x3, w23))
    nib = tl.where(both01, 4, tl.where(both23, 14, 8 + h01.to(tl.int32) + 4 * h23.to(tl.int32)))
    vals = tl.reshape(tl.join(v0, v1), (BLOCK_M, BLOCK_N // 2))
    # Keep the split / shift / or packing: triton-sparse-group-permute turns it
    # into a reduction once the groups are spread over lanes.
    ne, no = tl.split(tl.reshape(nib, (BLOCK_M, G // 4, 2, 2)))
    n0, n2 = tl.split(ne)
    n1, n3 = tl.split(no)
    meta = (n0 | (n1 << 4) | (n2 << 8) | (n3 << 12)).to(tl.int16)
    return vals, meta, tl.max(tl.maximum(w01, w23), 1)


@triton.jit
def _blocks(acc, l_i, m_i, q, k_base, v_base, lo, hi, offs_m, offs_n, offs_d, stride_kn, stride_vn, qk_scale,
            N_CTX, MASK: tl.constexpr, SPARSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Advance the pointers rather than rebuilding them from the key index every
    # iteration. When this kernel used rank selection, the rebuild (~13 integer
    # ops per block) cost the sparse loop 1.14x -> 1.22x at D=64; with the current
    # compiler and selection it makes no difference (dfss_causal_naive.py).
    k_ptrs = k_base + (lo + offs_n)[None, :] * stride_kn + offs_d[:, None]
    v_ptrs = v_base + (lo + offs_n)[:, None] * stride_vn + offs_d[None, :]
    for start_n in range(lo, hi, BLOCK_N):
        if MASK:
            cols = start_n + offs_n
            k = tl.load(k_ptrs, mask=cols[None, :] < N_CTX, other=0.0)
            v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX, other=0.0)
        else:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        # Scores stay unscaled up to the softmax: qk_scale > 0 keeps the 2:4
        # selection and the max, and the kept half is scaled inside exp2's FFMA.
        s = tl.dot(q, k)
        if MASK:
            s = tl.where((cols[None, :] <= offs_m[:, None]) & (cols[None, :] < N_CTX), s, float("-inf"))
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
        if SPARSE:
            s, meta, row_max = _prune_2_4_tournament(s, BLOCK_M, BLOCK_N)
        else:
            row_max = tl.max(s, 1)
        m_new = tl.maximum(m_i, row_max * qk_scale)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s * qk_scale - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if SPARSE:
            acc = tl.dot_sparse(p.to(v.dtype), v, meta, acc)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def causal_attn_fwd(Q, K, V, O, sm_scale, N_CTX, H, GROUP,
                    stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn,
                    stride_vb, stride_vh, stride_vn, stride_ob, stride_oh, stride_om,
                    HEAD_DIM: tl.constexpr, SPARSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    GROUPED: tl.constexpr):
    if GROUPED:
        # The GROUP query heads that share a K/V head go out back to back for the
        # same row block, heaviest row blocks first, so they read the K/V prefix
        # from L2 together. Launching heads as (row block, head) leaves them far
        # apart; at 32K the L2 hit rate then falls to ~45% (95-98% at 8K) and the
        # sparse kernel, which saves only math, gets close to the DRAM roof.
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

    # Rows past N_CTX read row N_CTX - 1 instead of being masked; only the store
    # is masked. With an earlier compiler and selection, a masked q load made
    # ptxas (sm_86, D=128, 128x32, 8 warps) serialize the four QK HMMA chains of
    # the sparse loop (1.24x -> 1.07x of dense); it no longer does (0.97-1.04).
    rows = tl.minimum(offs_m, N_CTX - 1)
    q = tl.load(Q + off_b * stride_qb + off_h * stride_qh + rows[:, None] * stride_qm + offs_d[None, :])
    k_base = K + off_b * stride_kb + off_kh * stride_kh
    v_base = V + off_b * stride_vb + off_kh * stride_vh

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504

    lo = start_m * BLOCK_M
    acc, l_i, m_i = _blocks(acc, l_i, m_i, q, k_base, v_base, 0, lo, offs_m, offs_n, offs_d,
                            stride_kn, stride_vn, qk_scale, N_CTX, False, SPARSE, BLOCK_M, BLOCK_N)
    acc, l_i, m_i = _blocks(acc, l_i, m_i, q, k_base, v_base, lo, lo + BLOCK_M, offs_m, offs_n, offs_d,
                            stride_kn, stride_vn, qk_scale, N_CTX, True, SPARSE, BLOCK_M, BLOCK_N)

    acc = acc / l_i[:, None]
    tl.store(O + off_b * stride_ob + off_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def _simple_kernel():
    """dfss_causal_naive's kernel with grouped launch order (K3) and late scale
    (K4); the sparse variant selects with tl.sparsify_2_4. dfss_ablation.py
    measured it as fast as or faster than causal_attn_fwd for DFSS, and as the
    fastest dense kernel (causal_attn_fwd's pointer increments slow dense by 1-3%),
    so both sides of every comparison use it. causal_attn_fwd stays as the
    hand-tuned reference."""
    import dfss_causal_naive
    return dfss_causal_naive.fwd_naive


def causal_attention(q, k, v, sparse, sm_scale=None):
    """q [B, H, N, D], k/v [B, Hkv, N, D] -> [B, H, N, D]."""
    B, H, N, D = q.shape
    assert k.stride(-1) == 1 and v.stride(-1) == 1 and q.stride(-1) == 1
    o = torch.empty_like(q)
    sm_scale = sm_scale if sm_scale is not None else D**-0.5
    G = H // k.shape[1]
    num_m = triton.cdiv(N, CFG["BLOCK_M"])
    if not HAND_TUNED:
        _simple_kernel()[(num_m * G, B * k.shape[1])](q, k, v, o, sm_scale, N, H, G, *q.stride()[:3], *k.stride()[:3],
                                                      *v.stride()[:3], *o.stride()[:3], HEAD_DIM=D, SPARSE=sparse, SEL=2,
                                                      LATE=True, KVMASK=True, GROUPED=True, **CFG)
        return o
    grid = (num_m * G, B * k.shape[1]) if GROUPED_ORDER else (num_m, B * H)
    causal_attn_fwd[grid](q, k, v, o, sm_scale, N, H, G,
                          q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                          v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
                          HEAD_DIM=D, SPARSE=sparse, GROUPED=GROUPED_ORDER, **CFG)
    return o


def make_triton_attention(sparse):

    def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        # Batch 1 without padding: the causal mask is all the kernel needs.
        out = causal_attention(query, key, value, sparse, scaling)
        return out.transpose(1, 2), None

    return attention


AttentionInterface.register("triton_dense", make_triton_attention(False))
AttentionInterface.register("triton_dfss", make_triton_attention(True))


def cmd_check(args):
    torch.manual_seed(0)
    for D, H, Hkv, N in [(64, 14, 2, 1000), (64, 14, 2, 4096), (128, 12, 2, 777), (128, 12, 2, 2048), (64, 4, 4, 5)]:
        q = torch.randn(1, H, N, D, device="cuda", dtype=torch.float16)
        k, v = (torch.randn(1, Hkv, N, D, device="cuda", dtype=torch.float16) for _ in range(2))
        line = f"D={D:3d} H={H:2d}/{Hkv} N={N:5d}:"
        for sparse in (False, True):
            ref, _ = make_attention(sparse)(None, q, k, v, None)
            out = causal_attention(q, k, v, sparse).transpose(1, 2)
            err = (out.float() - ref.float()).abs().max().item()
            line += f"  {'dfss' if sparse else 'dense'} err {err:.1e}{' NaN!' if out.isnan().any() else ''}"
        print(line, flush=True)


@torch.no_grad()
def cmd_prefill(args):
    for name in args.models:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
        cfg = model.config
        H, Hkv, D, L = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads, cfg.num_hidden_layers
        print(f"\n=== {name}  (layers {L}, heads {H}/{Hkv}, D={D}) ===")
        print(f"{'len':>6s} {'sdpa':>9s} {'tri dense':>10s} {'tri dfss':>9s} {'dfss/dense':>10s}"
              f" {'attn dense':>11s} {'attn dfss':>10s} {'attn share':>10s} {'kernel x':>8s}")
        for n in args.lens:
            ids = torch.randint(0, cfg.vocab_size, (1, n), device="cuda")
            t = {}
            for impl in ("sdpa", "triton_dense", "triton_dfss"):
                model.set_attn_implementation(impl)
                fwd = lambda: model(ids, logits_to_keep=1, use_cache=False)
                try:
                    t[impl] = triton.testing.do_bench(fwd, warmup=3, rep=args.rep)
                except torch.OutOfMemoryError:
                    t[impl] = float("nan")
                torch.cuda.empty_cache()
            # attention kernel alone, all layers
            q = torch.randn(1, H, n, D, device="cuda", dtype=torch.float16)
            k, v = (torch.randn(1, Hkv, n, D, device="cuda", dtype=torch.float16) for _ in range(2))
            a = [L * triton.testing.do_bench(lambda: causal_attention(q, k, v, sp)) for sp in (False, True)]
            del q, k, v
            print(f"{n:6d} {t['sdpa']:8.1f}m {t['triton_dense']:9.1f}m {t['triton_dfss']:8.1f}m "
                  f"{t['triton_dense'] / t['triton_dfss']:9.3f}x {a[0]:10.1f}m {a[1]:9.1f}m "
                  f"{a[0] / t['triton_dense']:9.0%} {a[0] / a[1]:7.2f}x", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "prefill"])
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"])
    ap.add_argument("--lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--rep", type=int, default=200)
    args = ap.parse_args()
    cmd_check(args) if args.cmd == "check" else cmd_prefill(args)
