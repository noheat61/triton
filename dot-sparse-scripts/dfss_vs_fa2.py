"""Kernel-level comparison of the Triton DFSS attention with FlashAttention-2.

FA2 is PyTorch SDPA forced onto its FLASH_ATTENTION backend (FA2 kernels on
sm_80+); the memory-efficient backend is reported as a second reference.
Triton dense is the fastest dense structure measured by dfss_ablation.py
(dfss_llm_prefill.causal_attention picks it), so dfss/dense is against the best
Triton dense and fa2/dfss the absolute ratio.

causal: the LLM kernel of dfss_llm_prefill.py (causal, GQA), Qwen2.5 head shapes.
full:   non-causal MHA, the naive kernel of dfss_flash_naive.py (the compiler
        passes do the rest), ViT-like head shapes.

Usage:
    python dfss_vs_fa2.py [causal|full|all] [--rep 200]
"""
import argparse
import math

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

import dfss_flash_naive as naive
from dfss_llm_prefill import causal_attention

# The fixed config of dfss_llm_prefill.CFG, for the non-causal naive kernel too.
FULL_CFG = (64, 32, 4, 3)


def bench(fn, rep):
    return triton.testing.do_bench(fn, warmup=25, rep=rep)


def sdpa(q, k, v, causal, backend):
    gqa = q.shape[1] != k.shape[1]
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)


def full_best(q, k, v, sparse, rep):
    """The non-causal naive kernel at the fixed config (no autotuning); q/k/v [Z, N, D]."""
    cfg = FULL_CFG
    fn = lambda: naive.launch(q, k, v, sparse, *cfg)
    fn()
    return bench(fn, rep), cfg


def row(name, t):
    print(f"{name:28s} {t['fa2']:8.3f} {t['eff']:8.3f} {t['dense']:8.3f} {t['dfss']:8.3f}"
          f" {t['fa2'] / t['dense']:9.2f}x {t['dense'] / t['dfss']:9.2f}x {t['fa2'] / t['dfss']:9.2f}x", flush=True)


def header(title):
    print(f"\n== {title}  (ms; ratio > 1 = right-hand kernel faster)")
    print(f"{'shape':28s} {'FA2':>8s} {'mem-eff':>8s} {'tri dn':>8s} {'tri dfss':>8s}"
          f" {'dn vs FA2':>10s} {'dfss/dn':>10s} {'dfss/FA2':>10s}")


def check_dense(ref, out, what):
    err = (ref.float() - out.float()).abs().max().item()
    assert err < 2e-2, f"{what}: triton dense differs from FA2 by {err}"


@torch.no_grad()
def run_causal(rep):
    header("causal + GQA (LLM prefill, batch 1)")
    for model, H, Hkv, D in [("Qwen2.5-0.5B", 14, 2, 64), ("Qwen2.5-1.5B", 12, 2, 128)]:
        for N in [2048, 4096, 8192, 16384, 32768]:
            torch.manual_seed(0)
            q = torch.randn(1, H, N, D, device="cuda", dtype=torch.float16)
            k, v = (torch.randn(1, Hkv, N, D, device="cuda", dtype=torch.float16) for _ in range(2))
            check_dense(sdpa(q, k, v, True, SDPBackend.FLASH_ATTENTION), causal_attention(q, k, v, False), model)
            # The memory-efficient backend has no GQA; expand K/V once, outside the timing.
            ke, ve = (x.repeat_interleave(H // Hkv, dim=1) for x in (k, v))
            t = {
                "fa2": bench(lambda: sdpa(q, k, v, True, SDPBackend.FLASH_ATTENTION), rep),
                "eff": bench(lambda: sdpa(q, ke, ve, True, SDPBackend.EFFICIENT_ATTENTION), rep),
                "dense": bench(lambda: causal_attention(q, k, v, False), rep),
                "dfss": bench(lambda: causal_attention(q, k, v, True), rep),
            }
            row(f"{model} D{D} N={N}", t)


@torch.no_grad()
def run_full(rep):
    header("non-causal MHA (vision-like)")
    for B, H, N, D in [(8, 16, 1024, 64), (2, 16, 4096, 64), (1, 16, 16384, 64),
                       (8, 16, 1024, 128), (2, 16, 4096, 128), (1, 16, 16384, 128)]:
        torch.manual_seed(0)
        q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
        # The naive kernel takes [Z, N, D] with Z = B * H.
        q3, k3, v3 = (x.reshape(B * H, N, D) for x in (q, k, v))
        ref = sdpa(q, k, v, False, SDPBackend.FLASH_ATTENTION)
        t_dense, cfg = full_best(q3, k3, v3, False, rep)
        check_dense(ref.reshape(B * H, N, D), naive.launch(q3, k3, v3, False, *cfg), "full")
        t = {
            "fa2": bench(lambda: sdpa(q, k, v, False, SDPBackend.FLASH_ATTENTION), rep),
            "eff": bench(lambda: sdpa(q, k, v, False, SDPBackend.EFFICIENT_ATTENTION), rep),
            "dense": t_dense,
            "dfss": full_best(q3, k3, v3, True, rep)[0],
        }
        row(f"B{B} H{H} N={N} D{D}", t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="all", choices=["causal", "full", "all"])
    ap.add_argument("--rep", type=int, default=200)
    args = ap.parse_args()
    print(torch.cuda.get_device_name(), "torch", torch.__version__)
    if args.which in ("causal", "all"):
        run_causal(args.rep)
    if args.which in ("full", "all"):
        run_full(args.rep)
