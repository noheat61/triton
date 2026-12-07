"""Software-pipelining experiments: rotate QK of the next block ahead of the
softmax/selection of the current one; also loop unroll."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, triton, triton.language as tl
from dfss_flash_naive import _prune_2_4, ref_attention
from dfss_flash_perm import _key_perm, _prune_2_4_perm


@triton.jit
def _step(s, v, m_i, l_i, acc, SPARSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if SPARSE:
        if SPARSE == 2:
            sv, meta = _prune_2_4_perm(s, BLOCK_M, BLOCK_N, True)
        else:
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
    return m_new, l_i, acc


@triton.jit
def attn_fwd(Q, K, V, O, sm_scale, N_CTX,
             stride_qz, stride_qm, stride_kz, stride_kn, stride_vz, stride_vn, stride_oz, stride_om,
             HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPARSE: tl.constexpr,
             MODE: tl.constexpr):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_z * stride_qz + offs_m[:, None] * stride_qm + offs_d[None, :])
    k_ptrs = K + off_z * stride_kz + (_key_perm(BLOCK_N) if SPARSE == 2 else offs_n)[None, :] * stride_kn + offs_d[:, None]
    v_ptrs = V + off_z * stride_vz + offs_n[:, None] * stride_vn + offs_d[None, :]
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.44269504
    if MODE == 0:      # baseline
        for start_n in range(0, N_CTX, BLOCK_N):
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
            s = tl.dot(q, k) * qk_scale
            m_i, l_i, acc = _step(s, v, m_i, l_i, acc, SPARSE, BLOCK_M, BLOCK_N)
            k_ptrs += BLOCK_N * stride_kn
            v_ptrs += BLOCK_N * stride_vn
    elif MODE == 1:    # rotated: QK(j+1) issued before softmax/PV(j)
        s = tl.dot(q, tl.load(k_ptrs)) * qk_scale
        for start_n in range(0, N_CTX - BLOCK_N, BLOCK_N):
            v = tl.load(v_ptrs)
            k_ptrs += BLOCK_N * stride_kn
            s_next = tl.dot(q, tl.load(k_ptrs)) * qk_scale
            m_i, l_i, acc = _step(s, v, m_i, l_i, acc, SPARSE, BLOCK_M, BLOCK_N)
            s = s_next
            v_ptrs += BLOCK_N * stride_vn
        v = tl.load(v_ptrs)
        m_i, l_i, acc = _step(s, v, m_i, l_i, acc, SPARSE, BLOCK_M, BLOCK_N)
    else:              # unroll x2
        for start_n in tl.range(0, N_CTX, BLOCK_N, loop_unroll_factor=2):
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
            s = tl.dot(q, k) * qk_scale
            m_i, l_i, acc = _step(s, v, m_i, l_i, acc, SPARSE, BLOCK_M, BLOCK_N)
            k_ptrs += BLOCK_N * stride_kn
            v_ptrs += BLOCK_N * stride_vn
    acc = acc / l_i[:, None]
    tl.store(O + off_z * stride_oz + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(tl.float16))


def launch(q, k, v, sparse, mode, bm, bn, w, st):
    Z, N, D = q.shape
    o = torch.empty_like(q)
    attn_fwd[(N // bm, Z)](q, k, v, o, 1.0 / math.sqrt(D), N, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                           v.stride(0), v.stride(1), o.stride(0), o.stride(1), HEAD_DIM=D, BLOCK_M=bm, BLOCK_N=bn,
                           SPARSE=sparse, MODE=mode, num_warps=w, num_stages=st)
    return o


if __name__ == '__main__':
  CFGS =   [(64, 32, 4, 3), (64, 64, 4, 3), (128, 32, 8, 3), (128, 64, 8, 3), (128, 32, 4, 2), (128, 64, 4, 2),
          (64, 32, 4, 2), (64, 64, 4, 2)]
  D = int(sys.argv[1]) if len(sys.argv) > 1 else 64
  torch.manual_seed(0)
  for Z, N in [(16, 1024), (8, 4096), (2, 16384)]:
      q, k, v = (torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
      line = f"Z={Z:3d} N={N:6d} D={D}:"
      res = {}
      for sparse in (0, 1, 2):
          ref = ref_attention(q, k, v, 1.0 / math.sqrt(D), bool(sparse))
          for mode in (0, 1, 2):
              best = (1e9, None)
              for cfg in CFGS:
                  try:
                      o = launch(q, k, v, sparse, mode, *cfg)
                  except Exception:
                      continue
                  err = (o.float() - ref.float()).abs().max().item()
                  if err > 1e-2:
                      print("BAD", sparse, mode, cfg, err); continue
                  ms = triton.testing.do_bench(lambda: launch(q, k, v, sparse, mode, *cfg))
                  best = min(best, (ms, cfg))
              res[(sparse, mode)] = best
              line += f"  {'DSP'[sparse]}{mode} {best[0]:.3f}{best[1]}"
      print(line, f" | P1/D0 {res[(0,0)][0]/res[(2,1)][0]:.2f}x P0/D0 {res[(0,0)][0]/res[(2,0)][0]:.2f}x S0/D0 {res[(0,0)][0]/res[(1,0)][0]:.2f}x  bestS/bestD {min(res[(0,m)][0] for m in range(3))/min(res[(1,m)][0] for m in range(3)):.2f}x", flush=True)
  