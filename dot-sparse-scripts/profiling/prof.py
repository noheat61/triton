"""One launch of each variant for ncu: dense, naive sparse (compiler pass), hand perm+tournament."""
import sys, torch
from exp import launch
D = int(sys.argv[1])
cfg = (64, 32, 4, 3) if D == 64 else (128, 32, 8, 3)
Z, N = 8, 4096
torch.manual_seed(0)
q, k, v = (torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
for sparse in (0, 1, 2):
    launch(q, k, v, sparse, 0, *cfg)   # compile + warm
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for sparse in (0, 1, 2):
    launch(q, k, v, sparse, 0, *cfg)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
