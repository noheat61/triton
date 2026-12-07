"""Ablations of the DFSS work: compiler changes and kernel changes, one at a time.

Tables (speed-up = best dense time of the shape / sparse time of the row):
  compiler     dfss_flash_naive.py's non-causal kernel as written; compiler changes
               added one by one (cumulative) and removed one by one (leave-one-out)
  kernel       causal GQA kernel (dfss_causal_naive.py), full compiler; kernel
               changes added one by one, then dfss_llm_prefill.py's hand-tuned kernel
  causal-loo   the best causal kernel with each compiler change removed

"Best dense" is the fastest dense kernel over every compiler setting and kernel
structure measured for that shape, so no row is credited for a slow baseline.

Every kernel runs at one fixed launch config (BLOCK 64x32, 4 warps, 3 stages;
dfss_llm_prefill.CFG), with no autotuning, so a row differs from the next only
by the change it names. Compiler changes are switched off with environment
variables, which the compile cache keys on (include/triton/Tools/Sys/GetEnv.h),
so every setting runs in its own process. All kernels are timed in interleaved
rounds (setting order rotated per round) and the median is kept: WSL clocks
drift by a few percent over minutes, which would otherwise favour whichever
setting ran in a fast moment.

Usage: python dfss_ablation.py [--rounds 7] [--tables compiler kernel causal-loo] [--out dfss_ablation.json]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> environment variable that switches the change off
CHANGES = {
    "permute": "TRITON_DISABLE_SPARSE_GROUP_PERMUTE",
    "trans": "TRITON_ABLATE_CHAINED_DOT_TRANS",
    "meta": "TRITON_ABLATE_SPARSE_META_REDUCE",
    "wide": "TRITON_ABLATE_CHAINED_DOT_WIDE",
}
LABEL = {
    "permute": "group-permute pass (TTIR)",
    "trans": "chained-dot warps through trans (C0)",
    "meta": "metadata packing -> reduction",
    "wide": "chained-dot warps M >= 16*warps (C2)",
}
ORDER = ["permute", "trans", "meta", "wide"]


def env_for(enabled):
    return {CHANGES[c]: ("0" if c in enabled else "1") for c in CHANGES}


FIXED_CFG = (64, 32, 4, 3)  # = dfss_llm_prefill.CFG

# ---------------------------------------------------------------- worker


def worker(specs):
    import torch
    import triton
    sys.path.insert(0, HERE)
    import dfss_flash_naive as FN
    import dfss_causal_naive as CN

    tensors = {}

    def inputs(spec):
        key = (spec["kernel"], tuple(spec["shape"]))
        if key not in tensors:
            torch.manual_seed(0)
            if spec["kernel"] == "flash":
                Z, N, D = spec["shape"]
                tensors[key] = tuple(torch.randn(Z, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
            else:
                N, D, H = spec["shape"]
                tensors[key] = (torch.randn(1, H, N, D, device="cuda", dtype=torch.float16),
                                torch.randn(1, 2, N, D, device="cuda", dtype=torch.float16),
                                torch.randn(1, 2, N, D, device="cuda", dtype=torch.float16))
        return tensors[key]

    def fn(spec, cfg):
        q, k, v = inputs(spec)
        if spec["kernel"] == "flash":
            return lambda: FN.launch(q, k, v, spec["sparse"], *cfg)
        p = spec["params"]
        return lambda: CN.launch(q, k, v, spec["sparse"], cfg, **p)

    out = []
    for spec in specs:
        f = fn(spec, FIXED_CFG)
        o = f()
        assert torch.isfinite(o).all(), spec
        out.append({"cfg": list(FIXED_CFG), "ms": triton.testing.do_bench(f, warmup=50, rep=300)})
    return out


def run_group(env, specs):
    full_env = dict(os.environ, **env)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "worker"], input=json.dumps(specs),
                       capture_output=True, text=True, env=full_env, cwd=HERE)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:])
        raise RuntimeError(f"worker failed for {env}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- experiment plan

FLASH_SHAPES = {"D=64": (8, 4096, 64), "D=128": (8, 4096, 128)}
CAUSAL_SHAPES = {"8K D=64": (8192, 64, 14), "8K D=128": (8192, 128, 12), "32K D=64": (32768, 64, 14),
                 "32K D=128": (32768, 128, 12)}

# causal kernel rows: (label, kind, params) -- cumulative
CAUSAL_SPARSE = [
    ("naive (rank selection)", "naive", dict(sel=0)),
    ("+ tl.sparsify_2_4 (K5)", "naive", dict(sel=2)),
    ("+ GQA launch order (K3)", "naive", dict(sel=2, grouped=True)),
    ("+ late scale (K4)", "naive", dict(sel=2, grouped=True, late=True)),
    ("+ K/V mask on diagonal only (not kept)", "naive", dict(sel=2, grouped=True, late=True, kvmask=False)),
    ("hand tournament instead of sparsify_2_4", "naive", dict(sel=1, grouped=True, late=True)),
    ("dfss_llm_prefill.py (hand-tuned, K1-K5)", "opt", dict()),
]
CAUSAL_DENSE = [
    ("dense naive", "naive", dict()),
    ("dense + K3", "naive", dict(grouped=True)),
    ("dense + K3 + K4", "naive", dict(grouped=True, late=True)),
    ("dense + K3 + K4 + diag mask", "naive", dict(grouped=True, late=True, kvmask=False)),
    ("dense dfss_llm_prefill.py", "opt", dict()),
]
BEST_CAUSAL = dict(sel=2, grouped=True, late=True)


def plan(tables):
    jobs = []  # dict(table, row, col, env, spec)

    def add(table, row, col, enabled, spec):
        jobs.append(dict(table=table, row=row, col=col, env=env_for(enabled), spec=spec))

    if "compiler" in tables:
        settings = [("none", [])]
        for i, c in enumerate(ORDER):
            settings.append(("+ " + LABEL[c], ORDER[:i + 1]))
        for c in ORDER:
            settings.append(("all - " + LABEL[c], [x for x in ORDER if x != c]))
        for row, enabled in settings:
            for col, shape in FLASH_SHAPES.items():
                for sparse in (False, True):
                    add("compiler", row, col, enabled, dict(kernel="flash", shape=shape, sparse=sparse))
    if "kernel" in tables:
        for col, shape in CAUSAL_SHAPES.items():
            for row, kind, p in CAUSAL_SPARSE:
                add("kernel", row, col, ORDER, dict(kernel="causal", shape=shape, sparse=True,
                                                     params=dict(kind=kind, **p)))
            for row, kind, p in CAUSAL_DENSE:
                add("kernel", row, col, ORDER, dict(kernel="causal", shape=shape, sparse=False,
                                                     params=dict(kind=kind, **p)))
    if "causal-loo" in tables:
        settings = [("all", ORDER)] + [("all - " + LABEL[c], [x for x in ORDER if x != c]) for c in ORDER]
        for row, enabled in settings:
            for col in CAUSAL_SHAPES:
                for sparse in (False, True):
                    add("causal-loo", row, col, enabled, dict(kernel="causal", shape=CAUSAL_SHAPES[col],
                                                              sparse=sparse, params=dict(kind="naive",
                                                                                         **BEST_CAUSAL)))
    return jobs


def groups_of(jobs):
    g = {}
    for i, j in enumerate(jobs):
        g.setdefault(tuple(sorted(j["env"].items())), []).append(i)
    return list(g.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--tables", nargs="+", default=["compiler", "kernel", "causal-loo"])
    ap.add_argument("--out", default=os.path.join(HERE, "dfss_ablation.json"))
    ap.add_argument("--merge", action="store_true", help="replace only the measured tables in --out")
    args = ap.parse_args()

    jobs = plan(args.tables)
    groups = groups_of(jobs)
    t0 = time.time()
    print(f"{len(jobs)} kernels in {len(groups)} compiler settings", flush=True)
    for j in jobs:
        j["ms_rounds"] = []
    for rnd in range(args.rounds):
        k = rnd % len(groups)
        for env, idx in groups[k:] + groups[:k]:
            res = run_group(dict(env), [jobs[i]["spec"] for i in idx])
            for i, r in zip(idx, res):
                jobs[i]["cfg"] = r["cfg"]
                jobs[i]["ms_rounds"].append(r["ms"])
        print(f"  round {rnd + 1}/{args.rounds} ({time.time() - t0:.0f} s)", flush=True)
    for j in jobs:
        j["ms"] = statistics.median(j["ms_rounds"])
    if args.merge and os.path.exists(args.out):
        with open(args.out) as f:
            jobs = [j for j in json.load(f) if j["table"] not in args.tables] + jobs
    with open(args.out, "w") as f:
        json.dump(jobs, f, indent=1)
    report(jobs)


def report(jobs):
    # best dense per (kernel, shape) over everything measured
    best_dense = {}
    for j in jobs:
        if not j["spec"]["sparse"]:
            key = (j["spec"]["kernel"], tuple(j["spec"]["shape"]))
            best_dense[key] = min(best_dense.get(key, 1e30), j["ms"])
    for table in ("compiler", "kernel", "causal-loo"):
        rows = [j for j in jobs if j["table"] == table and j["spec"]["sparse"]]
        if not rows:
            continue
        cols = list(dict.fromkeys(j["col"] for j in rows))
        print(f"\n## {table}  (speed-up vs best dense; in brackets: vs dense under the same setting)")
        print("| row | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for row in dict.fromkeys(j["row"] for j in rows):
            cells = []
            for col in cols:
                s = next(j for j in rows if j["row"] == row and j["col"] == col)
                key = (s["spec"]["kernel"], tuple(s["spec"]["shape"]))
                same = [
                    j for j in jobs if j["table"] == table and j["row"] == row and j["col"] == col
                    and not j["spec"]["sparse"]
                ]
                extra = f" ({same[0]['ms'] / s['ms']:.2f})" if same else ""
                cells.append(f"{best_dense[key] / s['ms']:.2f}x{extra}")
            print(f"| {row} | " + " | ".join(cells) + " |")
        if table == "kernel":
            print("\ndense rows (ms):")
            for j in jobs:
                if j["table"] == "kernel" and not j["spec"]["sparse"]:
                    print(f"  {j['col']:10s} {j['row']:32s} {j['ms']:.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        print(json.dumps(worker(json.loads(sys.stdin.read()))))
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        with open(sys.argv[2]) as f:
            report(json.load(f))
    else:
        main()
