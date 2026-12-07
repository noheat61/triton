import sys, re
sys.argv = sys.argv[:1]
from exp import *
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
SIG = {"Q": "*fp16", "K": "*fp16", "V": "*fp16", "O": "*fp16", "sm_scale": "fp32", "N_CTX": "i32"}
for n in ["stride_qz", "stride_qm", "stride_kz", "stride_kn", "stride_vz", "stride_vn", "stride_oz", "stride_om"]:
    SIG[n] = "i32"
for n in ["HEAD_DIM", "BLOCK_M", "BLOCK_N", "SPARSE", "MODE"]:
    SIG[n] = "constexpr"
for mode in (0, 1):
    src = ASTSource(fn=attn_fwd, signature=SIG, constexprs={"HEAD_DIM": 64, "BLOCK_M": 64, "BLOCK_N": 32, "SPARSE": True, "MODE": mode},
                    attrs={(k,): [["tt.divisibility", 16]] for k in [0,1,2,3,7,9,11,13]})
    k = triton.compile(src, target=GPUTarget("cuda", 86, 32), options={"num_warps": 4, "num_stages": 3})
    open(f"m{mode}.ttgir", "w").write(k.asm["ttgir"]); open(f"m{mode}.ttir", "w").write(k.asm["ttir"]); open(f"m{mode}.ptx","w").write(k.asm["ptx"])
    ptx = k.asm["ptx"]
    print(mode, "trans in ttir", k.asm["ttir"].count("tt.trans"), "reduce", k.asm["ttir"].count('"tt.reduce"'),
          "cvt", k.asm["ttgir"].count("convert_layout"), "cp.async", ptx.count("cp.async.cg") + ptx.count("cp.async.ca"),
          "st.shared", len(re.findall(r"\bst\.shared", ptx)), "shfl", ptx.count("shfl.sync"))
