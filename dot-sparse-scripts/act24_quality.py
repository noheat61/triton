"""How much dynamic 2:4 activation pruning (cases ① and ②) costs in model quality,
without fine-tuning.

Cases ① (ffn_2to4.py: the up kernel prunes act(...) and the down kernel reads it)
and ② (dynamic_load_2to4.py: the GEMM prunes its loaded A tile) compute the same
function: the input of a linear layer pruned to 2:4 along its input features
(top two of every four consecutive features per token, ties to the lower index).
This applies that pruning to the inputs of chosen nn.Linear layers of a
pretrained causal LM with forward pre-hooks and reports WikiText-2 test
perplexity against the dense model. PyTorch, not the Triton kernels: quality
depends only on which elements are kept, and the kernels match this reference.

Variants: down_proj input by value (ffn_2to4.py's criterion) and by magnitude
(dynamic_load_2to4.py's), and every linear input of the decoder layers by
magnitude.

Usage:
    python act24_quality.py [--models Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B] [--ctx 1024] [--max-tokens 0]
"""
import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from dfss_quality import perplexity

ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VARIANTS = {  # name: (linear layers whose input is pruned, by_magnitude)
    "down (value)": (("down_proj", ), False),
    "down (magnitude)": (("down_proj", ), True),
    "all linear (magnitude)": (ALL, True),
}


def prune_2_4(x, by_magnitude):
    """x with all but the top two of every four consecutive last-dim elements zeroed;
    ties go to the lower index, as in tl.sparsify_2_4."""
    *lead, n = x.shape
    g = x.view(*lead, n // 4, 4)
    key = g.abs() if by_magnitude else g
    idx = torch.arange(4, device=x.device)
    beats = (key[..., None, :] > key[..., :, None]) | ((key[..., None, :] == key[..., :, None]) &
                                                       (idx[None, :] < idx[:, None]))
    keep = beats.sum(-1) < 2
    return torch.where(keep, g, 0).view(x.shape)


def add_hooks(model, layers, by_magnitude):
    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in layers:
            handles.append(mod.register_forward_pre_hook(lambda m, args: (prune_2_4(args[0], by_magnitude), )))
    return handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"])
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate the test set (0 = all)")
    args = ap.parse_args()

    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    for name in args.models:
        tok = AutoTokenizer.from_pretrained(name)
        ids = tok(text, return_tensors="pt").input_ids
        if args.max_tokens:
            ids = ids[:, :args.max_tokens]
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
        dense = perplexity(model, ids, args.ctx, args.stride)
        print(f"{name} ctx={args.ctx} tokens={ids.shape[1]}", flush=True)
        print(f"  {'dense':24s} ppl {dense:8.3f}", flush=True)
        for variant, (layers, by_magnitude) in VARIANTS.items():
            handles = add_hooks(model, layers, by_magnitude)
            ppl = perplexity(model, ids, args.ctx, args.stride)
            for h in handles:
                h.remove()
            print(f"  {variant:24s} ppl {ppl:8.3f}  (+{100 * (ppl / dense - 1):.1f}%)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
