"""How much DFSS (dynamic 2:4 attention) costs in model quality, without fine-tuning.

Replaces the attention of a pretrained causal LM with the DFSS semantics of
dfss_flash_naive.py (per query row, keep the top two scores of every group of
four consecutive keys, softmax over the kept ones) and reports WikiText-2 test
perplexity against the same model with dense attention. The attention here is
PyTorch, not the Triton kernel: quality depends only on which scores are kept,
and the kernel matches this reference (see `run` in the other scripts).

Causal masking is applied before the selection, so a group cut by the diagonal
keeps its valid keys first.

Usage:
    python dfss_quality.py [--models gpt2 Qwen/Qwen2.5-0.5B] [--ctx 1024] [--max-tokens 0]
"""
import argparse
import math

import torch
from datasets import load_dataset
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer


def keep_top2_of_4(s):
    """Mask (True = kept) of the top two of every four consecutive columns of s;
    ties go to the lower column, as in the kernels."""
    *lead, n = s.shape
    g = s.view(*lead, n // 4, 4)
    idx = torch.arange(4, device=s.device)
    beats = (g[..., None, :] > g[..., :, None]) | ((g[..., None, :] == g[..., :, None]) &
                                                   (idx[None, :] < idx[:, None]))
    return (beats.sum(-1) < 2).view(*lead, n)


def make_attention(sparse):

    def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        # query [B, H, S, D], key/value [B, Hkv, S, D]
        rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
        scaling = scaling if scaling is not None else query.shape[-1]**-0.5
        s = (query.float() @ key.float().transpose(-1, -2)) * scaling
        q_len, k_len = s.shape[-2:]
        causal = torch.ones(q_len, k_len, dtype=torch.bool, device=s.device).tril(k_len - q_len)
        s = s.masked_fill(~causal, float("-inf"))
        if sparse:
            pad = (-k_len) % 4
            sp = torch.nn.functional.pad(s, (0, pad), value=float("-inf"))
            keep = keep_top2_of_4(sp)[..., :k_len]
            s = s.masked_fill(~keep, float("-inf"))
        p = torch.softmax(s, dim=-1)
        out = p.to(value.dtype) @ value
        return out.transpose(1, 2).contiguous(), None

    return attention


AttentionInterface.register("dense_ref", make_attention(sparse=False))
AttentionInterface.register("dfss", make_attention(sparse=True))


@torch.no_grad()
def perplexity(model, ids, ctx, stride):
    """Sliding-window perplexity; every token after the first window is scored
    with at least ctx - stride tokens of context."""
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, ids.shape[1], stride):
        end = min(begin + ctx, ids.shape[1])
        target_len = end - prev_end
        x = ids[:, begin:end].cuda()
        labels = x.clone()
        labels[:, :-target_len] = -100
        loss = model(x, labels=labels).loss
        n = (labels[:, 1:] != -100).sum().item()
        nll += loss.item() * n
        count += n
        prev_end = end
        if end == ids.shape[1]:
            break
    return math.exp(nll / count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B"])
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
        ppl = {}
        for impl in ("dense_ref", "dfss"):
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16,
                                                         attn_implementation=impl).cuda().eval()
            ppl[impl] = perplexity(model, ids, args.ctx, args.stride)
            del model
            torch.cuda.empty_cache()
        print(f"{name:28s} ctx={args.ctx} tokens={ids.shape[1]}  dense ppl {ppl['dense_ref']:.3f}  "
              f"dfss ppl {ppl['dfss']:.3f}  (+{100 * (ppl['dfss'] / ppl['dense_ref'] - 1):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
