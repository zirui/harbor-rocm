import math

import torch
import torch.nn.functional as F

# Prefill v2: B, S, query heads, KV heads, head dimension.
SHAPES = [(1, 512, 16, 16, 64), (1, 1024, 32, 32, 128),
          (1, 512, 32, 8, 128), (1, 512, 32, 4, 128)]
ATOL = 0.012


def inputs(shape, device):
    b, s, hq, hkv, d = shape
    return tuple(torch.randn(b, s, h, d, device=device, dtype=torch.bfloat16)
                 for h in (hq, hkv, hkv))


def reference(q, k, v):
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    group_size = q.size(1) // k.size(1)
    if group_size > 1:
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
    probs = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return (probs @ v).transpose(1, 2).bfloat16()


def baseline(q, k, v):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                          enable_gqa=q.size(1) != k.size(1)).transpose(1, 2)
