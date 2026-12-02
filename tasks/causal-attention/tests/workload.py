import math

import torch
import torch.nn.functional as F

# Batch, sequence length, heads, head dimension (BSHD).
SHAPES = [(1, 512, 16, 64), (1, 1024, 32, 128)]
ATOL = 0.012


def inputs(shape, device):
    return tuple(torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(3))


def reference(q, k, v):
    q, k, v = (t.float().transpose(1, 2) for t in (q, k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
    probs = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return (probs @ v).transpose(1, 2)


def baseline(q, k, v):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
