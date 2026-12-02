import torch


# B, S, H, D. Equal query and KV heads, no dropout.
SHAPES = [(1, 256, 8, 64), (2, 512, 8, 128)]
RTOL, ATOL = 0.02, 0.012


def causal_scores(q, k):
    scores = (q @ k.transpose(-1, -2)) * q.size(-1)**-0.5
    future = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
    return scores.masked_fill(future, -torch.inf)


def inputs(shape, device):
    q, k, v, do = (torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(4))
    scores = causal_scores(q.transpose(1, 2).float(), k.transpose(1, 2).float())
    out = (scores.softmax(-1) @ v.transpose(1, 2).float()).transpose(1, 2).bfloat16().contiguous()
    # The flash backends require valid RNG storage even though dropout is disabled.
    state = torch.zeros(2, device=device, dtype=torch.int64)
    return q, k, v, out, scores.logsumexp(-1), do, state


@torch.enable_grad()
def reference(q, k, v, out, lse, do, state):
    q, k, v = (x.float().requires_grad_() for x in (q, k, v))
    p = causal_scores(q.transpose(1, 2), k.transpose(1, 2)).softmax(-1)
    y = (p @ v.transpose(1, 2)).transpose(1, 2)
    return tuple(g.bfloat16() for g in torch.autograd.grad(y, (q, k, v), do.float()))


def baseline(q, k, v, out, lse, do, state):
    s = q.size(1)
    return torch.ops.aten._flash_attention_backward(
        do, q, k, v, out, lse, None, None, s, s, 0.0, True, state[0], state[1])
