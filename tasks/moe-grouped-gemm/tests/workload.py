import math

import torch

# Profile, rows per expert, output width N, hidden width K.
SHAPES = [("balanced", (128,) * 8, 768, 2048),
          ("skewed-hot", (576,) + (64,) * 7, 768, 2048),
          ("zero-length", (0, 256, 128, 128, 128, 0, 256, 128), 768, 2048)]
ATOL = 0.006


def inputs(shape, device):
    _, lengths, n, k = shape
    x = torch.randn(sum(lengths), k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(len(lengths), n, k, device=device, dtype=x.dtype) / math.sqrt(k)
    group_lens = torch.tensor(lengths, device=device, dtype=torch.int64)
    return x, weight, group_lens, group_lens.cumsum(0, dtype=torch.int32)


def reference(x, weight, group_lens, ends):
    groups = x.split(group_lens.tolist())
    return torch.cat([rows.float() @ w.float().T for rows, w in zip(groups, weight)]).bfloat16()


def baseline(x, weight, group_lens, ends):
    return torch._grouped_mm(x, weight.transpose(1, 2), offs=ends)
