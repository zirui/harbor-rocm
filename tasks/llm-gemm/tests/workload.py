import math

import torch
import torch.nn.functional as F

# Flattened prefill tokens M, output features N, hidden width K.
SHAPES = [(128, 4096, 1024), (512, 2048, 2048)]
ATOL = 0.006


def inputs(shape, device):
    m, n, k = shape
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16) / math.sqrt(k)
    return x, weight


def reference(x, weight):
    return (x.float() @ weight.float().T).bfloat16()


def baseline(x, weight):
    return F.linear(x, weight)
