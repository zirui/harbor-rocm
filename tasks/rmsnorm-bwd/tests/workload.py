import math

import torch


SHAPES = [(32, 4096), (1024, 2048)]
RTOL, ATOL = 0.01, 0.001
EPS = 1e-6


def inputs(shape, device):
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    x[::16] *= 0.001
    gamma = torch.rand(shape[-1], device=device, dtype=x.dtype) + 0.5
    dy = (torch.randn_like(x) + 0.5 * x) / math.sqrt(shape[0])
    return x, gamma, dy


@torch.enable_grad()
def reference(x, gamma, dy):
    x = x.float().requires_grad_()
    # Independent per-token weights expose dGamma before the specified BF16 reduction boundary.
    g = gamma.float().expand_as(x).detach().requires_grad_()
    y = x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * g
    dx, partial = torch.autograd.grad(y, (x, g), dy.float())
    return dx.bfloat16(), partial.bfloat16().sum(0)


def baseline(x, gamma, dy):
    r = (x.float().square().mean(-1, keepdim=True) + EPS).rsqrt()
    norm = x.float() * r
    dz = dy.float() * gamma.float()
    dx = r * (dz - norm * (dz * norm).mean(-1, keepdim=True))
    return dx.bfloat16(), (dy.float() * norm).bfloat16().sum(0)
