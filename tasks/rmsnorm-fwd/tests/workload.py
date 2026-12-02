import torch
import torch.nn.functional as F

# Flattened tokens, hidden width.
SHAPES = [(32, 4096), (2048, 4096), (2048, 7168)]
EPS = 1e-6
ATOL = 0.002


def inputs(shape, device):
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    x[::16] *= 0.001  # Here mean(x**2) is comparable to eps.
    gamma = torch.rand(shape[-1], device=device, dtype=x.dtype) + 0.5
    return x, gamma


def reference(x, gamma):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS) * gamma.float()).bfloat16()


def baseline(x, gamma):
    return F.rms_norm(x, (x.size(-1),), gamma, eps=EPS)
