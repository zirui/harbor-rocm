import math

import torch
import torch.nn.functional as F


SHAPES = [(128, 512, 1024), (512, 1024, 2048)]
RTOL, ATOL = 0.01, 0.001


def inputs(shape, device):
    m, n, k = shape
    xq = torch.randn(m, k, device=device).to(torch.float8_e4m3fn)
    wq = (torch.randn(n, k, device=device) / math.sqrt(k)).to(torch.float8_e4m3fn)
    sx, sw = (torch.exp2(torch.randint(-2, 3, (r, k // 128), device=device).float())
              for r in (m, n // 128))
    return xq, wq, sx, sw


def reference(xq, wq, sx, sw):
    x = xq.float() * sx.repeat_interleave(128, dim=1)
    w = wq.float() * sw.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    return (x @ w.T).bfloat16()


def baseline(xq, wq, sx, sw):
    m, k = xq.shape
    n = wq.size(0)
    x = xq.bfloat16().reshape(m, -1, 128) * sx.bfloat16()[:, :, None]
    w = wq.bfloat16().reshape(n // 128, 128, -1, 128) * sw.bfloat16()[:, None, :, None]
    return F.linear(x.reshape(m, k), w.reshape(n, k))
