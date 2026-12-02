import torch
import torch.nn.functional as F

# Profile, tokens, FFN width (half the packed input width).
SHAPES = [("dense", 512, 11008), ("routed", 2048, 768)]
ATOL = 0.002


def inputs(shape, device):
    profile, tokens, width = shape
    x = torch.randn(tokens, 2 * width, device=device, dtype=torch.bfloat16)
    probs = torch.ones(tokens, device=device, dtype=torch.float32)
    if profile == "routed":
        probs.uniform_()
        probs[::8] = 0
    return x, probs


def reference(x, probs):
    gate, up = x.float().chunk(2, dim=-1)
    return ((gate * gate.sigmoid()) * up * probs[:, None]).bfloat16()


def baseline(x, probs):
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate) * up * probs[:, None]).to(x.dtype)
