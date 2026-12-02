import torch


SHAPES = [("distributed", 1024, 16, 2048), ("skewed", 2048, 32, 768)]
RTOL = ATOL = 0


def inputs(shape, device):
    profile, t, e, h = shape
    x = torch.randn(t, h, dtype=torch.bfloat16, device=device)
    if profile == "distributed":
        ids = torch.rand(t, e, device=device).topk(2).indices
    else:  # One hot expert, one of the odd experts; other even experts are empty.
        odd = 2 * torch.randint(e // 2, (t,), device=device) + 1
        ids = torch.stack((torch.zeros_like(odd), odd), dim=1)
    mask = torch.zeros(t, e, device=device, dtype=torch.int32).scatter_(1, ids, 1)
    return x, mask


def reference(x, mask):
    return torch.cat([x[selected.bool()] for selected in mask.T])


def baseline(x, mask):
    _, tokens = mask.T.nonzero(as_tuple=True)
    return x.index_select(0, tokens)
