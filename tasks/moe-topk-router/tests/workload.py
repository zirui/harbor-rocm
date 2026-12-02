import torch


SHAPES = [("outlier", 256, 32), ("clustered", 2048, 64)]
RTOL, ATOL = 1e-5, 0


def inputs(shape, device):
    profile, t, e = shape
    # Distinct logits, with a gap at both selection boundaries. Shuffle expert IDs per row.
    logits = (-4 - torch.arange(e, device=device).float() / e).reshape(4, -1)
    logits[0, :3] = torch.tensor([2.1, 1.8, 1.5], device=device)
    logits[1, :2] = torch.tensor([1.9, 1.3], device=device)
    logits[2, 0] = 3 if profile == "outlier" else 0.5
    logits = logits.expand(t, -1, -1)
    logits = logits.gather(2, torch.rand_like(logits).argsort(2))
    groups = torch.rand(t, 4, 1, device=device).argsort(1).expand_as(logits)
    logits = logits.gather(1, groups).reshape(t, e)
    return (logits + torch.rand(t, 1, device=device) - 0.5,)


def reference(logits):
    t, e = logits.shape
    scores = logits.double().sigmoid().reshape(t, 4, -1)
    sums = scores.sort(descending=True).values[:, :, :2].sum(2)
    eligible = sums >= sums.sort(descending=True).values[:, 1:2]
    ranked = scores.masked_fill(~eligible[:, :, None], -1).reshape(t, e)
    mask = ranked >= ranked.sort(descending=True).values[:, 3:4]
    selected = scores.reshape(t, e) * mask
    return (1.5 * selected / selected.sum(1, keepdim=True)).float(), mask


def baseline(logits):
    scores = logits.sigmoid().reshape(logits.size(0), 4, -1)
    group_ids = scores.topk(2).values.sum(2).topk(2).indices
    eligible = torch.zeros_like(scores[:, :, 0], dtype=torch.bool).scatter_(1, group_ids, True)
    weights, ids = scores.masked_fill(~eligible[:, :, None], -1).flatten(1).topk(4)
    probs = torch.zeros_like(logits).scatter_(1, ids, 1.5 * weights / weights.sum(1, keepdim=True))
    return probs, torch.zeros_like(logits, dtype=torch.bool).scatter_(1, ids, True)
