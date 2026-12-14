"""EP2 starter: gather both token shards, compute owned experts, return local outputs."""
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as comm


def dispatch(experts, x, ids, weights):
    x, ids, weights = [torch.cat(comm.all_gather(t.contiguous())) for t in (x, ids, weights)]
    out = x * 0 + weights.sum() * 0  # Keep collective backwards connected on an empty owner.
    for key, expert in experts.items():
        rows, slots = torch.where(ids == int(key))
        if rows.numel():
            out = out.index_add(0, rows, expert(x[rows]) * weights[rows, slots, None])
    return comm.all_reduce(out).chunk(2)[dist.get_rank()]
