#!/bin/sh
set -eu
# Return only the caller's token shard rather than all-reducing the full output.
sed -i 's/return comm.all_reduce(out).chunk(2)\[dist.get_rank()\]/parts = list(out.chunk(2))\n    return comm.reduce_scatter(torch.empty_like(parts[0]), parts)/' /work/dispatch.py
