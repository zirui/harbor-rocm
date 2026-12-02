#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops.moe.permutation import token_permute


def run(x, mask):
    return token_permute(x, 2 * x.size(0), routing_map=mask, fused=True)[0]
PY
