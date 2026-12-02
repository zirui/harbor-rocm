#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
import torch
import primus_turbo.pytorch.ops  # Register the extension operators.


def run(x, gamma, dy):
    dx, partial = torch.ops.primus_turbo_cpp_extension.rmsnorm_bwd(x, gamma, dy, 1e-6)
    return dx, partial.sum(dim=0)
PY
