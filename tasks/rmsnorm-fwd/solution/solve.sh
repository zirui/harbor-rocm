#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops import rmsnorm


def run(x, gamma):
    return rmsnorm(x, gamma, eps=1e-6)
PY
