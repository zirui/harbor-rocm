#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops import gemm


def run(x, weight):
    return gemm(x, weight, trans_b=True)
PY
