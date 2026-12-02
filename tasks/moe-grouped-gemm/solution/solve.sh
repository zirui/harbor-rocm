#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops import grouped_gemm


def run(x, weight, group_lens, ends):
    return grouped_gemm(x, weight, group_lens, trans_b=True)
PY
