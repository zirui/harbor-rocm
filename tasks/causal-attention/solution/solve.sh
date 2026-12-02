#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops import flash_attn_func


def run(q, k, v):
    return flash_attn_func(q, k, v, causal=True)
PY
