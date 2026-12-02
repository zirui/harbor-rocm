#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops import swiglu_with_probs


def run(x, probs):
    return swiglu_with_probs(x, probs, row_mask=None)
PY
