#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
import torch
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl


def run(xq, wq, sx, sw):
    return gemm_fp8_impl(xq, sx, False, wq, sw, True, torch.bfloat16, False,
                         ScalingGranularity.BLOCKWISE.value, BackendType.CK.value)
PY
