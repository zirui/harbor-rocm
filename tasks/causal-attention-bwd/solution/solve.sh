#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
import torch
from primus_turbo.pytorch.kernels.attention.attention_aiter_impl import attention_aiter_backward_impl


def run(q, k, v, out, lse, do, state):
    dq, dk, dv = torch.zeros_like(q), torch.empty_like(k), torch.empty_like(v)
    attention_aiter_backward_impl(
        dout=do, q=q, k=k, v=v, out=out, softmax_lse=lse, dq=dq, dk=dk, dv=dv, dbias=None,
        dropout_p=0.0, softmax_scale=q.size(-1)**-0.5, causal=True, window_size_left=-1,
        window_size_right=-1, bias=None, alibi_slopes=None, deterministic=False, rng_state=state,
        is_v3_atomic_fp32=True, how_v3_bf16_cvt=0)
    return dq, dk, dv
PY
