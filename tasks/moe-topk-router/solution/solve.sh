#!/bin/sh
set -eu
cat > /work/kernel.py <<'PY'
from primus_turbo.pytorch.ops.moe.fused_moe_router import fused_group_topk_routing_with_aux_score


def run(logits):
    _, probs, mask = fused_group_topk_routing_with_aux_score(
        logits, 4, groups=4, selected_groups=2, score_function="sigmoid", scaling_factor=1.5)
    return probs, mask
PY
