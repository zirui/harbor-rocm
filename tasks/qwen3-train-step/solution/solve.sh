#!/bin/sh
set -eu
python - <<'PY'
from pathlib import Path
p = Path('/work/train_step.py')
p.write_text(p.read_text().replace('    optimizer.step()', '''    # Batch just the decoupled decay; keep Adam's moment arithmetic unchanged.
    group, = optimizer.param_groups
    decay = group['weight_decay']
    with torch.no_grad():
        torch._foreach_mul_(group['params'], 1 - group['lr'] * decay)
    group['weight_decay'] = 0.
    try:
        optimizer.step()
    finally:
        group['weight_decay'] = decay'''))
PY
