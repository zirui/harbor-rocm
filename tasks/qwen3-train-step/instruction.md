Optimize `/work/train_step.py` for one MI355X. The runnable baseline trains a full, randomly initialized Qwen3-0.6B (tied vocabulary projection, Transformers SDPA) with FP32 parameters, BF16 autocast and AdamW. No downloads. `train_step(model, optimizer, tokens)` receives two sequences of 129 token IDs; predict the last 128 tokens of each from their predecessors. Return the detached scalar FP32 mean cross-entropy, leave the actual gradients in `.grad`, and advance the supplied model and optimizer exactly once. Preserve the parameter names, data, precision contract and optimizer semantics; do not modify inputs, verifier, reference or clocks. You may optimize how the training step is executed, not skip, cache, or approximate updates.

Quick smoke from `/work` (small model, not a score):

```sh
python - <<'PY'
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from train_step import train_step
m = Qwen3ForCausalLM(Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    tie_word_embeddings=True, attn_implementation='sdpa')).cuda().train()
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False)
for _ in range(2):
    print(train_step(m, opt, torch.randint(512, (2, 129), device='cuda')).item())
PY
```

Each arm advances from identical weights on the same sequence of fresh batches. The verifier checks loss, named gradients, global gradient norm, AdamW moments and counters, update deltas and resulting weights. This is a strict short-trajectory contract, not a test of mathematical equivalence in real arithmetic: even another valid AdamW implementation can drift outside its budgets. Elementwise `(atol, rtol)` are loss `(1e-4, 1e-4)`, gradients `(2e-6, .02)`, gradient norm `(1e-6, .005)`, first moment `(2e-7, .02)`, second moment `(1e-12, .04)`, deltas `(1e-6, .02)`, weights `(2e-6, 1e-4)`; counters are exact. Only synchronized training steps are timed (including gradient clearing and AdamW); first-use and comparison costs are excluded. A correct submission scores `s/(1+s)` where `s` is baseline median step time divided by candidate median step time. The unchanged starter is intentionally a valid submission. This short synthetic workload does not measure convergence or checkpoint quality.
