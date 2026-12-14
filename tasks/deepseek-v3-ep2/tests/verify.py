"""EP1 is the numerical reference. Only EP2 versus EP2 timings enter the score."""
import copy
import json
import os
import secrets
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

from baseline import dispatch as baseline

rank = int(os.environ['LOCAL_RANK'])
if not torch.version.hip or torch.cuda.device_count() != 2:
    raise RuntimeError('requires two distinct visible ROCm GPUs')
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
seed = torch.tensor(secrets.randbits(31), device='cuda')
dist.broadcast(seed, 0)
torch.manual_seed(seed.item())
torch.set_float32_matmul_precision('highest')
config = DeepseekV3Config(vocab_size=4096, hidden_size=256, intermediate_size=768, moe_intermediate_size=256,
                          num_hidden_layers=2, first_k_dense_replace=1, n_routed_experts=8, n_shared_experts=1,
                          n_group=2, topk_group=1, num_experts_per_tok=2, num_attention_heads=4, num_key_value_heads=4,
                          kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=32, qk_rope_head_dim=16,
                          v_head_dim=32, use_cache=False, attn_implementation='eager')
ref = DeepseekV3ForCausalLM(config).cuda().train()
# Transformers constructs this router with torch.empty; define the fixture explicitly.
torch.nn.init.normal_(ref.model.layers[1].mlp.gate.weight, std=0.02)
batches = [torch.randint(config.vocab_size, (2, 129), device='cuda') for _ in range(6)]
metrics = dict(seed=seed.item(), gpu=torch.cuda.get_device_name(), hip=torch.version.hip, torch=torch.__version__,
               world_size=2, parameters=sum(p.numel() for p in ref.parameters()), checked_steps=0)


def run(candidate):
    models = [ref, copy.deepcopy(ref), copy.deepcopy(ref)]
    for model, dispatch in zip(models[1:], (baseline, candidate)):
        moe = model.model.layers[1].mlp
        moe.experts = torch.nn.ModuleDict({str(i): e for i, e in enumerate(moe.experts) if i // 4 == rank})
        moe.moe = lambda x, ids, w, fn=dispatch, layer=moe: fn(layer.experts, x, ids, w)
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-4, eps=1e-4, foreach=False) for m in models]
    params = [dict(m.named_parameters()) for m in models]
    times = {1: [], 2: []}
    for step, tokens in enumerate(batches, 1):
        before = [{n: p.detach().clone() for n, p in ps.items()} for ps in params]
        for arm in ((0, 1, 2) if step % 2 else (0, 2, 1)):
            batch = tokens if arm == 0 else tokens[rank:rank+1]
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            opts[arm].zero_grad(set_to_none=True)
            logits = models[arm](batch[:, :-1]).logits
            loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), batch[:, 1:].reshape(-1))
            if arm:
                loss = loss / 2  # Local contribution to the global mean.
            loss.backward()
            if arm:
                for name, p in params[arm].items():
                    if '.mlp.experts.' not in name:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad)
            opts[arm].step()
            torch.cuda.synchronize()
            if arm == 0:
                ref_loss = loss.detach()
                continue
            elapsed = torch.tensor(1000 * (time.perf_counter() - start), device='cuda')
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            times[arm].append(elapsed.item())
            total = loss.detach().clone()
            dist.all_reduce(total)
            error = None
            try:
                key = 'loss'
                torch.testing.assert_close(total, ref_loss, atol=1e-5, rtol=1e-5)
                for name, p in params[arm].items():
                    r = params[0][name]
                    key = 'grad'
                    if r.grad is None:
                        raise RuntimeError(f'unexercised EP1 parameter: {name}')
                    if p.grad is None:
                        raise AssertionError('missing owner gradient')
                    for key, actual, expected, atol in (
                        ('grad', p.grad, r.grad, 2e-6),
                        ('delta', p.detach()-before[arm][name], r.detach()-before[0][name], 3e-7),
                        ('weight', p, r, 3e-7),
                        ('exp_avg', opts[arm].state[p]['exp_avg'], opts[0].state[r]['exp_avg'], 2e-7),
                        ('exp_avg_sq', opts[arm].state[p]['exp_avg_sq'], opts[0].state[r]['exp_avg_sq'], 1e-12),
                        ('step', opts[arm].state[p]['step'], opts[0].state[r]['step'], 0)):
                        torch.testing.assert_close(actual, expected, atol=atol, rtol=.002 if atol else 0)
            except AssertionError as exc:
                field = key if key == 'loss' else f'{key}/{name}'
                error = f'step {step} rank {rank} {field}: {exc}'
            errors = [None, None]
            dist.all_gather_object(errors, error)
            if any(errors):
                if arm == 1:
                    raise RuntimeError(f'EP2 baseline disagrees with EP1: {errors}')
                return dict(correct=False, reward=0, error=next(e for e in errors if e))
        metrics['checked_steps'] = step
    b, c = times[1][2:], times[2][2:]
    s = statistics.median(b) / statistics.median(c)
    return dict(correct=True, reward=s/(1+s), speedup=s, baseline_ms=b, candidate_ms=c)


sys.path.insert(0, '/work')
try:
    from dispatch import dispatch
except Exception as exc:
    metrics.update(correct=False, reward=0, error=f'candidate import: {exc}')
else:
    metrics.update(run(dispatch))
if rank == 0:
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    (logs / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    (logs / 'reward.txt').write_text(str(metrics['reward']) + '\n')
    print(json.dumps(metrics))
dist.destroy_process_group()
