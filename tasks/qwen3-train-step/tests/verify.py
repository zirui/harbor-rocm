"""Differential full-step replay; the two arms never exchange training state."""
import copy
import json
import secrets
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


def reference(model, optimizer, tokens):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        out = model(input_ids=tokens[:, :-1], use_cache=False)
    loss = F.cross_entropy(out.logits.float().reshape(-1, model.config.vocab_size),
                           tokens[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()
    return loss.detach()


def check(key, actual, expected, atol, rtol):
    if not expected.isfinite().all():
        raise FloatingPointError(f'nonfinite reference: {key}')
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise ValueError(f'{key}: {exc}') from exc


def replay(model, candidate, batches, metrics):
    models = [model, copy.deepcopy(model)]
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=False) for m in models]
    params = [dict(m.named_parameters()) for m in models]
    times = [[], []]
    for step, tokens in enumerate(batches, 1):
        before = [{n: p.detach().clone() for n, p in ps.items()} for ps in params]
        losses = [None, None]
        for i in ((0, 1) if step % 2 else (1, 0)):
            batch = tokens.clone()
            if batch.is_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                losses[i] = (reference, candidate)[i](models[i], opts[i], batch)
                if batch.is_cuda:
                    torch.cuda.synchronize()
            except Exception as exc:
                if i == 0:
                    raise RuntimeError(f'step {step} reference failed') from exc
                raise ValueError(f'step {step} candidate: {exc}') from exc
            times[i].append(1000 * (time.perf_counter() - start))
            if not torch.equal(batch, tokens):
                raise ValueError(f'step {step}: input mutation')

        with torch.no_grad():
            tag = f'step {step}'
            check(f'{tag} loss', losses[1], losses[0], 1e-4, 1e-4)
            for name, r in params[0].items():
                p = params[1][name]
                check(f'{tag} grad/{name}', p.grad, r.grad, 2e-6, 0.02)
                for key, atol, rtol in [('exp_avg', 2e-7, 0.02), ('exp_avg_sq', 1e-12, 0.04), ('step', 0, 0)]:
                    check(f'{tag} {key}/{name}', opts[1].state[p].get(key), opts[0].state[r][key], atol, rtol)
                check(f'{tag} delta/{name}', p - before[1][name], r - before[0][name], 1e-6, 0.02)
                check(f'{tag} weight/{name}', p, r, 2e-6, 1e-4)
            norms = [torch.stack([p.grad.norm() for p in ps.values()]).norm() for ps in params]
            check(f'{tag} grad_norm', norms[1], norms[0], 1e-6, 0.005)
        metrics['checked_steps'] = step
    metrics['first_step_ms'] = [t[0] for t in times]
    metrics['baseline_ms'], metrics['candidate_ms'] = [t[2:] for t in times]
    s = statistics.median(times[0][2:]) / statistics.median(times[1][2:])
    metrics.update(correct=True, speedup=s, reward=s / (1 + s))


if __name__ == '__main__':
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError('requires exactly one visible ROCm GPU')
    seed = secrets.randbits(31)
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=151936, hidden_size=1024, intermediate_size=3072,
                         num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                         head_dim=128, max_position_embeddings=40960, rope_theta=1000000.,
                         tie_word_embeddings=True, use_cache=False, attn_implementation='sdpa')
    model = Qwen3ForCausalLM(config).cuda().train()
    batches = [torch.randint(config.vocab_size, (2, 129), device='cuda') for _ in range(6)]
    metrics = dict(seed=seed, gpu=torch.cuda.get_device_name(), torch=torch.__version__, hip=torch.version.hip,
                   parameters=sum(p.numel() for p in model.parameters()), checked_steps=0)
    sys.path.insert(0, '/work')
    try:
        from train_step import train_step
    except Exception as exc:
        metrics.update(correct=False, reward=0, error=f'candidate import: {exc}')
    else:
        try:
            replay(model, train_step, batches, metrics)
        except ValueError as exc:
            metrics.update(correct=False, reward=0, error=str(exc))
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    (logs / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    (logs / 'reward.txt').write_text(str(metrics['reward']) + '\n')
    print(json.dumps(metrics))
