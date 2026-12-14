"""Runnable baseline. Optimize this file only."""
import torch
import torch.nn.functional as F


def train_step(model, optimizer, tokens):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        logits = model(tokens[:, :-1], use_cache=False).logits
        loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()
    return loss.detach()
