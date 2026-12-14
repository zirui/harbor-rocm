import torch
import torch.nn.functional as F


def train_step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    count = (batch[:, 1] != -100).sum()
    total = 0.
    for ids, labels in batch:
        with torch.autocast(batch.device.type, dtype=torch.bfloat16):
            logits = model(ids[None]).logits[0]
        loss = F.cross_entropy(logits.float(), labels, reduction='sum') / count
        loss.backward()
        total = total + loss.detach()
    optimizer.step()
    return total
