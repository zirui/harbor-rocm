import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM


def fixture():
    config = LlamaConfig(vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
                         num_attention_heads=32, num_key_value_heads=8, tie_word_embeddings=True,
                         rope_theta=500000., max_position_embeddings=131072, rms_norm_eps=1e-5,
                         rope_scaling=dict(rope_type='llama3', factor=32., low_freq_factor=1.,
                                           high_freq_factor=4., original_max_position_embeddings=8192),
                         use_cache=False, attn_implementation='sdpa')
    model = LlamaForCausalLM(config).cuda().train()
    batches = []
    for step in range(6):
        tokens = torch.randint(config.vocab_size, (2, 129), device='cuda')
        labels = tokens[:, 1:].clone()
        labels[step % 2, 17 + step:] = -100
        batches.append(torch.stack((tokens[:, :-1], labels), dim=1))
    return model, batches


def reference(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    # One global masked objective; replay its VJPs in FP32 accumulation order.
    outputs = []
    for ids in batch[:, 0]:
        with torch.autocast(batch.device.type, dtype=torch.bfloat16):
            outputs.append(model(ids[None]).logits[0])
    logits = torch.cat([out.detach().float() for out in outputs]).requires_grad_()
    loss = F.cross_entropy(logits, batch[:, 1].reshape(-1))
    grad, = torch.autograd.grad(loss, logits)
    for out, g in zip(outputs, grad.chunk(len(outputs))):
        out.backward(g)
    optimizer.step()
    return loss.detach()
