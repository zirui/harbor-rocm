import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


def fixture():
    config = Qwen3Config(vocab_size=151936, hidden_size=1024, intermediate_size=3072,
                         num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                         head_dim=128, max_position_embeddings=40960, rope_theta=1000000.,
                         tie_word_embeddings=True, use_cache=False, attn_implementation='sdpa')
    model = Qwen3ForCausalLM(config).cuda().train()
    return model, [torch.randint(config.vocab_size, (2, 129), device='cuda') for _ in range(6)]


def reference(model, optimizer, tokens):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        out = model(input_ids=tokens[:, :-1], use_cache=False)
    loss = F.cross_entropy(out.logits.float().reshape(-1, model.config.vocab_size), tokens[:, 1:].reshape(-1))
    loss.backward()
    optimizer.step()
    return loss.detach()
