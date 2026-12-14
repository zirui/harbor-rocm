import copy
import runpy
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

TASKS = Path(__file__).resolve().parents[1] / 'tasks'
LLAMA = TASKS / 'llama32-accumulation'


class TrainingTaskTests(unittest.TestCase):
    def test_standalone_copies(self):
        self.assertEqual((LLAMA / 'tests/verify.py').read_bytes(),
                         (TASKS / 'qwen3-train-step/tests/verify.py').read_bytes())
        ep = TASKS / 'deepseek-v3-ep2'
        self.assertEqual((ep / 'tests/baseline.py').read_bytes(), (ep / 'environment/dispatch.py').read_bytes())

    def test_token_mean(self):
        torch.manual_seed(41)
        torch.set_num_threads(1)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                 tie_word_embeddings=True, use_cache=False, attn_implementation='sdpa'))
        batches = [torch.randint(64, (2, 2, 16)) for _ in range(4)]
        for b in batches:
            b[0, 1, 3:] = -100
        replay = runpy.run_path(str(LLAMA / 'tests/verify.py'))['replay']
        reference = runpy.run_path(str(LLAMA / 'tests/workload.py'))['reference']
        starter = runpy.run_path(str(LLAMA / 'environment/train_step.py'))['train_step']
        metrics = {}
        replay(copy.deepcopy(model), reference, starter, batches, metrics)
        self.assertTrue(metrics['correct'])

        def mean_of_means(m, opt, batch):
            opt.zero_grad()
            losses = []
            for ids, labels in batch:
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    logits = m(ids[None]).logits[0]
                losses.append(torch.nn.functional.cross_entropy(logits.float(), labels))
            loss = sum(losses) / 2
            loss.backward()
            opt.step()
            return loss.detach()

        with self.assertRaisesRegex(ValueError, 'step 1 loss'):
            replay(copy.deepcopy(model), reference, mean_of_means, batches, {})
