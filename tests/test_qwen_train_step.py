"""Run in the task image on CPU. Faults alter real AdamW state, not reported loss."""
import copy
import runpy
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

TASK = Path(__file__).resolve().parents[1] / 'tasks/qwen3-train-step'
replay = runpy.run_path(str(TASK / 'tests/verify.py'))['replay']
reference = runpy.run_path(str(TASK / 'tests/workload.py'))['reference']
starter = runpy.run_path(str(TASK / 'environment/train_step.py'))['train_step']


class TrainingTests(unittest.TestCase):
    def test_trajectory(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                head_dim=16, tie_word_embeddings=True, attn_implementation='sdpa'))
        batches = [torch.randint(64, (2, 9)) for _ in range(4)]
        metrics = {}
        replay(copy.deepcopy(model), reference, starter, batches, metrics)
        self.assertEqual(metrics['checked_steps'], 4)
        self.assertGreater(metrics['reward'], 0)
        for fault, first in [('divide', 'step 1 grad/'), ('reset', 'step 2 exp_avg/')]:
            def broken(m, opt, batch):
                def inject(*_):
                    for p in m.parameters():
                        if fault == 'divide':
                            p.grad.mul_(0.5)
                        elif opt.state[p] and opt.state[p]['step'].item() == 1:
                            opt.state[p]['exp_avg'].zero_()
                with opt.register_step_pre_hook(inject):
                    return starter(m, opt, batch)
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, first):
                replay(copy.deepcopy(model), reference, broken, batches, {})
