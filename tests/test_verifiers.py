"""CPU-only verifier regression tests. These are not ROCm performance results."""

import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

TASKS = Path(__file__).resolve().parents[1] / "tasks"


def wrong_projection(x, weight):
    return x @ weight.reshape(x.shape[-1], -1)  # Wrong RHS layout, valid shape.


def noncausal(q, k, v):
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


def interleaved_kv(q, k, v):
    copies = q.size(2) // k.size(2)
    k, v = (t.repeat(1, 1, copies, 1).transpose(1, 2) for t in (k, v))
    return F.scaled_dot_product_attention(q.transpose(1, 2), k, v, is_causal=True).transpose(1, 2)


def cpu_attention_backward(q, k, v, out, lse, do, state):
    do, q, k, v, out = (x.transpose(1, 2) for x in (do, q, k, v, out))
    grads = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        do, q, k, v, out, lse, 0.0, True)
    return tuple(g.transpose(1, 2) for g in grads)


def global_router(logits):
    weights, ids = logits.sigmoid().topk(4)
    probs = torch.zeros_like(logits).scatter_(1, ids, 1.5 * weights / weights.sum(1, keepdim=True))
    return probs, probs != 0


def unweighted_swiglu(x, probs):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


class VerifierTests(unittest.TestCase):
    def test_standalone_verifiers_match(self):
        expected = (TASKS / "llm-gemm/tests/verify.py").read_bytes()
        for kernel in TASKS.glob("*/environment/kernel.py"):
            self.assertEqual((kernel.parents[1] / "tests/verify.py").read_bytes(), expected, kernel)

    def test_scoring(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        cases = [("llm-gemm", (7, 32, 16), wrong_projection),
                 ("fp8-gemm", (16, 256, 256),
                  lambda xq, wq, sx, sw: (xq.float() @ wq.float().T).bfloat16()),
                 ("causal-attention", (1, 16, 4, 4, 8), noncausal),
                 ("causal-attention", (1, 16, 4, 2, 8), interleaved_kv),
                 ("moe-grouped-gemm", ("empty-middle", (2, 0, 6), 16, 32),
                  lambda x, w, lens, ends: F.linear(x, w[0])),
                 ("moe-token-permute", ("skewed", 32, 8, 64),
                  lambda x, mask: x.repeat_interleave(2, dim=0)),
                 ("moe-token-permute", ("distributed", 32, 8, 64),
                  lambda x, mask: x[mask.T.nonzero()[:, 1]] * 1.0078125),
                 ("moe-topk-router", ("outlier", 16, 32), global_router),
                 ("moe-topk-router", ("clustered", 16, 64),
                  lambda logits: (global_router(logits)[0], torch.ones_like(logits, dtype=torch.bool))),
                 ("moe-topk-router", ("clustered", 16, 32),
                  lambda logits: (global_router(logits)[0] / 1.5, global_router(logits)[1])),
                 ("rmsnorm-fwd", (32, 64),
                  lambda x, gamma: F.rms_norm(x, (x.size(-1),), gamma, eps=0.0)),
                 ("rmsnorm-bwd", (32, 64),
                  lambda x, g, dy: (workload.baseline(x, g, dy)[0], (dy * x).sum(0))),
                 ("rmsnorm-bwd", (32, 64),
                  lambda x, g, dy: (dy * g, workload.baseline(x, g, dy)[1])),
                 ("swiglu-with-probs", ("routed", 16, 32), unweighted_swiglu)]
        # Preserve the other two correct gradients while dropping one backward contribution.
        for index in range(3):
            cases.append(("causal-attention-bwd", (1, 32, 4, 16), lambda *args, i=index: tuple(
                torch.zeros_like(g) if j == i else g for j, g in enumerate(cpu_attention_backward(*args)))))
        for name, shape, wrong in cases:
            tests = TASKS / name / "tests"
            workload = SimpleNamespace(**runpy.run_path(str(tests / "workload.py")))
            workload.SHAPES = [shape]
            if name == "causal-attention-bwd":
                workload.baseline = cpu_attention_backward  # ROCm aten op has no CPU implementation.
            score = runpy.run_path(str(tests / "verify.py"))["score"]
            for correct, run in [(False, wrong), (True, workload.baseline)]:
                with self.subTest(task=name, correct=correct), tempfile.TemporaryDirectory() as tmp:
                    logs = Path(tmp)
                    # Install a candidate under the same module name used inside Harbor.
                    sys.modules["kernel"] = SimpleNamespace(run=run)
                    self.addCleanup(sys.modules.pop, "kernel", None)
                    with patch.object(torch.cuda, "synchronize") as sync, contextlib.redirect_stdout(io.StringIO()):
                        score(workload, "cpu", {}, logs)
                    metrics = json.loads((logs / "metrics.json").read_text())
                    reward = float((logs / "reward.txt").read_text())
                    self.assertIs(metrics["correct"], correct)
                    self.assertEqual(metrics["reward"], reward)
                    if correct:
                        self.assertGreater(reward, 0)
                        self.assertLess(reward, 1)
                        self.assertGreater(metrics["cases"][0]["baseline_ms"], 0)
                    else:
                        sync.assert_not_called()
                        self.assertEqual(reward, 0)
                        self.assertNotIn("cases", metrics)


if __name__ == "__main__":
    unittest.main()
