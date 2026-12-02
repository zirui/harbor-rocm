import json
import math
import secrets
import statistics
import sys
import time
from pathlib import Path

import torch


class CandidateError(Exception):
    """Distinguish a bad submission from a broken reference, baseline or host."""


def check(out, ref, atol):
    # assert_close also checks dtype, device and shape, and rejects NaNs.
    torch.testing.assert_close(out, ref.to(torch.bfloat16), rtol=0.02, atol=atol)


def timed(fn, args):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    out = fn(*args)
    torch.cuda.synchronize()
    return out, (time.perf_counter_ns() - start) / 1e6


@torch.no_grad()
def evaluate(candidate, workload, device="cuda"):
    # All shapes must pass before *any* performance measurement.
    for shape in workload.SHAPES:
        for _ in range(2):
            args = workload.inputs(shape, device)
            ref = workload.reference(*args)
            before = [x.clone() for x in args]
            try:
                check(candidate(*args), ref, workload.ATOL)
                if not all(torch.equal(x, prev) for x, prev in zip(args, before)):
                    raise ValueError("Candidate modified an input")
            except Exception as exc:
                raise CandidateError(str(exc)) from exc

    cases = []
    for shape in workload.SHAPES:
        functions = [("baseline", workload.baseline), ("candidate", candidate)]
        samples = {name: [] for name, _ in functions}
        for i in range(16):  # Four warmups, then twelve paired measurements.
            args = workload.inputs(shape, device)
            ref = workload.reference(*args)
            for name, fn in functions:
                try:
                    out, ms = timed(fn, args)
                    check(out, ref, workload.ATOL)  # Outside the timed region.
                except Exception as exc:
                    if name == "candidate":
                        raise CandidateError(str(exc)) from exc
                    raise
                if i >= 4:
                    samples[name].append(ms)
            functions.reverse()  # Alternate which implementation gets the warm cache.
        baseline = statistics.median(samples["baseline"])
        latency = statistics.median(samples["candidate"])
        cases.append(dict(shape=shape, baseline_ms=baseline, candidate_ms=latency,
                          speedup=baseline / latency))
    return cases


def score(workload, device, metrics, logs):
    try:
        try:
            from kernel import run
        except Exception as exc:
            raise CandidateError(str(exc)) from exc
        cases = evaluate(run, workload, device)
        speedup = statistics.geometric_mean(c["speedup"] for c in cases)
        if not math.isfinite(speedup) or speedup <= 0:
            raise ValueError("Invalid timing ratio")
        reward = speedup / (1 + speedup)
        metrics.update(correct=True, cases=cases, speedup=speedup)
    except CandidateError as exc:
        reward = 0.0
        metrics.update(correct=False, error=f"{type(exc.__cause__).__name__}: {exc}")
    metrics["reward"] = reward
    (logs / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    (logs / "reward.txt").write_text(f"{reward}\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    import workload

    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A visible ROCm GPU is required; refusing to score this trial")
    # Fail as an environment error, not as a bad submission, if the image is broken.
    from primus_turbo.pytorch.ops import flash_attn_func, gemm  # noqa: F401

    seed = secrets.randbits(32)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    metrics = dict(seed=seed, gpu=torch.cuda.get_device_name(), hip=torch.version.hip,
                   torch=torch.__version__, warmups=4, repeats=12)
    sys.path.insert(0, "/work")
    score(workload, "cuda", metrics, logs)
