# MI355X forward and backward validation

At commit `8f1d4e44fc2baa737599a1d00bd973ef25dea2f4`, all **20 Harbor trials** completed without errors or retries. Each oracle passed every shape against its task's independent reference (24 shapes total). All ten `nop` trials earned zero from the unimplemented stub (`NotImplementedError`), with no timings.

Each trial had one visible AMD Instinct MI355X (`gfx950`), verified by PCI address. Software: Harbor 0.27.0, PyTorch `2.10.0a0+git449b176`, HIP `7.2.26015`, Primus-Turbo `0.2.0+45fe919`. The task Dockerfiles used `rocm/primus:v26.2@sha256:aa6fe22be0aff81de1e67d5754daf2e5d838ed781dbe592f10ceddf614b782d9`.

| Task | Pass | Shapes | Oracle geomean speedup | Oracle reward |
| --- | --- | ---: | ---: | ---: |
| `rmsnorm-fwd` | Forward | 3 | 0.8182× | 0.4500 |
| `rmsnorm-bwd` | Backward | 2 | 3.0000× | 0.7500 |
| `causal-attention` | Forward | 4 | 0.9172× | 0.4784 |
| `causal-attention-bwd` | Backward | 2 | 0.5666× | 0.3617 |
| `llm-gemm` | Forward | 2 | 0.6203× | 0.3828 |
| `fp8-gemm` | Forward | 2 | 1.1249× | 0.5294 |
| `moe-grouped-gemm` | Forward | 3 | 1.2487× | 0.5553 |
| `moe-token-permute` | Forward | 2 | 0.6161× | 0.3812 |
| `moe-topk-router` | Forward | 2 | 1.1494× | 0.5348 |
| `swiglu-with-probs` | Forward | 2 | 0.9035× | 0.4746 |

Per shape: two fresh correctness checks, four warmup pairs, then twelve measured pairs in alternating order. Speedup is median PyTorch baseline time divided by median oracle time; reward is `s/(1+s)` for the task's geometric mean speedup `s`. Below 1× means **correct but slower**. The FP8 GEMM baseline includes decode to BF16 and `F.linear`, not native FP8 GEMM. Forward and backward tasks have different shapes and baselines; their scores are not forward/backward latency ratios.

## Paired correctness checks (not timed or scored)

With fixed inputs and nonuniform incoming gradients, both Primus forward → task backward pairs passed at the published task tolerances against independent FP32 math and autograd:

- **RMSNorm** `(32,4096)`: compared output, `dX` and `dGamma` using the same `X` and `gamma` in both directions. The reference rounds each row's `dGamma` contribution to BF16 before FP32 reduction. Output and `dGamma` matched the BF16 reference exactly; max absolute `dX` error was 0.000977.
- **Causal MHA**, `(B,S,Hq=Hkv,D)=(1,256,8,64)` and `(1,256,8,128)`, no dropout: the task backward consumed the actual oracle output and the forward context's saved LSE and RNG state. Compared output, `dQ`, `dK` and `dV` for each head width.

All 11 tensor comparisons passed across three configurations. The largest elementwise error divided by its allowed `atol + rtol * abs(reference)` was below 0.7021. These checks validate the paired interfaces, not end-to-end training performance.

To repeat the Harbor comparison from the tested checkout, set `ROCM_RENDER_DEVICE` to the verified render node of an idle allocated GPU (see [setup](README.md#run-a-trial)), then run:

```sh
: "${ROCM_RENDER_DEVICE:?export the allocated GPU render node first}"
for kernel in tasks/*/environment/kernel.py; do
  task=${kernel%/environment/kernel.py}
  for agent in oracle nop; do
    harbor run -p "$task" -a "$agent" -e docker -n 1
  done
done
```

## Single-GPU Qwen3 training step

Six serial Harbor 0.27.0 trials on CRS 113, one MI355X visible in each container (`0003:00:03.0`, renderD176). Same pinned v26.2 image as above, Transformers 4.55.0. Six other GPUs were busy; these are paired comparisons, not isolated-node peak throughput. Both arms ran the 28-layer, 596,049,920-parameter model on fresh synthetic tokens. All named training tensors were checked after every step, not just a sample of output rows.

| Submission | Seed | Verified steps | Median baseline / candidate (ms) | Speedup | Reward |
|---|---:|---:|---:|---:|---:|
| Starter (`nop`) | 1498069265 | 6 | 66.62 / 67.73 | 0.984× | 0.4959 |
| Starter (`nop`) | 744412278 | 6 | 83.68 / 82.04 | 1.020× | 0.5049 |
| Batched weight decay (`oracle`) | 1343338255 | 6 | 68.88 / 67.14 | 1.026× | 0.5064 |
| Batched weight decay (`oracle`) | 169536662 | 6 | 71.86 / 66.41 | 1.082× | 0.5197 |
| Divide gradients by two before AdamW | 219529616 | 0 | first mismatch: step 1, embedding gradient | — | 0 |
| Zero the first moment before update 2 | 1019317102 | 1 | first mismatch: step 2, embedding first moment | — | 0 |

The oracle batches only decoupled weight decay, preserving Adam's moment arithmetic. The small timing difference is not a claim of a general speedup. A separate mathematically equivalent control, changing **all** of AdamW to `foreach=True`, failed twice at step 2 on the embedding gradient. To distinguish isolated near-zero outliers from trajectory drift, two more fresh replays measured `||candidate − reference||₂ / ||reference||₂` for each named tensor at every step without stopping at the first mismatch. The largest per-tensor **update-delta** ratios were 9.70% and 7.52%, while the largest relative loss differences were below 0.006%. We retained the strict short-trajectory contract rather than widening tolerances to accept that drift. This is not evidence that foreach AdamW is wrong or would converge worse.

The injected-fault trials used temporary copies of the task with only the oracle submission changed. `python -m unittest discover -s tests -v` in the same image repeats both faults and the passing control on a two-layer CPU Qwen3; it also runs the original kernel regressions.
