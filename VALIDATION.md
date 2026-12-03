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
for task in tasks/*; do
  for agent in oracle nop; do
    harbor run -p "$task" -a "$agent" -e docker -n 1
  done
done
```
