# Harbor ROCm tasks

Independent Harbor tasks on AMD Instinct: ten single-GPU kernels and three [LLM training tasks](#training-tasks) on one or two GPUs.

## Kernel tasks

The ten kernel tasks measure individual operators. Backward tasks use the same backend and flags; forward tasks do not run backward automatically. Each starts with an unimplemented `/work/kernel.py`. The oracle installs a small wrapper around a real Primus-Turbo GPU operator; it doesn't copy a model, build ROCm, or require a local upstream checkout.

| Task | Agent implements | Oracle | Measured PyTorch baseline |
| --- | --- | --- | --- |
| `tasks/llm-gemm` | BF16 token projection `X @ W.T` | `gemm(..., trans_b=True)` | `F.linear` |
| `tasks/fp8-gemm` | Prequantized E4M3 projection, 1×128 activation and 128×128 weight scales (MI355X) | blockwise `gemm_fp8_impl` | lossless BF16 decode + `F.linear` |
| `tasks/causal-attention` | BF16 causal prefill, MHA + GQA (v2) | `flash_attn_func(..., causal=True)` | `F.scaled_dot_product_attention(..., is_causal=True)` |
| `tasks/causal-attention-bwd` | BF16 causal MHA gradients dQ, dK and dV, given O and LSE | `attention_aiter_backward_impl` | `aten._flash_attention_backward` |
| `tasks/moe-grouped-gemm` | BF16 projection of tokens sorted by expert | `grouped_gemm(..., trans_b=True)` | `torch._grouped_mm` |
| `tasks/moe-token-permute` | Stable top-2 expert-major BF16 packing | `token_permute(..., fused=True)` | `nonzero` + `index_select` |
| `tasks/moe-topk-router` | Group-limited sigmoid routing weights and expert mask | `fused_group_topk_routing_with_aux_score` | grouped `topk` + scatter |
| `tasks/rmsnorm-fwd` | BF16 row-wise RMSNorm with learned scale | `rmsnorm` | `F.rms_norm` |
| `tasks/rmsnorm-bwd` | BF16 RMSNorm input and learned-scale gradients | `rmsnorm_bwd` + weight reduction | eager analytic backward |
| `tasks/swiglu-with-probs` | BF16 packed gate/up with FP32 row probabilities | `swiglu_with_probs(..., row_mask=None)` | eager `F.silu` and multiplies |

Attention workload v2 retains both v1 MHA shapes and adds two GQA shapes. Compare scores within a version: v1 metrics have two `(B,S,H,D)` cases; v2 has four `(B,S,Hq,Hkv,D)` cases.

## Run a trial

Use a Linux x86-64 Docker host with a compatible AMD Instinct GPU (target: MI300X/MI355X), ROCm kernel driver, `/dev/kfd`, a GPU render node, and Docker Compose v2 or later. Pick an **idle** GPU. The container includes the user-space ROCm stack. Allow disk space for the [v26.2 base image](https://hub.docker.com/r/rocm/primus/tags) (~22 GB compressed) and Docker layers.

```sh
uv tool install 'harbor==0.27.0'
# Defaults to /dev/dri/renderD128; choose the render node of your allocated GPU.
export ROCM_RENDER_DEVICE=/dev/dri/renderD128
test -c /dev/kfd && test -c "$ROCM_RENDER_DEVICE"
harbor run -p tasks/llm-gemm -a oracle -e docker -n 1
harbor run -p tasks/causal-attention -a oracle -e docker -n 1
harbor run -p tasks/rmsnorm-bwd -a oracle -e docker -n 1
# Untouched stub: expect zero reward on a working GPU.
harbor run -p tasks/llm-gemm -a nop -e docker -n 1
```

Replace `oracle` with your Harbor coding agent and its model options to train/evaluate a policy. Each task's Compose overlay passes just KFD and its selected render node(s); do not request Harbor's generic `gpus` resource (Docker may interpret it as an NVIDIA request). Run trials serially per GPU.

## Training tasks

All start with **working** code, random weights, synthetic tokens and AdamW. No checkpoint or dataset downloads.

| Task | Editable boundary | Correctness reference | Timed baseline |
|---|---|---|---|
| [Qwen3-0.6B](tasks/qwen3-train-step/instruction.md), 1 GPU | Complete BF16-autocast dense step, 256 next-token targets | Eager step from the same initial state | Same eager step |
| [Llama 3.2-1B](tasks/llama32-accumulation/instruction.md), 1 GPU | Two BF16-autocast microbatches; accumulate over unequal valid-target counts | One masked CE over concatenated logits; its two logit gradients drive the backwards in order | Same global-objective replay |
| [DeepSeek-V3 short stack](tasks/deepseek-v3-ep2/instruction.md), 2 GPUs | Differentiable EP2 dispatch, expert compute and combine in a two-layer FP32 decoder | Unsharded EP1, both sequences together; check each owner and replica | Same two ranks, gather/compute/all-reduce, **not** EP1 |

Use the same Docker setup as above. For EP2 select two distinct **idle physical GPUs** by PCI address, not two render nodes of the same GPU:

```sh
harbor run -p tasks/qwen3-train-step -a nop -e docker -n 1
harbor run -p tasks/llama32-accumulation -a oracle -e docker -n 1
: "${ROCM_RENDER_DEVICE:?export first allocated render node}" "${ROCM_RENDER_DEVICE_2:?export second}"
harbor run -p tasks/deepseek-v3-ep2 -a oracle -e docker -n 1
```

Each arm independently advances for six steps. Compare losses, named gradients, Adam moments and counters, deltas and resulting weights on **every** timed-size update. Time four synchronized complete steps after two warmups; EP2 uses the slower rank at each step. No reference comparisons or input generation inside timing. `metrics.json` records the seed, measured pairs on success or first numerical failure. Reward uses the same `s/(1+s)` scale as kernels; a valid `nop` scores near 0.5, **not zero**. These short trajectories do not measure convergence or production-scale throughput. See [measured results and fault controls](VALIDATION.md#single-gpu-qwen3-training-step).

Qwen and Llama use identical standalone `tests/verify.py`; only `tests/workload.py` defines their model, batch and reference. EP2 keeps its rank ownership, reductions and EP1 comparison explicit in its own verifier. No common trainer or external checkout is needed.

## Kernel grading and artifacts

The verifier first runs two fresh correctness checks for **each** shape against an independent reference (higher-precision math rounded to the specified output dtype for numerical kernels; exact token packing and routing masks). It rejects wrong shape, dtype, device, numerical mismatches and input mutation. On success, it runs four warmup pairs and twelve measured pairs per shape, alternating candidate/baseline order on fresh inputs. Device-synchronized wall time includes dispatch and output production, not input generation, reference computation or comparisons. Timed outputs are checked too; returning a cached answer doesn't qualify.

For each shape `speedup = median(baseline_ms) / median(candidate_ms)`. A correct result earns `s / (1 + s)` for geometric mean speedup `s` (parity = 0.5); a bad submission earns 0. Missing ROCm or a broken baseline is an environment/verifier error, **not** a valid score. In `jobs/<job>/<trial>/verifier/`, read Harbor's scalar `reward.txt` and `metrics.json` (seed, GPU, PyTorch/HIP versions, per-shape median milliseconds and speedups on success, error message on failure). Compare scores on the same idle hardware. This in-process evaluator is for cooperative optimization, not secure execution of hostile submissions.

## Reproducible source

The Dockerfiles pin `rocm/primus:v26.2` by manifest digest. Its published OCI build history specifies `TURBO_COMMIT=45fe919d3993d18d0bda9a61cbcd778c7bc03f41` and installs that checkout. Our oracle calls and workload conventions correspond to these public sources:

- GEMM: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/gemm.py), [upstream test](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/tests/pytorch/ops/test_gemm.py).
- Block-scaled FP8 GEMM: [public op and its blockwise call](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/gemm_fp8.py), [prequantized kernel dispatcher](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/kernels/gemm/gemm_fp8_impl.py).
- Attention: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/attention/flash_attn_interface.py), [training backward dispatch](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/kernels/attention/attention_aiter_impl.py), [upstream test](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/tests/pytorch/ops/test_attention.py).
- MoE grouped GEMM: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/grouped_gemm.py), [PyTorch baseline](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/benchmark/ops/bench_grouped_gemm_torch.py).
- MoE token packing: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/moe/permutation.py).
- MoE top-k router: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/moe/fused_moe_router.py), [grouped selection kernel](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/triton/moe/fused_router_kernel.py).
- RMSNorm: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/normalization.py), [forward kernel](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/csrc/kernels/normalization/normalization_fwd.cu), [backward kernel](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/csrc/kernels/normalization/normalization_bwd.cu).
- Weighted SwiGLU: [operator](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/pytorch/ops/activation.py), [forward kernel](https://github.com/AMD-AGI/Primus-Turbo/blob/45fe919d3993d18d0bda9a61cbcd778c7bc03f41/primus_turbo/triton/activation/swiglu_kernel.py).

## Test or add a task

On a CPU machine with Transformers supporting Qwen3 and PyTorch supporting BF16 `torch._grouped_mm` (tested together in the pinned image), `python -m unittest discover -s tests -v` checks the numerical gates, positive and negative scoring paths and output files on small tensors. It neither executes the Primus GPU oracles nor estimates their performance. Use `oracle` **and** `nop` trials on ROCm for runtime validation.

To add a kernel task, copy a kernel directory under `tasks/`. Update `instruction.md`, `environment/kernel.py`, the upstream wrapper in `solution/solve.sh`, and `tests/workload.py` (shapes, input generator, independent FP32 reference, baseline, tolerance). Keep `tests/verify.py` identical across kernel tasks: each copy must work when Harbor uploads **only** that task's tests. Add a CPU wrong-answer case and run both agents on the intended device before using the rewards.

For a backward task, `workload.inputs` prepares any saved forward state and the upstream gradient outside timing. Return a tuple of all requested gradients from the same `run(*inputs)` interface; the shared verifier checks each gradient against an independent reference.
