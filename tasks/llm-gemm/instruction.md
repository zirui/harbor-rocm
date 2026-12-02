Implement `run(x, weight)` in `/work/kernel.py`: the BF16 linear projection of a batch of token activations, without bias. Return `x @ weight.T` as a BF16 tensor of shape `[M, N]` on the input GPU. Inputs are contiguous BF16 tensors `x[M, K]` and `weight[N, K]`. Forward only; do not mutate inputs or cache outputs.

Optimize for `(M,N,K) = (128,4096,1024)` and `(512,2048,2048)` on AMD Instinct. You may use PyTorch, the installed Primus-Turbo operators, or your own ROCm kernel. Only change `/work/kernel.py` and optional implementation files under `/work`.

Both shapes must match FP32 matmul rounded to BF16 (`atol=0.006, rtol=0.02`) before benchmarking. Fresh outputs are also checked during timing. The baseline is BF16 `torch.nn.functional.linear`. Let `s` be the geometric mean across shapes of baseline / candidate median latency. Correct solutions earn `s / (1 + s)`; incorrect ones earn zero.
