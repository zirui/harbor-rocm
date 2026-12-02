Implement `run(x, gamma)` in `/work/kernel.py`: RMSNorm forward on contiguous BF16 `x[tokens,hidden]` and `gamma[hidden]` on one ROCm GPU. For each row `r`, return `gamma * r / sqrt(mean(r**2) + 1e-6)` as a BF16 row. Output has the same shape and device as `x`. No mean subtraction, bias, residual, gradients or auxiliary outputs.

Optimize for `(tokens,hidden) = (32,4096), (2048,4096), (2048,7168)`. Gamma varies by feature; near-zero rows make the explicit epsilon significant. Do not mutate inputs or cache outputs. Only change `/work/kernel.py` and optional implementation files under `/work`.

All cases must match an FP32 row-wise formula rounded to BF16 (`atol=0.002, rtol=0.02`). Fresh outputs are checked during timing. The measured baseline is BF16 PyTorch `F.rms_norm` with the same epsilon. Correct solutions earn `s / (1 + s)` for geometric mean median speedup `s`; incorrect ones earn zero.
