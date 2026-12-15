import statistics
import torch

H, D = 32, 128
flush = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda")
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

for L in (1024, 4097, 8192):
    q = torch.randn(1, H, 1, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, H, L, D, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    times = []
    for i in range(220):
        flush.zero_()
        start.record()
        torch.nn.functional.scaled_dot_product_attention(q, k, v)
        end.record()
        torch.cuda.synchronize()
        if i >= 20:  # skip warmup
            times.append(start.elapsed_time(end))
    print(L, f"{statistics.median(times):.4f} ms")
