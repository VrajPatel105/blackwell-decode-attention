# blackwell-decode-attention

A CUDA C++ kernel for decode attention: one new query token looks at all the cached keys and values (K/V).

The INT8 paged K/V layout comes from my paged inference engine. This repo does not depend on the engine. I kept the two projects separate, so it runs on test data in the same layout.

Profiling shows the INT8 kernel runs about 2.8 times as many instructions as the fp16 split kernel and makes about as many memory requests, despite reading half the bytes. I am still working on the fix.

## Kernels

1. `01_single_block_fp16`: one thread block per head.
2. `02_split_kv_fp16`: splits the K/V of each head across several thread blocks, then merges the results.
3. `03_int8_paged`: split K/V, with INT8 values stored in scattered blocks of 64 tokens. The kernel finds each block through a block table and applies its scale.

## Results

RTX 5080 Laptop, 32 heads, head size 128. The split kernels use 32 splits (`S = 32`). Each number is the median of 5 runs.

Time in milliseconds (lower is better):

| Cached tokens | Single block (fp16) | Split K/V (fp16) | Paged (INT8) |
|---|---|---|---|
| 1024 | 0.069 | 0.045 | 0.061 |
| 4097 | 0.265 | 0.119 | 0.172 |
| 8192 | 0.467 | 0.208 | 0.344 |

Percent of the memory bandwidth ceiling, about 780 GB/s (higher is better):

| Cached tokens | Single block (fp16) | Split K/V (fp16) | Paged (INT8) |
|---|---|---|---|
| 1024 | 31% | 48% | 18% |
| 4097 | 33% | 73% | 25% |
| 8192 | 37% | 83% | 25% |

The ceiling is the measured speed of a plain GPU memory copy. The percent shows how close each kernel gets to it, based on the bytes that kernel has to move.

- At 4097 and 8192 tokens, splitting K/V is about 2.2 times faster than a single block.
- At short lengths (100 tokens or fewer), splitting is slower than a single block.
- I tried 1 to 64 splits. 32 was the best for long sequences.
- The INT8 kernel gives correct results but is slower than the fp16 split kernel, even though it reads about half as many bytes. I have not found the reason yet. Profiling it is the next step.

## Correctness

All three kernels match PyTorch at 1, 100, 1024, 4097 and 8192 tokens. For INT8, PyTorch uses the same dequantized values as the kernel.

## Run it

From the repo root:

```bash
python -m oracle.make_fixtures
python -m oracle.make_fixtures_int8
cmake -S . -B build
cmake --build build -j
./build/decode           # correctness only
./build/decode --bench   # correctness and timing
python scripts/sweep.py  # compare split counts
```