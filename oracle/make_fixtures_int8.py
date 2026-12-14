from pathlib import Path

import torch

from oracle.oracle import torch_sdpa

import numpy

BASE_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = BASE_DIR / "fixtures_int8"

H, D = 32, 128
BLOCK_SIZE = 64  # same as the engine
SPARE_BLOCKS = 8  # blocks in the pool that belong to no one


def quantize_blocks(x, block_table, num_total_blocks):
    """Split [H, L, D] into an INT8 pool [num_total_blocks, H, BLOCK_SIZE, D].

    Symmetric, one scale per block per head, same as the engine.
    """
    length = x.shape[1]

    # unused slots and unused blocks hold junk, unused scales are NaN
    pool = torch.randint(-127, 128, (num_total_blocks, H, BLOCK_SIZE, D), dtype=torch.int8)
    scales = torch.full((num_total_blocks, H), float("nan"), dtype=torch.float32)

    for i, block in enumerate(block_table.tolist()):
        start = i * BLOCK_SIZE
        chunk = x[:, start:start + BLOCK_SIZE].float()  # [H, filled, D]
        scale = chunk.abs().amax(dim=(1, 2)).clamp_min(1e-8) / 127.0
        quantized = torch.round(chunk / scale[:, None, None]).clamp(-127, 127)

        pool[block, :, :chunk.shape[1]] = quantized.to(torch.int8)
        scales[block] = scale

    return pool, scales


def dequantize_blocks(pool, scales, block_table, length):
    """Rebuild a flat fp32 [H, L, D] by walking the block table."""
    blocks = block_table.long()
    x = pool[blocks].float() * scales[blocks][:, :, None, None]  # [n, H, BLOCK_SIZE, D]
    return x.permute(1, 0, 2, 3).reshape(H, -1, D)[:, :length]


def get_tensors():
    torch.manual_seed(0)

    for length in [1, 100, 1024, 4097, 8192]:
        folder = FIXTURES_DIR / f"len_{length}"
        folder.mkdir(parents=True, exist_ok=True)

        num_blocks = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
        num_total_blocks = num_blocks + SPARE_BLOCKS
        # scrambled, non-contiguous physical blocks
        block_table = torch.randperm(num_total_blocks)[:num_blocks].to(torch.int32)

        q = torch.randn(H, D, dtype=torch.float16)
        K = torch.randn(H, length, D, dtype=torch.float16)
        V = torch.randn(H, length, D, dtype=torch.float16)

        k_pool, k_scale = quantize_blocks(K, block_table, num_total_blocks)
        v_pool, v_scale = quantize_blocks(V, block_table, num_total_blocks)

        K_deq = dequantize_blocks(k_pool, k_scale, block_table, length)
        V_deq = dequantize_blocks(v_pool, v_scale, block_table, length)

        # round trip: every value within half a quantization step (plus rounding)
        for original, restored in ((K, K_deq), (V, V_deq)):
            error = (original.float() - restored).abs().max().item()
            assert error <= 0.05, f"L={length}: round-trip error {error}"

        expected = torch_sdpa(q, K_deq, V_deq)

        tensors = {
            "q.bin": q,
            "k_pool.bin": k_pool,
            "v_pool.bin": v_pool,
            "k_scale.bin": k_scale,
            "v_scale.bin": v_scale,
            "block_table.bin": block_table,
            "expected.bin": expected,
        }

        for filename, tensor in tensors.items():
            tensor.numpy().tofile(folder / filename)

        with open(folder / "meta.txt", "w") as f:
            f.write(f"L={length}\n")
            f.write(f"block_size={BLOCK_SIZE}\n")
            f.write(f"num_total_blocks={num_total_blocks}\n")
            for filename, tensor in tensors.items():
                f.write(f"{filename}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}\n")

        print(f"L={length}: {num_blocks} blocks used of {num_total_blocks}")


if __name__ == "__main__":
    get_tensors()