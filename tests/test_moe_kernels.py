"""检查地址、因果边界和原始 Triton 算子的实际输出。"""
import pytest
import torch
import torch.nn.functional as F

from myvllm.engine.sequence import Sequence
from myvllm.models.qwen3_moe_kernels import KernelBatch, kernel_attention


def sequence(length, size, pages, cached=0):
    seq = Sequence(list(range(length)), size)
    seq.block_table = pages
    seq.num_cached_tokens = cached
    return seq


def test_mixed_order_and_read_only_hit():
    partial = sequence(6, 4, [2, 0], 4)
    cold = sequence(3, 4, [1])
    full = sequence(4, 4, [2], 4)
    batch = KernelBatch([partial, cold, full], True, "cpu")
    assert batch.cu.tolist() == [0, 3]
    assert batch.positions.tolist() == [0, 1, 2, 4, 5, 3]
    assert batch.slots.tolist() == [4, 5, 6, 0, 1, -1]
    assert batch.tables.tolist() == [[2, 0], [2, 0], [2, -1]]
    assert batch.lengths.tolist() == [5, 6, 4]
    assert batch.last.tolist() == [4, 2, 5]


def test_decode_uses_logical_positions():
    a = sequence(9, 4, [1, 3, 0], 4)
    b = sequence(6, 4, [1, 2], 4)
    batch = KernelBatch([a, b], False, "cpu")
    assert batch.num_flash == 0
    assert batch.positions.tolist() == [8, 5]
    assert batch.slots.tolist() == [0, 9]
    assert batch.lengths.tolist() == [9, 6]
    assert batch.last.tolist() == [0, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 才能运行原始 Triton 算子")
@torch.inference_mode()
def test_attention_matches_sdpa():
    torch.manual_seed(42)
    # 两条不同长度的冷请求，以及共享同一个 128 token 前缀的两条请求。
    a = sequence(65, 128, [3])
    b = sequence(7, 128, [1])
    c = sequence(131, 128, [2, 0], 128)
    d = sequence(128, 128, [2], 128)
    batch = KernelBatch([c, a, d, b], True, "cuda")
    assert batch.cu.tolist() == [0, 65, 72]
    assert batch.last.tolist() == [74, 64, 75, 71]

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = rand(76, 32, 128), rand(76, 4, 128), rand(76, 4, 128)
    cache = rand(2, 512, 4, 128)
    expected_cache = cache.clone()
    actual = kernel_attention(q, k, v, cache, batch)

    # 手工按物理地址写入，最后一个只读 query 不能修改共享的第 2 块。
    slots = list(range(384, 449)) + list(range(128, 135)) + [0, 1, 2]
    expected_cache[:, slots] = torch.stack([k[:-1], v[:-1]])
    torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)

    def reference(queries, history, causal=False):
        keys, values = expected_cache[:, history]
        out = F.scaled_dot_product_attention(
            queries.transpose(0, 1).float(), keys.transpose(0, 1).float(),
            values.transpose(0, 1).float(), is_causal=causal, enable_gqa=True,
        )
        return out.transpose(0, 1)

    prefix = list(range(256, 384))
    flash = torch.cat([reference(q[:65], slots[:65], True),
                       reference(q[65:72], slots[65:72], True)])
    # 后缀的每个 query 都只看得到截至自身的 KV，最后一行只能看已有前缀。
    paged = torch.cat([reference(q[72+i:73+i], prefix + list(range(i+1)))
                       for i in range(3)] + [reference(q[-1:], prefix)])
    for name, out, ref in [("Flash", actual[:72], flash), ("Paged", actual[72:], paged)]:
        print(name, "max_abs", (out.float() - ref).abs().max().item())
        torch.testing.assert_close(out.float(), ref, atol=0.016, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.inference_mode()
def test_same_batch_prefix_and_next_decode():
    # A 创建前缀，B 在同一轮共享前缀并续写。随后 B 的 decode 跨入新块。
    a = sequence(16, 16, [2])
    b = sequence(32, 16, [2, 0], 16)
    cache = torch.zeros(2, 48, 4, 128, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(7)
    q = torch.randn(33, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(33, 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    prefill = KernelBatch([a, b], True, "cuda")
    out = kernel_attention(q[:32], k[:32], v[:32], cache, prefill)
    b.append_token(32)
    b.block_table.append(1)
    decode = KernelBatch([b], False, "cuda")
    last = kernel_attention(q[32:], k[32:], v[32:], cache, decode)
    ref = F.scaled_dot_product_attention(
        q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float(),
        is_causal=True, enable_gqa=True,
    ).transpose(0, 1)
    torch.testing.assert_close(torch.cat([out, last]).float(), ref, atol=0.016, rtol=0.02)
