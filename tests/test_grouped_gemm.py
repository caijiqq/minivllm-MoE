from types import SimpleNamespace

import pytest
import torch

from myvllm.layers.moe import MoE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.parametrize("tokens", [1, 32, 137])
@torch.inference_mode()
def test_grouped_experts(tokens):
    from myvllm.layers.grouped_gemm import GroupedExperts

    torch.manual_seed(7)
    cfg = SimpleNamespace(hidden_size=80, moe_intermediate_size=48, num_experts=6,
                          num_experts_per_tok=2, norm_topk_prob=True)
    moe = MoE(cfg).cuda().bfloat16()
    x = torch.randn(tokens, 80, device="cuda", dtype=torch.bfloat16)
    # 模拟 rank 1 持有编号 3、4、5 的专家，覆盖空组、尾块和跨卡路由。
    for i in range(3):
        del moe.experts[str(i)]
    grouped = GroupedExperts(moe.experts)
    weights = torch.full((tokens, 2), 0.5, device=x.device, dtype=x.dtype)
    ids = torch.zeros(tokens, 2, device=x.device, dtype=torch.long)
    ids[:, 1] = 1
    assert torch.count_nonzero(grouped(x, weights, ids)) == 0
    ids[:, 0] = 3
    ids[::3, 1] = 5
    expected = moe.torch_experts(x, weights, ids)
    torch.testing.assert_close(grouped(x, weights, ids), expected, atol=0.005, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@torch.inference_mode()
def test_fused_combine_graph():
    from myvllm.layers.grouped_gemm import fused_combine

    # 同一张图先后回放不同路由，覆盖空分片、部分命中和隐藏维度尾块。
    torch.manual_seed(42)
    weights = torch.randn(32, 8, device="cuda").softmax(-1).bfloat16()
    rows = torch.randn(256, 300, device="cuda", dtype=torch.bfloat16)
    inverse = torch.arange(256, device="cuda", dtype=torch.int32)
    fused_combine(rows, weights, inverse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_combine(rows, weights, inverse)
    for start, end in [(0, 256), (0, 0), (97, 256), (0, 97)]:
        order = torch.randperm(256, device="cuda")
        inverse.fill_(-1)
        inverse[order[start:end]] = torch.arange(start, end, device="cuda", dtype=torch.int32)
        graph.replay()
        restored = torch.zeros_like(rows)
        restored[order[start:end]] = rows[start:end]
        ref = (restored.view(32, 8, -1).float() * weights[..., None]).sum(1)
        torch.testing.assert_close(out, ref.bfloat16(), atol=1e-5, rtol=0.008)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.parametrize("tokens", [32, 137])
@torch.inference_mode()
def test_dispatch_graph(tokens):
    from myvllm.layers.dispatch import fused_dispatch

    x = torch.randn(tokens, 80, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(tokens, 2, device="cuda", dtype=torch.long)
    fused_dispatch(x, ids, 3, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows, inverse, (offsets, ends, owners, bm) = fused_dispatch(x, ids, 3, 3)

    # 同一张图在集中路由、全空和混合路由间切换，检查游标和尾块重置。
    for pair in [(3, 5), (0, 1), (1, 4)]:
        ids[:] = torch.tensor(pair, device="cuda")
        if pair == (1, 4):
            ids[::3, 0] = 5
        graph.replay()
        flat = ids.flatten()
        local = flat >= 3
        idx = inverse.long()
        assert (idx[~local] == -1).all()
        selected = idx[local]
        assert selected.sort().values.tolist() == list(range(len(selected)))
        assert torch.equal(rows[selected], x.repeat_interleave(2, 0)[local])
        sizes = torch.bincount(flat, minlength=6)[3:]
        assert offsets.tolist() == [0] + sizes.cumsum(0).tolist()
        blocks = (sizes + bm - 1) // bm
        assert ends.tolist() == blocks.cumsum(0).tolist()
        expected = torch.arange(3, device="cuda").repeat_interleave(blocks)
        assert torch.equal(owners[:len(expected)], expected)
        assert (owners[len(expected):] == 3).all()
        assert torch.equal(torch.bucketize(selected, offsets[1:], right=True), flat[local] - 3)
