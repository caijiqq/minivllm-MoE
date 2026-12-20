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
