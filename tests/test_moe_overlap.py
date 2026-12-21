import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from unittest.mock import patch

from myvllm.layers.moe import MoE
from myvllm.utils import reset_context, set_context
from test_moe import tiny_config


def compare(rank, path):
    dist.init_process_group("gloo", path.as_uri(), rank=rank, world_size=2)
    try:
        torch.manual_seed(42)
        config = tiny_config()
        config.attention_dp = True
        config.expert_map = [[2, 0, 3, 1]]
        moe = MoE(config)
        with torch.no_grad(), patch.object(moe, "_overlap_prefill", wraps=moe._overlap_prefill) as split:
            for prefill, n in [(True, 6), (True, 5), (True, 1), (False, 6)]:
                set_context(prefill)
                x = torch.randn(n, config.hidden_size) + rank
                if rank and n == 5:
                    x[-2:] = 0  # 模拟短请求的占位行
                moe.prefill_overlap = False
                expected = moe(x)
                moe.prefill_overlap = True
                torch.testing.assert_close(moe(x), expected)
            assert split.call_count == 2
    finally:
        reset_context()
        dist.destroy_process_group()


def test_prefill_overlap(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    mp.spawn(compare, args=(tmp_path / "store",), nprocs=2)
