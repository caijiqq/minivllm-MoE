"""用不同的输入验证两个 Attention 副本，以及共享的 EP 专家。"""
import json

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from transformers import Qwen3MoeForCausalLM as Reference

from main import build_config
from myvllm.engine.dp_scheduler import DPScheduler
from myvllm.engine.sequence import Sequence
from myvllm.layers.attention import Attention
from myvllm.models.qwen3 import Qwen3MoeForCausalLM
from myvllm.utils import set_context
from myvllm.utils.loader import load_moe_weights
from test_moe import cpu_attention, tiny_config


def test_dp_pages_and_abort():
    scheduler = DPScheduler(4, max_num_batched_tokens=8, max_cached_blocks=8, block_size=4, eos=0)
    a, b, c = [Sequence([i] * 5, 4) for i in (1, 2, 3)]
    for seq in (a, b, c):
        scheduler.add_sequence(seq)
    assert scheduler.schedule() == ([a, b], True)
    assert a.dp_rank != b.dp_rank and a.block_table == b.block_table
    scheduler.postprocess([a, b], [4, 5])
    assert scheduler.schedule() == ([c], True)
    scheduler.postprocess([c], [6])
    scheduler.abort(b)
    assert scheduler.schedule() == ([a, c], False)
    scheduler.postprocess([a, c], [0, 0])
    assert scheduler.is_finished()
    assert all(not s.block_manager.used_block_ids for s in scheduler.shards)


def test_offline_batch_limit():
    for limit in (1, 3):
        scheduler = DPScheduler(limit, max_num_batched_tokens=16, max_cached_blocks=8,
                                block_size=4, eos=0)
        for i in range(6):
            scheduler.add_sequence(Sequence([i + 1], 4))
        while not scheduler.is_finished():
            batch, _ = scheduler.schedule()
            assert 0 < len(batch) <= limit
            scheduler.postprocess(batch, [0] * len(batch))


def run_dp(rank, path, ids, expected):
    dist.init_process_group("gloo", (path / "store").as_uri(), rank=rank, world_size=2)
    try:
        cfg = build_config(path, world_size=2, attention_dp=True)
        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(cfg["moe"], 256)
        load_moe_weights(model, path, "cpu")
        Attention.forward = cpu_attention
        set_context(True, cu_seqlens_q=torch.tensor([0, ids.size(1)]))
        with torch.inference_mode():
            hidden = model(ids[rank])
            for counts in ([1, 1], [0, 1], [1, 0]):
                logits = model.compute_logits(hidden, counts)
                if rank == 0:
                    torch.testing.assert_close(logits, expected[torch.tensor(counts).bool()],
                                               atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_dp_logits(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.manual_seed(42)
    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    ref = Reference(cfg).eval()
    cfg.save_pretrained(tmp_path)
    weights = ref.state_dict()
    save_file(weights, tmp_path / "model.safetensors")
    index = {name: "model.safetensors" for name in weights}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    ids = torch.tensor([[1, 35, 63, 2, 19], [23, 2, 5, 12, 21]])
    expected = ref(ids, use_cache=False).logits[:, -1].detach()
    mp.spawn(run_dp, args=(tmp_path, ids, expected), nprocs=2)
