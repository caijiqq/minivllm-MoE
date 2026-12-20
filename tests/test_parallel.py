"""CPU 上用两个 Gloo 进程验证完整小模型，覆盖真实分片、归并和词表收集。"""
import json
import pickle
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from transformers import Qwen3MoeForCausalLM as Reference

from main import build_config
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.layers.attention import Attention
from myvllm.models.qwen3 import Qwen3MoeForCausalLM
from myvllm.utils import set_context
from myvllm.utils.loader import load_moe_weights
from test_moe import cpu_attention, tiny_config


def test_worker_receives_history_only_for_prefill():
    runner = ModelRunner.__new__(ModelRunner)
    runner.world_size, runner.rank, runner.event = 2, 0, []
    runner.shm = SimpleNamespace(buf=bytearray(4096))
    seq = Sequence([1, 2], 2)
    seq.block_table = [3, 7]
    seq.append_token(4)
    for prefill in (False, True):
        runner.write_shm("run", ([seq], prefill))
        n = int.from_bytes(runner.shm.buf[:4], "little")
        _, (other,), _ = pickle.loads(runner.shm.buf[4:4+n])
        assert other.token_ids == ([1, 2, 4] if prefill else [4])
        assert other.last_block_num_tokens == 1 and other.block_table == [3, 7]
        assert seq.token_ids == [1, 2, 4]


def run_rank(rank, path, ids, expected):
    dist.init_process_group("gloo", (path / "store").as_uri(), rank=rank, world_size=2)
    try:
        cfg = build_config(path, world_size=2)
        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(cfg["moe"], cfg["block_size"])
        load_moe_weights(model, path, "cpu")
        layer = model.model.layers[0]
        assert list(layer.mlp.experts) == [str(2 * rank), str(2 * rank + 1)]
        assert layer.self_attn.attn.num_kv_heads == 1
        Attention.forward = cpu_attention
        set_context(True, cu_seqlens_q=torch.tensor([0, len(ids)]))
        with torch.inference_mode():
            logits = model.compute_logits(model(ids))
        if rank == 0:
            torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_two_rank_logits(tmp_path, monkeypatch):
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
    ids = torch.tensor([1, 35, 63, 2, 19])
    expected = ref(ids[None], use_cache=False).logits[:, -1].detach()
    mp.spawn(run_rank, args=(tmp_path, ids, expected), nprocs=2)
