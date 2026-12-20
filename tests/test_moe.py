import json

import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM as Reference

from main import build_config
from myvllm.layers.attention import Attention
from myvllm.layers.moe import MoE
from myvllm.models.qwen3 import Qwen3MoeForCausalLM, rotary_embeddings
from myvllm.utils import reset_context, set_context
from myvllm.utils.loader import load_moe_weights


def tiny_config():
    return Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, head_dim=8, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, moe_intermediate_size=16,
        num_experts=4, num_experts_per_tok=2, norm_topk_prob=True,
    )


def test_route_and_combine():
    torch.manual_seed(12)
    moe = MoE(tiny_config())
    x = torch.randn(7, 32)
    weights, ids = moe.route(x)
    scores, expected = moe.gate(x).topk(2)
    torch.testing.assert_close(ids, expected)
    torch.testing.assert_close(weights, scores.softmax(-1))
    # 每个 token 独立计算，验证按专家分组后能回到正确的行。
    rows = [sum(w * moe.experts[str(i.item())](row) for w, i in zip(ws, indices))
            for row, ws, indices in zip(x, weights, ids)]
    torch.testing.assert_close(moe(x), torch.stack(rows))


def test_positions():
    x = torch.empty(5, 32)
    config = tiny_config()
    try:
        set_context(True, cu_seqlens_q=torch.tensor([0, 2, 5], dtype=torch.int32))
        cos, sin = rotary_embeddings(x, config)
        set_context(False, context_lens=torch.tensor([2, 3]))
        last_cos, last_sin = rotary_embeddings(x[:2], config)
        torch.testing.assert_close(last_cos, cos[[1, 4]])
        torch.testing.assert_close(last_sin, sin[[1, 4]])
    finally:
        reset_context()


def cpu_attention(self, q, k, v):
    # 单条序列，CPU 上用 PyTorch 替代 Triton。
    q, k, v = (t.transpose(0, 1) for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return out.transpose(0, 1).reshape(len(out[0]), -1)


@torch.no_grad()
def test_tiny_model(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = tiny_config()
    config._attn_implementation = "eager"
    ref = Reference(config).eval()
    config.save_pretrained(tmp_path)
    weights = ref.state_dict()
    index = {name: f"part{i % 2}.safetensors" for i, name in enumerate(weights)}
    for shard in set(index.values()):
        save_file({k: v for k, v in weights.items() if index[k] == shard}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(Attention, "forward", cpu_attention)
    cfg = build_config(tmp_path)
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg["moe"], cfg["block_size"])
    load_moe_weights(model, tmp_path, "cpu")
    ids = torch.tensor([1, 5, 8, 23, 12])
    try:
        set_context(True, cu_seqlens_q=torch.tensor([0, len(ids)]))
        actual = model.compute_logits(model(ids))
        expected = ref(ids[None], use_cache=False).logits[:, -1]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    finally:
        reset_context()


def test_shared_prefix_slots(monkeypatch):
    from myvllm.engine.block_manager import BlockManager
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.engine.sequence import Sequence
    from myvllm.utils import get_context

    # 在 CPU 上执行原来的分块、前缀匹配和 slot_mapping 构造。
    config = tiny_config()
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, dtype, pin_memory: tensor(data, dtype=dtype))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    runner = ModelRunner.__new__(ModelRunner)
    runner.config, runner.block_size = {"moe": config}, 2
    blocks = BlockManager(8, 2)
    a, b = Sequence([1, 2, 3], 2), Sequence([1, 2, 4], 2)
    blocks.allocate(a)
    blocks.allocate(b)
    assert b.num_cached_tokens == 2
    try:
        ids = runner.prepare_prefill([a, b])
        assert ids.tolist() == [1, 2, 3, 1, 2, 4]
        assert get_context().cu_seqlens_q.tolist() == [0, 3, 6]
        assert get_context().slot_mapping.tolist() == [0, 1, 2, -1, -1, 4]
    finally:
        reset_context()
