import json

import pytest
import torch
from safetensors.torch import save_file

from balance_experts import balanced_packing, build_map
from main import build_config
from myvllm.layers.moe import MoE
from myvllm.utils.loader import load_moe_weights
from test_moe import tiny_config


def test_balance(tmp_path):
    path = tmp_path / "cal.csv"
    path.write_text("stage,layer,e0,e1,e2,e3\nprefill,0,9,8,2,1\ndecode,0,0,0,100,0\n")
    assert build_map(path) == [[0, 3, 1, 2]]
    assert balanced_packing([9, 0, 0, 0]) == [0, 3, 1, 2]


def test_expert_map(tmp_path, monkeypatch):
    cfg = tiny_config()
    cfg.save_pretrained(tmp_path)
    path = tmp_path / "layout.json"
    path.write_text("[[0, 1, 2, 2], [0, 1, 2, 3]]")
    with pytest.raises(ValueError, match="专家布局"):
        build_config(tmp_path, expert_map=path)

    order = [2, 0, 3, 1]
    path.write_text(json.dumps([[0, 1, 2, 3], order]))
    cfg = build_config(tmp_path, world_size=2, expert_map=path)["moe"]
    ref = MoE(tiny_config())
    weights = ref.state_dict()
    save_file(weights, tmp_path / "all.safetensors")
    index = dict.fromkeys(weights, "all.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    x = torch.randn(7, cfg.hidden_size)
    w, ids = ref.route(x)
    expected = ref.torch_experts(x, w, ids)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    parts = []
    for rank in range(2):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        cfg.moe_backend = "torch"
        layer = MoE(cfg, 1)
        load_moe_weights(layer, tmp_path, "cpu")
        parts.append(layer.torch_experts(x, *layer.route(x)))

        cfg.moe_backend = "triton"
        with torch.device("meta"):
            layer = MoE(cfg, 1)
        load_moe_weights(layer, tmp_path, "cpu")
        assert layer.experts.first == 2 * rank
        torch.testing.assert_close(torch.tensor(order)[layer.logical_to_slot[ids]], ids)
        for i in range(2):
            expert = ref.experts[str(order[2 * rank + i])]
            torch.testing.assert_close(layer.experts.gate_proj[i], expert.gate_proj.weight)
    torch.testing.assert_close(sum(parts), expected)
