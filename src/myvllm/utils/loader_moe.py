"""用 meta 构建空壳，逐个分片读入 FP8，避免在显存中创建完整 BF16 副本。"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from myvllm.models.qwen3_moe import Qwen3MoeForCausalLM


def load_moe(path, device="cuda:0"):
    path = Path(path)
    config = SimpleNamespace(**json.loads((path / "config.json").read_text()))
    assert config.quantization_config["weight_block_size"] == [128, 128]
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(config)

    index = json.loads((path / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    state = {}
    for name in shards:
        print("加载", name, flush=True)
        for key, tensor in load_file(str(path / name), device=device).items():
            # 未量化的 embedding、router、norm 和 lm_head 对齐到 BF16。
            # 不要对整个模型调用 .bfloat16()，否则 FP8 权重也会全部展开。
            if tensor.dtype == torch.float32 and not key.endswith("weight_scale_inv"):
                tensor = tensor.bfloat16()
            state[key] = tensor

    # assign=True 直接挂载张量，不再复制一套权重。缺键或多键时 PyTorch 会报错。
    model.load_state_dict(state, assign=True)
    return model.eval()
