"""CPU 小例子，既不下载模型也不占用 GPU。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myvllm.engine.moe_runner import MoERunner
from myvllm.utils import set_context, reset_context
from myvllm.layers.moe import FP8Linear
from myvllm.models.qwen3_moe import Qwen3MoeForCausalLM
from myvllm.utils.loader_moe import load_moe


def tiny_model():
    torch.manual_seed(7)
    config = SimpleNamespace(
        hidden_size=256, moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, num_hidden_layers=2,
        vocab_size=100, rms_norm_eps=1e-6, rope_theta=1000000,
    )
    model = Qwen3MoeForCausalLM(config)
    for layer in model.modules():
        if isinstance(layer, FP8Linear):
            layer.weight.copy_(torch.randn(layer.weight.shape))
            layer.weight_scale_inv.uniform_(0.01, 0.05)
    return model.eval()


class TestMoE(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()

    def test_scale(self):
        proj = self.model.model.layers[0].self_attn.q_proj
        x = torch.randn(3, 256)
        scale = proj.weight_scale_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)
        expected = F.linear(x, proj.weight.float() * scale)
        torch.testing.assert_close(proj(x), expected)

    def test_loader(self):
        # 模拟两个分片，验证加载不会意外将 FP8 权重也转成 BF16。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = dict(vars(self.model.config), quantization_config={"weight_block_size": [128, 128]})
            (path / "config.json").write_text(json.dumps(config))
            state = self.model.state_dict()
            keys = list(state)
            mapping = {}
            for i in range(2):
                name = f"part{i}.safetensors"
                save_file({key: state[key] for key in keys[i::2]}, str(path / name))
                mapping.update(dict.fromkeys(keys[i::2], name))
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            loaded = load_moe(path, device="cpu")
        layer = loaded.model.layers[0]
        self.assertEqual(layer.mlp.gate.weight.dtype, torch.bfloat16)
        self.assertEqual(layer.self_attn.q_proj.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.self_attn.q_proj.weight_scale_inv.dtype, torch.float32)
        torch.testing.assert_close(layer.mlp.gate.weight, self.model.model.layers[0].mlp.gate.weight.bfloat16())

    def test_routing(self):
        moe = self.model.model.layers[0].mlp
        x = torch.randn(6, 256)
        # 逐 token 的写法作为对照。TopK 后再 softmax 等价于选中后重新归一化。
        values, ids = moe.gate(x).topk(2)
        weights = values.softmax(-1)
        expected = []
        for row in range(len(x)):
            y = sum(weights[row, j] * moe.experts[ids[row, j].item()](x[row])
                    for j in range(2))
            expected.append(y)
        torch.testing.assert_close(moe(x), torch.stack(expected), atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_decode(self):
        # 前四个 token 写在物理块 1，第五个写在块 0，验证跨页和 RoPE。
        tokens = torch.tensor([2, 8, 5, 7, 3])
        slots = torch.tensor([4, 5, 6, 7, 0])
        cache = self.model.allocate_cache(8)
        self.model(tokens[:4], slots[:4], cache)
        last = self.model(tokens[4:], slots, cache)
        full = self.model(tokens, torch.arange(5), self.model.allocate_cache(8))
        torch.testing.assert_close(last, full[-1:], atol=2e-5, rtol=2e-5)

        runner = MoERunner(self.model, block_size=4, capacity=8)
        set_context(True, slot_mapping=slots[:4])
        runner.run_model(tokens[:4], True)
        set_context(False, context_lens=torch.tensor([5]), block_tables=torch.tensor([[1, 0]]))
        logits = runner.run_model(tokens[4:], False)
        reset_context()
        torch.testing.assert_close(logits, self.model.compute_logits(full), atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
