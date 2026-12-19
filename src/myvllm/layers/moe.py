"""Qwen3 MoE 的 PyTorch 参考实现。x 的形状是 [token 数, hidden_size]。"""
import torch
from torch import nn
from torch.nn import functional as F


class FP8Linear(nn.Module):
    """权重按 128×128 分块保存。计算时仅展开当前矩阵。"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale_inv", torch.empty(out_features // 128, in_features // 128))

    def forward(self, x):
        rows, cols = self.weight.shape
        blocks = self.weight.float().view(rows // 128, 128, cols // 128, 128)
        # 每块共用一个比例。例如 scale[2, 3] 对应行 256:384、列 384:512。
        weight = blocks * self.weight_scale_inv[:, None, :, None]
        return F.linear(x, weight.reshape(rows, cols).to(x.dtype))


class Expert(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = FP8Linear(hidden, intermediate)
        self.up_proj = FP8Linear(hidden, intermediate)
        self.down_proj = FP8Linear(intermediate, hidden)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            Expert(config.hidden_size, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        )

    def route(self, x):
        # 先在全部 128 个专家上打分，再让选中的 8 个权重之和为 1。
        probs = self.gate(x).softmax(dim=-1, dtype=torch.float32)
        weights, ids = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(x.dtype), ids

    def forward(self, x):
        weights, ids = self.route(x)
        output = torch.zeros_like(x)
        for expert_id in ids.unique().tolist():
            # ids[token, slot] 表示该 token 的第 slot 个选择。
            token, slot = torch.where(ids == expert_id)
            y = self.experts[expert_id](x[token])
            # 同一 token 会出现在多个专家中，所以这里要累加。
            output.index_add_(0, token, y * weights[token, slot, None])
        return output
