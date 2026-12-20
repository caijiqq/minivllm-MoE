import torch
from torch import nn
from torch.nn import functional as F


class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, m = config.hidden_size, config.moe_intermediate_size
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(Expert(config) for _ in range(config.num_experts))

    def route(self, x):
        # 每行是一个 token，先对所有专家做 softmax，再选 Top-K。
        probs = self.gate(x).softmax(dim=-1, dtype=torch.float32)
        weights, ids = probs.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(x.dtype), ids

    def forward(self, x):
        weights, ids = self.route(x)
        output = torch.zeros_like(x)
        for i in ids.unique().tolist():
            # token 是输入行号，slot 是这个专家在该行 Top-K 中的位置。
            token, slot = torch.where(ids == i)
            result = self.experts[i](x[token])
            output.index_add_(0, token, result * weights[token, slot, None])
        return output
