import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from myvllm.utils import get_context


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
    def __init__(self, config, layer_idx=0):
        super().__init__()
        self.backend = getattr(config, "moe_backend", "torch")
        self.attention_dp = getattr(config, "attention_dp", False)
        self.prefill_overlap = getattr(config, "prefill_overlap", False)
        self.top_k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # 两个 rank 都路由全部 token，但只持有自己负责的专家。保留全局编号以匹配 HF。
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if self.world_size > 1 else 0
        count = config.num_experts // self.world_size
        self.first = rank * count
        layout = getattr(config, "expert_map", None)
        self.order = layout[layer_idx] if layout is not None else None
        # 按物理槽位选出本卡的逻辑专家，字典的键仍与 HF 权重名一致。
        order = self.order if self.order is not None else range(config.num_experts)
        local = order[self.first:self.first + count]
        self.experts = nn.ModuleDict({str(i): Expert(config) for i in local})

    def route(self, x):
        # 每行是一个 token，先对所有专家做 softmax，再选 Top-K。
        probs = self.gate(x).softmax(dim=-1, dtype=torch.float32)
        weights, ids = probs.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(x.dtype), ids

    def torch_experts(self, x, weights, ids):
        output = torch.zeros_like(x)
        for i in ids.unique().tolist():
            if str(i) not in self.experts:
                continue
            # token 是输入行号，slot 是这个专家在该行 Top-K 中的位置。
            token, slot = torch.where(ids == i)
            result = self.experts[str(i)](x[token])
            output.index_add_(0, token, result * weights[token, slot, None])
        return output

    def _local_experts(self, x):
        weights, ids = self.route(x)
        if self.backend == "triton":
            # Router 保留原编号和 Top-K 顺序，只有连续存放的 Triton 权重需要换号。
            if self.order is not None:
                ids = self.logical_to_slot[ids]
            return self.experts(x, weights, ids)
        return self.torch_experts(x, weights, ids)

    def _overlap_prefill(self, local):
        # 两卡已补齐至等长，按相同边界分块，每块内仍按 rank 排列。
        def gather(chunk):
            x = chunk.new_empty((len(chunk) * self.world_size, chunk.size(1)))
            work = dist.all_gather_into_tensor(x, chunk, async_op=True)
            return x, work

        a, b = local.contiguous().chunk(2)
        result = torch.empty_like(local, memory_format=torch.contiguous_format)
        out_a, out_b = result.chunk(2)
        x_a, ag_a = gather(a)
        x_b, ag_b = gather(b)

        # NCCL 依次执行 AG-A、AG-B、RS-A、RS-B。计算流只等当前块。
        ag_a.wait()
        y_a = self._local_experts(x_a)  # 与 AG-B 重叠
        rs_a = dist.reduce_scatter_tensor(out_a, y_a, async_op=True)

        ag_b.wait()
        y_b = self._local_experts(x_b)  # 与 RS-A 重叠
        rs_b = dist.reduce_scatter_tensor(out_b, y_b, async_op=True)
        rs_a.wait()
        rs_b.wait()
        return result

    def forward(self, x):
        if self.attention_dp:
            if self.prefill_overlap and get_context().is_prefill and len(x) >= 2:
                return self._overlap_prefill(x)
            # 每张卡只送出自己的 token。汇合后仍按原有全局编号路由。
            local = x
            x = local.new_empty((self.world_size * len(local), local.size(1)))
            dist.all_gather_into_tensor(x, local.contiguous())
        output = self._local_experts(x)
        # 即使本卡没有命中专家，也要参加求和。残差由 Decoder 在求和后加一次。
        if self.attention_dp:
            # 对两份专家部分和求和，每张卡只取回自己那段，残差仍在本地加。
            result = torch.empty_like(local)
            dist.reduce_scatter_tensor(result, output)
            return result
        if self.world_size > 1:
            dist.all_reduce(output)
        return output
