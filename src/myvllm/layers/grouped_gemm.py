"""BF16 Grouped GEMM：每个专家只乘自己的一段连续行。"""
import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def _grouped_gemm(X, W, Y, Offsets, TileEnds, Owners,
                  E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    expert = tl.load(Owners + tile)
    if expert >= E:
        return  # 固定网格中未使用的行块

    # 将全局行块号换算成当前专家的起始行。
    first_tile = tl.load(TileEnds + expert - 1, mask=expert > 0, other=0)
    start = tl.load(Offsets + expert) + (tile - first_tile) * BM
    end = tl.load(Offsets + expert + 1)
    m = start + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :],
                    mask=(m[:, None] < end) & (k[None, :] < K), other=0.)
        w = tl.load(W + (expert * N + n[:, None]) * K + k[None, :],
                    mask=(n[:, None] < N) & (k[None, :] < K), other=0.)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc,
             mask=(m[:, None] < end) & (n[None, :] < N))


def grouped_gemm(x, weight, offsets, tile_ends, owners, bm):
    # W 为 [本地专家数, 输出维度, 输入维度]。其他 rank 的行保持为零。
    e, n, k = weight.shape
    y = x.new_zeros((x.size(0), n))
    grid = (owners.numel(), triton.cdiv(n, 128))
    _grouped_gemm[grid](x, weight, y, offsets, tile_ends, owners, e, n, k, bm, 128, 64)
    return y


class GroupedExperts(nn.Module):
    def __init__(self, experts):
        super().__init__()
        # 权重加载后按全局专家编号打包一次，沿用原检查点的参数名。
        self.first = int(next(iter(experts)))
        for name in ("gate_proj", "up_proj", "down_proj"):
            tensors = [getattr(expert, name).weight.detach() for expert in experts.values()]
            self.register_buffer(name, torch.stack(tensors))

    def forward(self, x, weights, ids):
        # 排序前的扁平下标是 token * top_k + slot。
        expert, order = ids.flatten().sort()
        token = order // ids.size(1)
        count = self.gate_proj.size(0)
        boundaries = torch.arange(self.first, self.first + count + 1, device=x.device)
        offsets = torch.searchsorted(expert, boundaries, out_int32=True)

        # 每个专家单独向上取整。预留每个专家最多一个尾块，避免读回 GPU 上的块数。
        bm = 16 if x.size(0) <= 128 else 64
        tiles = (offsets.diff() + bm - 1) // bm
        tile_ends = tiles.cumsum(0, dtype=torch.int32)
        capacity = triton.cdiv(ids.numel(), bm) + count
        tile = torch.arange(capacity, device=x.device, dtype=torch.int32)
        owners = torch.searchsorted(tile_ends, tile, right=True, out_int32=True)
        layout = (offsets, tile_ends, owners, bm)

        rows = x.index_select(0, token)
        gate = grouped_gemm(rows, self.gate_proj, *layout)
        up = grouped_gemm(rows, self.up_proj, *layout)
        del rows
        hidden = F.silu(gate) * up
        del gate, up
        result = grouped_gemm(hidden, self.down_proj, *layout)
        result.mul_(weights.flatten()[order, None])
        return torch.zeros_like(x).index_add_(0, token, result)
