"""只把本卡专家需要的 token 搬到连续行，返回 Grouped GEMM 和 Combine 的索引。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _count(Ids, Counts, first, n, E: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    expert = tl.load(Ids + i, mask=i < n, other=-1).to(tl.int32) - first
    tl.atomic_add(Counts + expert, 1, mask=(expert >= 0) & (expert < E), sem="relaxed")


@triton.jit
def _layout(Counts, Offsets, Cursor, TileEnds, Owners, E: tl.constexpr,
            BLOCK_E: tl.constexpr, BM: tl.constexpr, MAX_TILES: tl.constexpr):
    # 每个专家独立计算前面专家共占多少行、多少个 GEMM 行块。
    e = tl.program_id(0)
    i = tl.arange(0, BLOCK_E)
    counts = tl.load(Counts + i, mask=i < e, other=0)
    start = tl.sum(counts, 0)
    tile = tl.sum(tl.cdiv(counts, BM), 0)
    size = tl.load(Counts + e)
    blocks = tl.cdiv(size, BM)

    tl.store(Offsets + e, start)
    tl.store(Cursor + e, start)
    if e == E - 1:
        tl.store(Offsets + E, start + size)
    tl.store(TileEnds + e, tile + blocks)
    j = tl.arange(0, MAX_TILES)
    tl.store(Owners + tile + j, e, mask=j < blocks)


@triton.jit
def _dispatch(X, Ids, Cursor, Rows, Inverse, first, E: tl.constexpr,
              K: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr):
    # 一个程序负责一个 (token, slot)。同一专家内的行顺序不影响 Combine。
    i = tl.program_id(0)
    expert = tl.load(Ids + i).to(tl.int32) - first
    if (expert < 0) | (expert >= E):
        tl.store(Inverse + i, -1)
        return
    row = tl.atomic_add(Cursor + expert, 1, sem="relaxed")
    tl.store(Inverse + i, row)
    col = tl.arange(0, BLOCK_D)
    x = tl.load(X + (i // K) * D + col, mask=col < D, other=0.)
    tl.store(Rows + row * D + col, x, mask=col < D)


def fused_dispatch(x, ids, first, count):
    n, k, d = ids.numel(), ids.size(1), x.size(1)
    bm = 16 if x.size(0) <= 128 else 64
    # 按最坏情况预留空间，不从 GPU 读回实际行数，图回放时可改变路由。
    counts = ids.new_zeros((count,), dtype=torch.int32)
    offsets = counts.new_empty((count + 1,))
    cursor = torch.empty_like(counts)
    tile_ends = torch.empty_like(counts)
    capacity = triton.cdiv(n, bm) + count
    owners = counts.new_full((capacity,), count)
    rows = x.new_empty((n, d))
    inverse = counts.new_empty((n,))

    _count[(triton.cdiv(n, 256),)](ids, counts, first, n, count)
    _layout[(count,)](counts, offsets, cursor, tile_ends, owners, count,
                      triton.next_power_of_2(count), bm, triton.next_power_of_2(triton.cdiv(n, bm)))
    _dispatch[(n,)](x, ids, cursor, rows, inverse, first, count, k, d, triton.next_power_of_2(d))
    return rows, inverse, (offsets, tile_ends, owners, bm)
