"""复用 MinivLLM 原有的三个 Triton 算子。这里只准备地址和序列边界。"""
import torch

from myvllm.layers.attention import (
    flash_attention_prefill, paged_attention_decode, store_kvcache,
)
from myvllm.layers.rotary_embedding import apply_rotary_pos_emb


class KernelBatch:
    """先排无前缀的请求，再排需要读历史的请求。last 把结果还原为调度顺序。"""

    def __init__(self, seqs, is_prefill, device):
        self.block_size = seqs[0].block_size
        ids, positions, slots = [], [], []
        cu = [0]  # FlashAttention 的每条序列起止位置
        tables, lengths = [], []  # PagedAttention 的每个 query 一行
        last = [0] * len(seqs)

        cold, paged = [], []
        for i, seq in enumerate(seqs):
            if is_prefill and seq.num_cached_tokens == 0:
                cold.append(i)
            else:
                paged.append(i)

        for i in cold + paged:
            seq = seqs[i]
            cached = seq.num_cached_tokens if is_prefill else len(seq) - 1
            # 全命中仍需最后一行 logits。该行只读已有 KV，写地址设为 -1。
            start = min(cached, len(seq) - 1)
            ids.extend(seq.token_ids[start:])
            last[i] = len(ids) - 1

            for pos in range(start, len(seq)):
                page, offset = divmod(pos, self.block_size)
                slot = seq.block_table[page] * self.block_size + offset
                slots.append(slot if pos >= cached else -1)
                positions.append(pos)

            if is_prefill and cached == 0:
                cu.append(len(ids))
            else:
                # 前缀长 4，后缀长 2：两行共用块表，可见长度分别为 5、6。
                tables.extend([seq.block_table] * (len(seq) - start))
                lengths.extend(range(start + 1, len(seq) + 1))

        self.ids = torch.tensor(ids, device=device)
        self.positions = torch.tensor(positions, device=device)
        self.slots = torch.tensor(slots, device=device)
        self.last = torch.tensor(last, device=device)
        self.num_flash = cu[-1]
        self.cu = torch.tensor(cu, dtype=torch.int32, device=device)
        if tables:
            width = max(map(len, tables))
            padded = [row + [-1] * (width - len(row)) for row in tables]
            self.tables = torch.tensor(padded, dtype=torch.int32, device=device)
            self.lengths = torch.tensor(lengths, dtype=torch.int32, device=device)


def kernel_attention(q, k, v, cache, batch):
    heads, dim = q.shape[1:]
    kv_heads = k.size(1)
    scale = dim ** -0.5
    # 与 SDPA 共用同一种缓存布局。view 只拆分物理块维度，不复制 K/V。
    k_cache, v_cache = cache.view(2, -1, batch.block_size, kv_heads, dim)
    # 先写入整个批次，后面的请求才能读到同批新建的共享前缀。
    store_kvcache(k, v, k_cache, v_cache, batch.slots, batch.block_size)

    n = batch.num_flash
    if n:
        flash = flash_attention_prefill(
            q[:n], k[:n], v[:n], batch.cu, scale, heads, kv_heads, dim,
        )
        if n == len(q):
            return flash

    paged = paged_attention_decode(
        q[n:], k_cache, v_cache, batch.tables, batch.lengths,
        scale, heads, kv_heads, dim, batch.block_size,
    )
    return torch.cat((flash, paged)) if n else paged


def kernel_logits(model, batch, cache):
    """沿用原 MoE 模型的投影、QK Norm、RoPE、残差、专家和输出头。"""
    x = model.model.embed_tokens(batch.ids)
    c = model.config
    dims = torch.arange(0, c.head_dim, 2, device=x.device)
    angles = torch.outer(batch.positions.float(), 1 / c.rope_theta ** (dims / c.head_dim))
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

    for layer, layer_cache in zip(model.model.layers, cache):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        q = attn.q_norm(attn.q_proj(h).view(len(h), -1, attn.dim))
        k = attn.k_norm(attn.k_proj(h).view(len(h), -1, attn.dim))
        v = attn.v_proj(h).view(len(h), -1, attn.dim)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)
        out = kernel_attention(q, k, v, layer_cache, batch)
        x = x + attn.o_proj(out.flatten(1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    return model.lm_head(model.model.norm(x[batch.last]))
