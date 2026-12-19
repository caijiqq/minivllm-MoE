"""把多个请求放在同一次 Qwen3 MoE 前向里。只在注意力内部做 padding。"""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from myvllm.layers.rotary_embedding import apply_rotary_pos_emb


class Batch:
    """一个调度步的 token 和 KV 地址，所有 DecoderLayer 共用这张表。"""

    def __init__(self, seqs, is_prefill, device):
        ids, positions, slots = [], [], []
        write_rows, write_slots = [], []
        self.lengths = []

        for seq in seqs:
            # 每条请求都有自己的块表。相邻逻辑块在显存里不一定相邻。
            size = seq.block_size
            pages = torch.tensor(seq.block_table, device=device)
            pos = torch.arange(len(seq), device=device)
            physical = pages[pos // size] * size + pos % size
            slots.append(physical)

            # Decode 只算最后一个 token。Prefill 跳过已经缓存的完整前缀。
            # 整段命中也要算最后一个 query 来预测下一个 token，但不重复写共享块。
            cached = seq.num_cached_tokens if is_prefill else len(seq) - 1
            start = min(cached, len(seq) - 1)
            base = len(ids)
            ids.extend(seq.token_ids[start:])
            positions.append(pos[start:])
            self.lengths.append(len(seq) - start)
            write_rows.extend(range(base + cached - start, len(ids)))
            write_slots.append(physical[cached:])

        self.ids = torch.tensor(ids, device=device)
        self.positions = torch.cat(positions)
        self.write_rows = torch.tensor(write_rows, dtype=torch.long, device=device)
        self.write_slots = torch.cat(write_slots)
        self.last = torch.tensor(self.lengths, device=device).cumsum(0) - 1

        # 每个 query 只能读自己请求里不晚于当前位置的 key。
        # 例如从位置 4 开始续算的两个 query，分别可见前 5、6 个 key。
        q_pos = pad_sequence(positions, batch_first=True, padding_value=-1)
        kv = pad_sequence(slots, batch_first=True, padding_value=-1)
        self.valid_queries = q_pos >= 0
        self.read_slots = torch.where(kv >= 0, kv, kv[:, :1])
        key_pos = torch.arange(kv.size(1), device=device)
        visible = (key_pos <= q_pos[:, :, None]) & (kv[:, None, :] >= 0)
        self.mask = visible[:, None, :, :]  # [batch, 1, query_len, kv_len]


def attention(attn, x, cos, sin, cache, batch):
    n = len(x)
    q = attn.q_norm(attn.q_proj(x).view(n, -1, attn.dim))
    k = attn.k_norm(attn.k_proj(x).view(n, -1, attn.dim))
    v = attn.v_proj(x).view(n, -1, attn.dim)
    q = apply_rotary_pos_emb(q, cos, sin)
    k = apply_rotary_pos_emb(k, cos, sin)

    # 先写完本批次的新增 K/V，再按每条请求自己的块表读出上下文。
    k_cache, v_cache = cache
    k_cache[batch.write_slots] = k[batch.write_rows]
    v_cache[batch.write_slots] = v[batch.write_rows]
    q = pad_sequence(q.split(batch.lengths), batch_first=True)
    k = k_cache[batch.read_slots]
    v = v_cache[batch.read_slots]
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=batch.mask, enable_gqa=True,
    )
    # 去掉 padding，还原为 [本轮有效 token 总数, hidden]。
    out = out.transpose(1, 2)[batch.valid_queries]
    return attn.o_proj(out.reshape(n, -1))


def batch_logits(model, batch, cache):
    """复用单请求版的权重、RMSNorm 和 MoE。返回每条请求的下一词 logits。"""
    x = model.model.embed_tokens(batch.ids)
    c = model.config
    dims = torch.arange(0, c.head_dim, 2, device=x.device)
    angles = torch.outer(batch.positions.float(), 1 / c.rope_theta ** (dims / c.head_dim))
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

    for layer, layer_cache in zip(model.model.layers, cache):
        normed = layer.input_layernorm(x)
        x = x + attention(layer.self_attn, normed, cos, sin, layer_cache, batch)
        x = x + layer.mlp(layer.post_attention_layernorm(x))

    return model.lm_head(model.model.norm(x[batch.last]))
