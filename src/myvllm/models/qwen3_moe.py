"""单序列 Qwen3-30B-A3B。参数名和官方 checkpoint 一一对应。"""
import torch
from torch import nn
from torch.nn import functional as F

from myvllm.layers.moe import FP8Linear, Qwen3MoE
from myvllm.layers.rotary_embedding import apply_rotary_pos_emb


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dim = c.head_dim
        q_size = c.num_attention_heads * self.dim
        kv_size = c.num_key_value_heads * self.dim
        self.q_proj = FP8Linear(c.hidden_size, q_size)
        self.k_proj = FP8Linear(c.hidden_size, kv_size)
        self.v_proj = FP8Linear(c.hidden_size, kv_size)
        self.o_proj = FP8Linear(q_size, c.hidden_size)
        self.q_norm = nn.RMSNorm(self.dim, eps=c.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.dim, eps=c.rms_norm_eps)

    def forward(self, x, cos, sin, cache, slots):
        n = x.size(0)
        q = self.q_norm(self.q_proj(x).view(n, -1, self.dim))
        k = self.k_norm(self.k_proj(x).view(n, -1, self.dim))
        v = self.v_proj(x).view(n, -1, self.dim)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        # slots 把逻辑位置映射到 KV 缓存的物理槽位。
        # Prefill 写整段，decode 仅写末尾 1 个 token，再读回历史 K/V。
        k_cache, v_cache = cache
        k_cache[slots[-n:]] = k
        v_cache[slots[-n:]] = v
        if n == 1:
            k, v = k_cache[slots], v_cache[slots]

        # SDPA 需要 [heads, tokens, dim]。单步 decode 可以看到全部历史。
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
            is_causal=n > 1, enable_gqa=True,
        )
        return self.o_proj(out.transpose(0, 1).reshape(n, -1))


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.mlp = Qwen3MoE(c)

    def forward(self, x, cos, sin, cache, slots):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, slots)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.model.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c.num_hidden_layers))
        self.model.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def allocate_cache(self, capacity):
        c = self.config
        shape = (c.num_hidden_layers, 2, capacity, c.num_key_value_heads, c.head_dim)
        return self.model.embed_tokens.weight.new_empty(shape)

    def forward(self, ids, slots, cache):
        x = self.model.embed_tokens(ids)
        # RoPE 用逻辑位置，和 KV 的物理地址无关。所有层共用同一份 cos/sin。
        c = self.config
        positions = torch.arange(len(slots) - len(ids), len(slots), device=x.device)
        dims = torch.arange(0, c.head_dim, 2, device=x.device)
        angles = torch.outer(positions.float(), 1 / c.rope_theta ** (dims / c.head_dim))
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        for layer, layer_cache in zip(self.model.layers, cache):
            x = layer(x, cos, sin, layer_cache, slots)
        return self.model.norm(x)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states[-1:])
