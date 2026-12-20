"""Qwen3-30B-A3B，输入是引擎拼接后的 [num_tokens]。"""
import torch
from torch import nn

from myvllm.layers.attention import Attention
from myvllm.layers.embedding_head import ParallelLMHead, VocabParallelEmbedding
from myvllm.layers.linear import ColumnParallelLinear, RowParallelLinear
from myvllm.layers.moe import MoE
from myvllm.layers.rotary_embedding import apply_rotary_pos_emb
from myvllm.utils import get_context


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def rotary_embeddings(x, config):
    # Prefill 时每条序列从 0 开始，Decode 时仅计算各自的最后一个位置。
    ctx = get_context()
    if ctx.is_prefill:
        cu = ctx.cu_seqlens_q
        starts = torch.repeat_interleave(cu[:-1], cu.diff(), output_size=len(x))
        positions = torch.arange(len(x), device=x.device) - starts
    else:
        positions = ctx.context_lens - 1

    dim = config.head_dim
    steps = torch.arange(0, dim, 2, dtype=torch.float32, device=x.device)
    inv_freq = 1.0 / (config.rope_theta ** (steps / dim))
    angles = torch.outer(positions.float(), inv_freq)
    return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


class Qwen3Attention(nn.Module):
    def __init__(self, config, block_size):
        super().__init__()
        d, h = config.hidden_size, config.head_dim
        heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = h
        # DP 复制完整 Attention，普通 Linear 由现有 loader 直接加载。
        dp = getattr(config, "attention_dp", False)
        column = nn.Linear if dp else ColumnParallelLinear
        row = nn.Linear if dp else RowParallelLinear
        self.q_proj = column(d, heads * h, bias=False)
        self.k_proj = column(d, kv_heads * h, bias=False)
        self.v_proj = column(d, kv_heads * h, bias=False)
        self.o_proj = row(heads * h, d, bias=False)
        self.q_norm = RMSNorm(h, config.rms_norm_eps)
        self.k_norm = RMSNorm(h, config.rms_norm_eps)
        tp = 1 if dp else self.q_proj.tp_size
        self.attn = Attention(heads // tp, h, num_kv_heads=kv_heads // tp, block_size=block_size)

    def forward(self, x, rope):
        shape = (len(x), -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape))
        k = self.k_norm(self.k_proj(x).view(shape))
        v = self.v_proj(x).view(shape)
        q = apply_rotary_pos_emb(q, *rope)
        k = apply_rotary_pos_emb(k, *rope)
        return self.o_proj(self.attn(q, k, v))


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config, block_size, layer_idx=0):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config, block_size)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MoE(config, layer_idx)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_layernorm(x), rope)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3MoeModel(nn.Module):
    def __init__(self, config, block_size):
        super().__init__()
        self.config = config
        embedding = nn.Embedding if getattr(config, "attention_dp", False) else VocabParallelEmbedding
        self.embed_tokens = embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Qwen3MoeDecoderLayer(config, block_size, i) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        rope = rotary_embeddings(x, self.config)
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)


class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, config, block_size):
        super().__init__()
        self.model = Qwen3MoeModel(config, block_size)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

    def forward(self, input_ids):
        return self.model(input_ids)

    def compute_logits(self, hidden_states, counts=None):
        return self.lm_head(hidden_states, counts)
