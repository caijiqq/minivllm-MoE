"""只加载 Qwen3-30B-A3B 第 0 层和词嵌入，比较真实 Prefill / Decode 与 HF eager。"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from transformers import AutoTokenizer, DynamicCache
from transformers.models.qwen3_moe import modeling_qwen3_moe as hf

from main import DEFAULT_MODEL, build_config
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.models.qwen3 import Qwen3MoeDecoderLayer, rotary_embeddings
from myvllm.utils.loader import load_moe_weights


def error(actual, expected):
    a, b = actual.float().flatten(), expected.float().flatten()
    diff = a - b
    return dict(max_abs=diff.abs().max().item(), rel_l2=(diff.norm() / b.norm()).item(),
                cosine=torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def load_layer(path, config, block_size):
    prefix = "model.layers.0."
    config._attn_implementation = "eager"
    with torch.device("meta"):
        layer = Qwen3MoeDecoderLayer(config, block_size)
        ref = hf.Qwen3MoeDecoderLayer(config, layer_idx=0)
    load_moe_weights(layer, path, "cuda", prefix)
    # 参考侧按 Transformers 自己的参数名逐个读，避免误用待测加载器。
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index["model.embed_tokens.weight"]
    with safe_open(path / shard, framework="pt", device="cpu") as f:
        embed = f.get_tensor("model.embed_tokens.weight").cuda()
        state = {k: f.get_tensor(prefix + k).cuda() for k in ref.state_dict()}
    ref.load_state_dict(state, assign=True)
    assert embed.dtype == torch.bfloat16 and all(p.dtype == embed.dtype for p in layer.parameters())
    return layer.eval(), ref.eval(), embed


@torch.inference_mode()
def compare_layer(path, output):
    rank, size = dist.get_rank(), dist.get_world_size()
    cfg = build_config(path, world_size=size)
    c, block = cfg["moe"], cfg["block_size"]
    layer, ref, embed = load_layer(path, c, block)
    rope = hf.Qwen3MoeRotaryEmbedding(c, device="cuda")
    # 仅借用原有批处理和页表逻辑，不初始化完整模型。
    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size, runner.config = block, cfg
    attn = layer.self_attn.attn
    shape = (64, block, attn.num_kv_heads, c.head_dim)
    assert len(layer.mlp.experts) == c.num_experts // size
    attn.k_cache, attn.v_cache = embed.new_empty(shape), embed.new_empty(shape)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    text = "请解释混合专家模型的路由过程。 How does a paged KV cache work? " + str(list(range(80)))
    tokens = tokenizer.encode(text) * 16

    seen = {}
    def capture(name):
        def hook(module, args, result):
            seen[name] = (result[0] if isinstance(result, tuple) else result).reshape(-1, c.hidden_size)
        return hook

    ref.self_attn.register_forward_hook(capture("ref_attn"))
    layer.self_attn.register_forward_hook(capture("attn"))
    ref.post_attention_layernorm.register_forward_hook(capture("ref_input"))
    layer.post_attention_layernorm.register_forward_hook(capture("input"))
    ref.mlp.register_forward_hook(capture("ref_moe"))
    layer.mlp.register_forward_hook(capture("moe"))

    def capture_kv(module, args):
        seen["k"], seen["v"] = args[1:]

    attn.register_forward_pre_hook(capture_kv)

    def compare(seqs, cache, decode):
        batch = len(seqs)
        ids = runner.prepare_decode(seqs) if decode else runner.prepare_prefill(seqs)
        x = embed[ids]
        length = len(seqs[0])
        pos = torch.arange(length - len(x) // batch, length, device="cuda")[None]
        mask = None if decode else x.new_full((1, 1, length, length), -torch.inf).triu(1)
        expected = ref(x.view(batch, -1, c.hidden_size), position_embeddings=rope(x, pos),
                       attention_mask=mask, past_key_values=cache).reshape_as(x)
        angles = rotary_embeddings(x, c)
        actual = layer(x, angles)
        if size > 1:
            peer = actual.clone()
            dist.broadcast(peer, src=0)
            assert torch.equal(actual, peer)
        result = dict(world_size=size, stage="decode" if decode else "prefill", batch=batch, length=length,
                      layer=error(actual, expected), attention=error(seen["attn"], seen["ref_attn"]),
                      moe=error(seen["moe"], seen["ref_moe"]))
        # 把物理页还原为逻辑序列，逐项核对整个缓存。
        pages = torch.tensor([s.block_table for s in seqs], device="cuda")
        for key, buf, target in zip(("k", "v"), (attn.k_cache, attn.v_cache), cache[0]):
            values = buf[pages].flatten(1, 2)[:, :length]
            # 先验证刚写入的物理页，再独立对照 HF 的完整历史。
            written = values[:, -(len(x) // batch):].reshape_as(seen[key])
            assert torch.equal(written, seen[key])
            # HF 保存全部 KV 头，本卡只保存其中连续的一段。
            local = target.chunk(size, dim=1)[rank]
            result[key] = error(values, local.transpose(1, 2))

        result["cache_write_exact"] = True
        if size > 1:
            # 汇报两张卡中较大的 KV 误差。
            for key in ("k", "v"):
                stats = result[key]
                worst = torch.tensor([stats["max_abs"], stats["rel_l2"], -stats["cosine"]], device="cuda")
                dist.all_reduce(worst, op=dist.ReduceOp.MAX)
                stats["max_abs"], stats["rel_l2"], neg_cos = worst.tolist()
                stats["cosine"] = -neg_cos

        logits = ref.mlp.gate(seen["ref_input"])
        probs, top = logits.float().softmax(-1).topk(c.num_experts_per_tok)
        weights = (probs / probs.sum(-1, keepdim=True)).to(x.dtype)
        _, chosen = layer.mlp.route(seen["input"])
        result["topk_set_match"] = (chosen.sort().values == top.sort().values).all(-1).float().mean().item()
        # 固定 MoE 输入，排除 Attention 舍入导致的 Top-K 变化。
        w, ids = layer.mlp.route(seen["ref_input"])
        result["same_input_router_exact"] = torch.equal(top, ids) and torch.equal(weights, w)
        result["same_input_moe"] = error(layer.mlp(seen["ref_input"]), seen["ref_moe"])

        if not decode and batch == 1:
            # 控制实验只替换注意力内核，保留本项目的 Q/K/V、RoPE 和整层其余部分。
            def eager(q, k, v):
                args = [t.transpose(0, 1)[None] for t in (q, k, v)]
                y, _ = hf.eager_attention_forward(ref.self_attn, *args, mask, c.head_dim ** -0.5)
                return y.reshape(len(q), -1)

            with patch.object(attn, "forward", eager):
                result["same_kernel_layer"] = error(layer(x, angles), expected)
        if rank == 0:
            print(json.dumps(result), flush=True)
        return result

    rows = []
    for n in (128, 512, 1024, 2048):
        seq = Sequence(tokens[:n], block)
        seq.block_table = list(reversed(range(seq.num_blocks)))
        rows.append(compare([seq], DynamicCache(), False))
    for b in (1, 2, 4, 8, 16, 32):
        cache = DynamicCache()
        seqs = [Sequence(tokens[i:i + block], block) for i in range(b)]
        for i, seq in enumerate(seqs):
            seq.block_table = [63 - i]
        rows.append(compare(seqs, cache, False))
        for i, seq in enumerate(seqs):
            seq.append_token(tokens[i + block])
            seq.block_table.append(i)
        rows.append(compare(seqs, cache, True))

    if output and rank == 0:
        with output.open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)
    # BF16 分片求和改变加法顺序，同一输入下仍要求路由及权重逐项一致。
    moe_tol = 1e-3 if size == 1 else 0.01
    for r in rows:
        assert r["same_input_router_exact"] and r["same_input_moe"]["rel_l2"] < moe_tol
        assert r["k"]["rel_l2"] < 1e-3 and r["v"]["rel_l2"] < 1e-3
        assert r["layer"]["cosine"] > 0.999 and r["layer"]["rel_l2"] < 0.03
        if "same_kernel_layer" in r:
            assert r["same_kernel_layer"]["rel_l2"] < (1e-3 if size == 1 else 0.02)


def worker(rank, args):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.world_size == 1:
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
    else:
        dist.init_process_group("nccl", "tcp://localhost:12345", rank=rank, world_size=2)
    try:
        compare_layer(args.model, args.output)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world-size", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.world_size == 1:
        worker(0, args)
    else:
        mp.spawn(worker, args=(args,), nprocs=2)
