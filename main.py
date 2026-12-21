import argparse
import json
import sys
from pathlib import Path

from transformers import AutoConfig

sys.path.insert(0, str(Path(__file__).parent / "src"))

from myvllm.engine.llm_engine import LLMEngine
from myvllm.sampling_parameters import SamplingParams

DEFAULT_MODEL = "/data/qiuyuhao/models/Qwen3-30B-A3B"


def build_config(path, max_seqs=4, max_length=2048, world_size=1, moe_backend="torch", enforce_eager=False, attention_dp=False, expert_map=None,
                 prefill_overlap=False):
    model = AutoConfig.from_pretrained(path, local_files_only=True)
    if model.model_type != "qwen3_moe":
        raise ValueError("请指定 Qwen3-30B-A3B BF16 权重目录")
    if attention_dp and world_size != 2:
        raise ValueError("--attention-dp 需要 --world-size 2")
    if expert_map is not None:
        order = json.loads(Path(expert_map).read_text())
        ids = list(range(model.num_experts))
        if len(order) != model.num_hidden_layers or any(sorted(row) != ids for row in order):
            raise ValueError("专家布局每层必须是完整的专家编号排列")
        model.expert_map = order
    if prefill_overlap and (not attention_dp or moe_backend != "triton"):
        raise ValueError("--prefill-overlap 需要 --attention-dp 和 --moe-backend triton")
    model.prefill_overlap = prefill_overlap
    model.attention_dp = attention_dp
    model.moe_backend = moe_backend
    return dict(
        model_name_or_path=str(path), moe=model, eos=model.eos_token_id,
        num_layers=model.num_hidden_layers, num_kv_heads=model.num_key_value_heads,
        head_dim=model.head_dim, block_size=256, world_size=world_size,
        # 逐专家循环会把路由结果读回 CPU，只对 Triton 后端启用图。
        enforce_eager=enforce_eager or moe_backend == "torch",
        gpu_memory_utilization=0.9, max_num_sequences=max_seqs,
        max_model_length=max_length, max_num_batch_tokens=max_length,
        max_num_batched_tokens=max_length,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--world-size", type=int, choices=[1, 2], default=1)
    parser.add_argument("--attention-dp", action="store_true", help="双卡按请求分配 Attention，MoE 用 AG/RS")
    parser.add_argument("--prefill-overlap", action="store_true", help="双卡 Attention DP 下分两块重叠 MoE 通信和计算")
    parser.add_argument("--expert-map", help="静态专家布局 JSON，默认按编号连续分片")
    parser.add_argument("--moe-backend", choices=["torch", "triton"], default="torch")
    parser.add_argument("--enforce-eager", action="store_true", help="关闭 Decode CUDA Graph")
    args = parser.parse_args()
    config = build_config(args.model, world_size=args.world_size, moe_backend=args.moe_backend,
                          enforce_eager=args.enforce_eager, attention_dp=args.attention_dp,
                          expert_map=args.expert_map, prefill_overlap=args.prefill_overlap)
    llm = LLMEngine(config)
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "介绍一下杭州。"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    params = SamplingParams(temperature=0.6, max_tokens=256, max_model_length=2048)
    print(llm.generate([prompt], params)["text"][0])


if __name__ == "__main__":
    main()
