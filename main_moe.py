"""在项目根目录运行 python3 main_moe.py。"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from myvllm.engine.moe_runner import MoEEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/qiuyuhao/models/Qwen3-30B-A3B-FP8")
    parser.add_argument("--prompt", default="只回答数字：1+1等于几？")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    engine = MoEEngine(args.model)
    prompt = engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    prompt_ids = engine.tokenizer.encode(prompt, add_special_tokens=False)
    if args.max_tokens < 1 or len(prompt_ids) + args.max_tokens > engine.capacity:
        parser.error("至少生成 1 个 token，输入和输出总计不超过 2048 个 token")
    ids = engine.generate(prompt_ids, args.max_tokens)
    print("生成的 token IDs：", ids)
    print("回答：", engine.tokenizer.decode(ids, skip_special_tokens=True))
    print(f"峰值张量显存 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
