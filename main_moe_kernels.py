"""单卡 FP8，演示连续批处理、部分命中和整段命中。"""
import argparse

import torch
from transformers import AutoTokenizer

from myvllm.engine.moe_batch import BatchEngine
from myvllm.engine.moe_kernels import KernelEngine
from myvllm.sampling_parameters import SamplingParams
from myvllm.utils.loader_moe import load_moe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/qiuyuhao/models/Qwen3-30B-A3B-FP8")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sdpa", action="store_true", help="仅运行原 SDPA 版本")
    mode.add_argument("--compare", action="store_true", help="用相同历史对比每一步的 logits")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def prompt(question):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )

    first = prompt("只输出从1到6的数字，用英文逗号分隔。")
    # 为了用短输入演示整块命中，特意让第一个 prompt 恰好占满一块。
    options = dict(max_seqs=4, max_length=256, block_size=len(first))
    model = load_moe(args.model)
    if args.sdpa:
        engine = BatchEngine(model, tokenizer, **options)
    else:
        engine = KernelEngine(model, tokenizer, compare=args.compare, **options)

    def submit(ids, limit, label):
        req = engine.add_tokens(list(ids), SamplingParams(max_tokens=limit))
        print(f"请求 {req}  {label}  输入 {len(ids)} token")

    submit(first, 16, "从 1 数到 6")
    print(f"每块 {engine.block_size} token")
    step = 0
    blocks = engine.scheduler.block_manager
    while not engine.scheduler.is_finished():
        if step == 2:  # 首条请求已经过一次 prefill 和一次 decode
            submit(first + tokenizer.encode("1,2,", add_special_tokens=False), 12, "接着 1,2, 续写")
            submit(prompt("只回答数字：3+4等于几？"), 6, "独立问题")
            submit(first, 1, "相同 prompt 的首个输出")

        finished, _, is_prefill = engine.step()
        phase = "prefill" if is_prefill else "decode"
        print(f"step {step:02d}  {phase:7}  请求 {engine.model_runner.batch_ids}  "
              f"占用 {len(blocks.used_block_ids)} 块")
        for req, tokens in finished:
            answer = tokenizer.decode(tokens, skip_special_tokens=True)
            print(f"完成请求 {req}  {answer}  {tokens}")
        step += 1

    print(f"空闲 KV 块 {len(blocks.free_block_ids)}/{len(blocks.blocks)}")
    print(f"峰值张量显存 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
