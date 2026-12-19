"""运行一个有中途到达、合批和补位的例子。使用项目的 .venv。"""
import argparse

import torch
from transformers import AutoTokenizer

from myvllm.engine.moe_batch import BatchEngine
from myvllm.sampling_parameters import SamplingParams
from myvllm.utils.loader_moe import load_moe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/qiuyuhao/models/Qwen3-30B-A3B-FP8")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load_moe(args.model)
    engine = BatchEngine(model, tokenizer, max_seqs=2)

    def submit(question, limit):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        request_id = engine.add_prompt(prompt, SamplingParams(max_tokens=limit))
        print(f"加入请求 {request_id}  {question}")

    submit("只输出从1到6的数字，用英文逗号分隔。", 16)
    step = 0
    blocks = engine.scheduler.block_manager
    while not engine.scheduler.is_finished():
        # 第一条已经执行过 prefill 和一次 decode，此时再加入两条短请求。
        if step == 2:
            submit("只回答数字：1+1等于几？", 6)
            submit("只回答数字：3+4等于几？", 6)

        finished, count, is_prefill = engine.step()
        phase = "prefill" if is_prefill else "decode"
        print(f"step {step:02d}  {phase:7}  请求 {engine.model_runner.batch_ids}  "
              f"输入 {count} token  占用 {len(blocks.used_block_ids)} 块")
        for request_id, tokens in finished:
            answer = tokenizer.decode(tokens, skip_special_tokens=True)
            print(f"完成请求 {request_id}  {answer}  {tokens}")
        step += 1

    print(f"空闲 KV 块 {len(blocks.free_block_ids)}/{len(blocks.blocks)}")
    print(f"峰值张量显存 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
