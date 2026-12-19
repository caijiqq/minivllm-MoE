"""单卡 PyTorch 连续批处理，复用原始 LLMEngine.step 和 Scheduler。"""
from collections import deque
from math import ceil

import torch

from myvllm.engine.llm_engine import LLMEngine
from myvllm.engine.moe_runner import MoERunner
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.models.qwen3_moe_batch import Batch, batch_logits


class BatchRunner(MoERunner):
    world_size = 1  # 父类 ModelRunner.call 在单卡直接调用 run

    @torch.inference_mode()
    def run(self, seqs, is_prefill):
        self.batch_ids = [seq.seq_id for seq in seqs]
        batch = Batch(seqs, is_prefill, self.cache.device)
        logits = batch_logits(self.model, batch, self.cache)
        return logits.argmax(dim=-1)  # 每条请求各自贪心选一个 token


class BatchEngine(LLMEngine):
    def __init__(self, model, tokenizer, max_seqs=4, max_length=2048, block_size=128):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.max_length = max_length
        # 为同时在跑的请求留够空间，实际块号由原 BlockManager 按需分配。
        num_blocks = max_seqs * ceil(max_length / block_size)
        self.model_runner = BatchRunner(model, block_size, num_blocks * block_size)
        self.scheduler = Scheduler(
            max_num_sequences=max_seqs,
            max_num_batched_tokens=max_length,
            max_cached_blocks=num_blocks,
            block_size=block_size,
            eos=model.config.eos_token_id,
        )
        self.pending = deque()

    def add_prompt(self, prompt, sampling_params):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self.add_tokens(ids, sampling_params)

    def add_tokens(self, ids, sampling_params):
        if not ids or sampling_params.max_tokens < 1:
            raise ValueError("输入和输出至少各需一个 token")
        if len(ids) + sampling_params.max_tokens > self.max_length:
            raise ValueError(f"输入加输出不能超过 {self.max_length} 个 token")
        seq = Sequence(ids, self.block_size, sampling_params)
        self.pending.append(seq)
        self._admit()
        return seq.seq_id

    def _admit(self):
        # 原调度器限制单步批量，这里额外限制同时驻留的请求数。
        s = self.scheduler
        while self.pending and len(s.waiting) + len(s.running) < s.max_num_sequences:
            s.add_sequence(self.pending.popleft())

    def step(self):
        # 原有流程为 schedule -> runner.run -> postprocess（结束时释放 KV 块）。
        result = super().step()
        self._admit()  # 有请求结束就补位，不用等整批结束。
        return result
