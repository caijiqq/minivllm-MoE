"""一个推理线程驱动原 LLMEngine，每条请求独立接收 token。"""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil

from myvllm.engine.sequence import Sequence
from myvllm.sampling_parameters import SamplingParams


class AsyncEngine:
    def __init__(self, engine):
        self.engine = engine
        scheduler = engine.scheduler
        self.shards = getattr(scheduler, "shards", [scheduler])
        self.reuse_prefix = self.shards[0].reuse_prefix
        for shard in self.shards:
            shard.reuse_prefix = False
        blocks = self.shards[0].block_manager
        self.block_size = blocks.block_size
        self.max_length = min(engine.config["max_model_length"], self.shards[0].max_num_batched_tokens,
                              len(blocks.blocks) * self.block_size)
        # 保证每条在跑的请求都能生成到上限，KV 块仍由 BlockManager 按需分配。
        slots = len(blocks.blocks) // ceil(self.max_length / self.block_size)
        self.max_seqs = min(scheduler.max_num_sequences, slots * len(self.shards))
        self.pending = deque()
        self.outputs = {}  # Sequence -> asyncio.Queue
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.task = None

    async def generate(self, ids: list[int], params: SamplingParams):
        if not ids or params.max_tokens < 1 or len(ids) + params.max_tokens > self.max_length:
            raise ValueError(f"输入和输出均不能为空，总长不能超过 {self.max_length}")
        seq = Sequence(ids, self.block_size, params)
        self.pending.append(seq)
        queue = self.outputs[seq] = asyncio.Queue()
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run())
        try:
            while True:
                item = await queue.get()
                if isinstance(item, Exception):
                    raise item
                token, finished = item
                yield token
                if finished:
                    break
        finally:
            # 客户端断开时只移除队列，由驱动循环在下一步前释放 KV。
            self.outputs.pop(seq, None)

    async def _run(self):
        loop = asyncio.get_running_loop()
        scheduler = self.engine.scheduler
        active = set()
        while self.pending or active:
            for seq in active.difference(self.outputs):
                scheduler.abort(seq)
                active.remove(seq)
            while self.pending and len(active) < self.max_seqs:
                seq = self.pending.popleft()
                if seq in self.outputs:
                    scheduler.add_sequence(seq)
                    active.add(seq)
            if not active:
                break

            try:
                batch, _ = await loop.run_in_executor(self.worker, self.engine.step_sequences)
            except Exception as error:
                for seq in active:
                    scheduler.abort(seq)
                    if seq in self.outputs:
                        self.outputs[seq].put_nowait(error)
                active.clear()
                continue
            for seq in batch:
                if seq in self.outputs:
                    self.outputs[seq].put_nowait((seq.last_token, seq.is_finished))
                if seq.is_finished:
                    active.remove(seq)

    async def close(self):
        if self.task is not None:
            await self.task
        self.worker.shutdown()
        for shard in self.shards:
            shard.reuse_prefix = self.reuse_prefix
