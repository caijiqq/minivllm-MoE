"""用确定性的 CPU 输出代替 GPU 前向，调度、采样后处理和 KV 回收走原代码。"""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.async_engine import AsyncEngine
from myvllm.engine.llm_engine import LLMEngine
from myvllm.engine.scheduler import Scheduler
from myvllm.sampling_parameters import SamplingParams


class Runner:
    def __init__(self):
        self.batches = []

    def call(self, method, seqs, prefill):
        assert method == "run"
        self.batches.append((prefill, [s.seq_id for s in seqs]))
        if prefill:
            assert all(s.num_cached_tokens == 0 for s in seqs)
        return torch.tensor([s.last_token + 1 for s in seqs])


def make_engine():
    engine = LLMEngine.__new__(LLMEngine)
    engine.config = dict(block_size=4, max_model_length=16)
    engine.scheduler = Scheduler(2, 16, 8, 4, eos=99)
    engine.model_runner = Runner()
    return engine


async def collect(stream):
    return [token async for token in stream]


def test_dynamic_batch_and_refill():
    engine = make_engine()

    async def run():
        driver = AsyncEngine(engine)
        first = driver.generate([1, 2, 3, 4], SamplingParams(max_tokens=8))
        assert await anext(first) == 5
        results = await asyncio.gather(
            collect(first),
            collect(driver.generate([1, 2, 3, 4], SamplingParams(max_tokens=2))),
            collect(driver.generate([10], SamplingParams(max_tokens=1))),
        )
        await driver.close()
        assert results == [list(range(6, 13)), [5, 6], [11]]
        assert engine.scheduler.reuse_prefix
        assert any(not prefill and len(ids) == 2 for prefill, ids in engine.model_runner.batches)
        assert engine.scheduler.is_finished()
        assert not engine.scheduler.block_manager.used_block_ids

    asyncio.run(run())


def test_cancel_and_eos():
    engine = make_engine()

    async def run():
        driver = AsyncEngine(engine)
        first = driver.generate([1], SamplingParams(max_tokens=15))
        await anext(first)
        await first.aclose()
        await driver.task
        assert len(engine.model_runner.batches) < 15
        assert len(engine.scheduler.block_manager.free_block_ids) == 8
        assert await collect(driver.generate([98], SamplingParams(max_tokens=3))) == [99]
        params = SamplingParams(max_tokens=2, ignore_eos=True)
        assert await collect(driver.generate([98], params)) == [99, 100]
        await driver.close()

    asyncio.run(run())


def test_worker_error_releases_blocks():
    engine = make_engine()

    def fail(*args):
        raise RuntimeError("forward failed")

    async def run():
        driver = AsyncEngine(engine)
        engine.model_runner.call = fail
        with pytest.raises(RuntimeError, match="forward failed"):
            await collect(driver.generate([1], SamplingParams(max_tokens=2)))
        await driver.close()
        assert engine.scheduler.is_finished()
        assert not engine.scheduler.block_manager.used_block_ids

    asyncio.run(run())


def test_offline_interface():
    engine = make_engine()
    engine.tokenizer = SimpleNamespace(encode=lambda text: [int(text)], decode=str)
    result = engine.generate(["1", "10"], SamplingParams(max_tokens=2))
    assert result["token_ids"] == [[2, 3], [11, 12]]
    assert engine.step() == ([], 0, False)
