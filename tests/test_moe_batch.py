"""小模型在 CPU 上跑真实调度器，并和原单请求实现逐项对照。"""
from types import SimpleNamespace

import torch
from test_moe import tiny_model

from myvllm.engine.moe_batch import BatchEngine
from myvllm.engine.sequence import Sequence
from myvllm.models.qwen3_moe_batch import Batch, batch_logits
from myvllm.sampling_parameters import SamplingParams


def engine_for_test():
    model = tiny_model()
    model.config.eos_token_id = 99
    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: [int(t) for t in text.split()],
        decode=lambda ids: " ".join(map(str, ids)),
    )
    return BatchEngine(model, tokenizer, max_seqs=2, max_length=16, block_size=4)


def limit(n):
    return SamplingParams(max_tokens=n, ignore_eos=True)


@torch.inference_mode()
def reference(model, ids, n):
    # 每次完整重算单条请求，独立于批量前向和增量 KV。
    tokens = list(ids)
    for _ in range(n):
        x = model(torch.tensor(tokens), torch.arange(len(tokens)), model.allocate_cache(len(tokens)))
        tokens.append(model.compute_logits(x).argmax().item())
    return tokens[len(ids):]


@torch.inference_mode()
def test_variable_lengths_and_noncontiguous_pages():
    engine = engine_for_test()
    model = engine.model_runner.model
    a, b = Sequence([1, 2, 3, 4], 4), Sequence([8, 9], 4)
    a.block_table, b.block_table = [2], [0]
    cache = model.allocate_cache(12)
    for prefill in (True, False):
        if not prefill:
            a.append_token(6)
            a.block_table.append(1)
            b.append_token(7)
        batch = Batch([a, b], prefill, "cpu")
        actual = batch_logits(model, batch, cache)
        for i, seq in enumerate([a, b]):
            full = model(torch.tensor(seq.token_ids), torch.arange(len(seq)), model.allocate_cache(len(seq)))
            expected = model.compute_logits(full)[0]
            torch.testing.assert_close(actual[i], expected, atol=2e-5, rtol=2e-5)


def test_arrival_decode_and_refill():
    engine = engine_for_test()
    model = engine.model_runner.model
    s = engine.scheduler
    a = engine.add_tokens([2, 3, 4], limit(6))
    engine.step()  # prefill A
    engine.step()  # decode A
    b = engine.add_tokens([7, 8], limit(2))
    c = engine.add_tokens([1, 3, 5, 7], limit(2))
    trace, answers = [], {}
    while not s.is_finished():
        done, _, prefill = engine.step()
        trace.append((prefill, engine.model_runner.batch_ids))
        answers.update(done)

    assert trace == [(True, [b]), (False, [a, b]), (True, [c]),
                     (False, [a, c]), (False, [a]), (False, [a])]
    assert answers[a] == reference(model, [2, 3, 4], 6)
    assert answers[b] == reference(model, [7, 8], 2)
    assert answers[c] == reference(model, [1, 3, 5, 7], 2)
    assert not engine.pending
    assert not s.block_manager.used_block_ids
    assert len(s.block_manager.free_block_ids) == len(s.block_manager.blocks)


def test_shared_prefix_and_release():
    engine = engine_for_test()
    model = engine.model_runner.model
    s = engine.scheduler
    prefix = [10, 20, 30, 40]
    a = engine.add_tokens(prefix, limit(4))
    engine.step()
    page = s.running[0].block_table[0]
    b = engine.add_tokens(prefix, limit(1))  # 整个 prompt 命中
    done, _, _ = engine.step()
    assert dict(done)[b] == reference(model, prefix, 1)
    assert s.block_manager.blocks[page].ref_count == 1
    c = engine.add_tokens(prefix + [12, 13], limit(2))  # 仅前四个 token 命中
    engine.step()
    assert s.running[-1].num_cached_tokens == 4
    assert s.block_manager.blocks[page].ref_count == 2
    answers = {}
    while not s.is_finished():
        answers.update(engine.step()[0])
    assert answers[c] == reference(model, prefix + [12, 13], 2)
    assert answers[a] == reference(model, prefix, 4)
    assert not s.block_manager.used_block_ids


def test_generate_order_and_eos():
    engine = engine_for_test()
    model = engine.model_runner.model
    prompts = ["2 4 6", "1 3 5 7 9"]
    expected = [reference(model, engine.tokenizer.encode(p), 2) for p in prompts]
    assert engine.generate(prompts, limit(2))["token_ids"] == expected
    engine.scheduler.eos = expected[0][0]
    result = engine.generate(prompts[:1], SamplingParams(max_tokens=5))
    assert result["token_ids"] == [expected[0][:1]]
    assert not engine.scheduler.block_manager.used_block_ids
