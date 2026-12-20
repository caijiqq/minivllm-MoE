from types import SimpleNamespace

import torch

from myvllm.engine.model_runner import ModelRunner, graph_batch_sizes
from myvllm.utils import reset_context, set_context


def test_graph_batch_sizes():
    assert graph_batch_sizes(1) == [1]
    assert graph_batch_sizes(5) == [1, 2, 4, 5]
    assert graph_batch_sizes(32) == [1, 2, 4, 8, 16, 32]


def test_decode_reuses_buffers():
    # 用 CPU 张量模拟图回放，检查批次缩小、页表更新以及补齐行。
    runner = ModelRunner.__new__(ModelRunner)
    runner.enforce_eager = False
    runner.graph_sizes = [4, 8]
    runner.model = SimpleNamespace(compute_logits=lambda x: x)
    buf = runner.graph_vars = dict(input_ids=torch.zeros(8), outputs=torch.zeros(8),
        slot_mapping=torch.zeros(8), context_lens=torch.ones(8), block_tables=torch.zeros(8, 2))
    runner.graphs = {4: SimpleNamespace(replay=lambda: buf["outputs"].copy_(buf["input_ids"]))}
    try:
        for n in (4, 3):
            set_context(False, slot_mapping=torch.arange(n), context_lens=torch.arange(n) + 2,
                        block_tables=torch.full((n, 1), n))
            ids = torch.arange(n) + n
            assert runner.run_model(ids, False).tolist() == ids.tolist()
        assert buf["slot_mapping"][:4].tolist() == [0, 1, 2, -1]
        assert buf["context_lens"][:4].tolist() == [2, 3, 4, 1]
        assert buf["block_tables"][:3, 0].tolist() == [3, 3, 3]
    finally:
        reset_context()
