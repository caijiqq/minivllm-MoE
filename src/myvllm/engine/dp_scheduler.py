"""在 rank 0 统一调度。每个 Attention 副本各有一套队列和 KV 页。"""
from myvllm.engine.scheduler import Scheduler


class DPScheduler:
    def __init__(self, max_num_sequences, **kwargs):
        self.max_num_sequences = max_num_sequences
        self.eos = kwargs["eos"]
        limits = [(max_num_sequences + 1) // 2, max_num_sequences // 2]
        self.shards = [Scheduler(limit, **kwargs) for limit in limits]

    def is_finished(self):
        return all(s.is_finished() for s in self.shards)

    def add_sequence(self, seq):
        # 请求选定 GPU 后不再迁移，页号只在该 GPU 内有效。
        loads = [len(s.waiting) + len(s.running) for s in self.shards]
        seq.dp_rank = 0 if self.max_num_sequences == 1 else loads.index(min(loads))
        self.shards[seq.dp_rank].add_sequence(seq)

    def abort(self, seq):
        self.shards[seq.dp_rank].abort(seq)

    def schedule(self):
        # 两卡必须参加同一轮集合通信。优先各取一批 Prefill，都取不到才 Decode。
        batch = [seq for s in self.shards for seq in s.schedule(prefill_only=True)[0]]
        if batch:
            return batch, True
        return [seq for s in self.shards for seq in s.schedule()[0]], False

    def postprocess(self, seqs, token_ids):
        for seq, token in zip(seqs, token_ids):
            self.shards[seq.dp_rank].postprocess([seq], [token])
