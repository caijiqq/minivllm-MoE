"""单卡、单请求，沿用 MinivLLM 的 Sequence 和 ModelRunner.run。"""
import torch
from transformers import AutoTokenizer

from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.utils import get_context
from myvllm.utils.loader_moe import load_moe


class MoERunner(ModelRunner):
    def __init__(self, model, block_size, capacity):
        self.rank = 0
        self.model = model
        self.block_size = block_size
        self.cache = model.allocate_cache(capacity)

    @staticmethod
    def sampler(logits, temperature):
        return logits.argmax(dim=-1)

    @torch.inference_mode()
    def run_model(self, ids, is_prefill):
        # 父类 prepare_prefill / prepare_decode 已经设置好 context。
        ctx = get_context()
        if is_prefill:
            slots = ctx.slot_mapping
        else:
            pos = torch.arange(ctx.context_lens[0].item(), device=ids.device)
            blocks = ctx.block_tables[0].long()
            slots = blocks[pos // self.block_size] * self.block_size + pos % self.block_size
        hidden = self.model(ids, slots, self.cache)
        return self.model.compute_logits(hidden)


class MoEEngine:
    """第一版每次调度一条序列，固定贪心解码。"""

    def __init__(self, path):
        self.block_size = 128
        self.capacity = 2048
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = load_moe(path)
        self.runner = MoERunner(model, self.block_size, self.capacity)
        self.stop_ids = {model.config.eos_token_id, model.config.bos_token_id}

    def generate(self, prompt_ids, max_tokens):
        seq = Sequence(prompt_ids, self.block_size)
        for step in range(max_tokens):
            # 只有一个请求，按需从第 0 块顺序分配，无需前缀哈希。
            seq.block_table = list(range(seq.num_blocks))
            token = self.runner.run([seq], is_prefill=(step == 0)).item()
            seq.append_token(token)
            if token in self.stop_ids:
                break
        return seq.completion_token_ids
