"""沿用 BatchEngine 的调度、KV 分配和请求补位，替换计算每步 logits 的路径。"""
import torch
import torch.nn.functional as F

from myvllm.engine.moe_batch import BatchEngine, BatchRunner
from myvllm.models.qwen3_moe_batch import Batch, batch_logits
from myvllm.models.qwen3_moe_kernels import KernelBatch, kernel_logits


class KernelRunner(BatchRunner):
    def __init__(self, runner, compare):
        self.model = runner.model
        self.cache = runner.cache
        self.block_size = runner.block_size
        self.rank = runner.rank
        # 两个后端共享模型权重，但各自维护 KV，避免互相覆盖错误。
        self.reference_cache = torch.empty_like(self.cache) if compare else None

    @torch.inference_mode()
    def run(self, seqs, is_prefill):
        self.batch_ids = [seq.seq_id for seq in seqs]
        batch = KernelBatch(seqs, is_prefill, self.cache.device)
        logits = kernel_logits(self.model, batch, self.cache)

        if self.reference_cache is not None:
            if is_prefill:
                print("各请求命中的前缀长度", [s.num_cached_tokens for s in seqs])
            ref_batch = Batch(seqs, is_prefill, self.cache.device)
            ref = batch_logits(self.model, ref_batch, self.reference_cache)
            diff = (logits.float() - ref.float()).abs()
            cosine = F.cosine_similarity(logits.float(), ref.float()).min().item()
            same = (logits.argmax(-1) == ref.argmax(-1)).sum().item()
            print(f"Flash 行数={batch.num_flash}  Paged 行数={len(batch.ids) - batch.num_flash}  "
                  f"max_abs={diff.max().item():.5f}  mean_abs={diff.mean().item():.5f}  "
                  f"min_cos={cosine:.7f}  top1={same}/{len(seqs)}")

        # 只用 Triton 路径选 token。下一步两边仍然收到同一段历史。
        return logits.argmax(dim=-1)


class KernelEngine(BatchEngine):
    def __init__(self, model, tokenizer, *, compare=False, **kwargs):
        super().__init__(model, tokenizer, **kwargs)
        self.model_runner = KernelRunner(self.model_runner, compare)
