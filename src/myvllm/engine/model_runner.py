import math
import torch
import pickle
from copy import copy
import torch.distributed as dist
from pathlib import Path
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from myvllm.models.qwen3 import Qwen3MoeForCausalLM
from myvllm.utils.loader import load_moe_weights, load_weights_from_checkpoint
from myvllm.models.llama import LlamaForCausalLM
from myvllm.layers.sampler import SamplerLayer
from myvllm.engine.sequence import Sequence
from myvllm.utils import *


def graph_batch_sizes(limit):
    # 小批次按 2 的幂分档，之后每 16 条一档，同时覆盖非整档的上限。
    sizes = [1, 2, 4, 8] + list(range(16, limit, 16))
    return [n for n in sizes if n < limit] + [limit]


class ModelRunner:
    def __init__(self, config: dict, rank: int, event: Event | list[Event]):
        self.config = config
        self.event = event

        # set distributed config
        self.block_size = config['block_size']
        self.world_size = config['world_size']
        self.enforce_eager = config.get('enforce_eager', False)

        self.attention_dp = getattr(config.get('moe'), 'attention_dp', False)
        self.rank = rank
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl', "tcp://localhost:12345", world_size=config['world_size'], rank=rank)

        # set model
        path_str = self.config['model_name_or_path']
        model_name = Path(path_str).name
        if 'moe' in config:
            # TP 改变矩阵形状，避免 GEMM 分段归约时提前舍入到 BF16。
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            with torch.device("meta"):
                self.model = Qwen3MoeForCausalLM(config['moe'], self.block_size)
            load_moe_weights(self.model, path_str, f"cuda:{rank}")
        elif model_name == 'Llama-3.2-1B-Instruct':
            self.model = LlamaForCausalLM(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                head_dim=config['head_dim'],
                num_qo_heads=config['num_qo_heads'],
                num_kv_heads=config['num_kv_heads'],
                has_attn_bias=config['has_attn_bias'],
                rms_norm_epsilon=config['rms_norm_epsilon'],
                rope_base=config['rope_base'],
                max_position_embeddings=config['max_position_embeddings'],
                intermediate_size=config['intermediate_size'],
                ffn_bias=config['ffn_bias'],
                num_layers=config['num_layers'],
                block_size=self.block_size,
                tie_word_embeddings=config['tie_word_embeddings'],
            ).cuda(rank)
            load_weights_from_checkpoint(self.model, path_str)
        else:
            raise ValueError(f"Unsupported model: {path_str}")

        self.sampler = SamplerLayer()

        # Store default dtype before it's needed in allocate_kv_cache
        self.default_dtype = next(self.model.parameters()).dtype

        # Debug flag for first decode step
        self._first_decode = False

        # warm up model so that we know peak memory usage
        self.warmup_model()
        # allocate kv cache
        self.allocate_kv_cache()
        # capture cuda graph for decoding
        if not self.enforce_eager:
            self.capture_cudagraph()

        if 'moe' not in config:
            torch.set_default_device(f'cuda:{rank}')

        if self.world_size > 1:
            # 主进程创建共享内存，其他进程等创建完成后再打开。
            name = config["shm_name"]
            if self.rank == 0:
                self.shm = SharedMemory(name=name, create=True, size=2**20)
            dist.barrier()
            if self.rank != 0:
                self.shm = SharedMemory(name=name)

    # only use read when rank != 0
    def read_shm(self):
        assert self.world_size > 1 and self.rank != 0, "read_shm can only be called when world_size > 1 and rank != 0"
        self.event.wait()
        n = int.from_bytes(self.shm.buf[:4], 'little') # read length
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    # only use write when rank == 0
    def write_shm(self, method_name: str, args: tuple):
        assert self.world_size > 1 and self.rank == 0, "write_shm can only be called when world_size > 1 and rank == 0"
        if method_name == "run":
            seqs, is_prefill = args
            if not is_prefill:
                # Decode 只需 last_token 和页表，重新 Prefill 时仍须发送完整历史。
                seqs = [copy(seq) for seq in seqs]
                for seq in seqs:
                    seq.token_ids = [seq.last_token]
                args = (seqs, is_prefill)
        data = pickle.dumps((method_name, *args))
        n = len(data)
        self.shm.buf[:4] = n.to_bytes(4, 'little')
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    # close shared memory, destroy process group, delete graphs
    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            if self.rank == 0:
                self.shm.unlink()
        torch.cuda.synchronize()
        if not self.enforce_eager:
            del self.graphs
            del self.graph_vars
        # Check if process group exists before destroying
        if dist.is_initialized():
            dist.destroy_process_group()
    
    # wait to read method and args from shared memory
    # execute the method with args
    # write results back to shared memory
    def loop(self):
        assert self.world_size > 1 and self.rank != 0, "loop can only be called when world_size > 1 and rank != 0"
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args) # Unpack args when calling
            if method_name == 'exit':
                break

    # will be called by both rank == 0 and rank != 0
    # given method name and args from shared memory
    # execute the method and return results
    def call(self, method_name: str, *args: dict):
        if self.world_size > 1 and self.rank == 0: # will be called in main engine
            self.write_shm(method_name, args)
        method = getattr(self, method_name, None)
        if method:
            return method(*args)
        raise ValueError(f"Unknown method: {method_name}")

    # cleanup memory
    # compute max number of sequence based on max token and max model length
    # run empty sequence to warm up the model
    # clear memory
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_tokens = self.config['max_num_batch_tokens']
        max_model_length = self.config['max_model_length']
        batch_size = max_tokens // max_model_length
        seqs = [Sequence(token_ids=[0]*max_model_length, block_size=self.config['block_size']) for _ in range(batch_size)]
        if self.attention_dp:
            # 预热覆盖每张卡都送满一批时的 MoE 临时显存。
            seqs = [copy(seqs[0]) for _ in range(self.world_size)]
            for rank, seq in enumerate(seqs):
                seq.dp_rank = rank
        self.run(seqs, is_prefill=True)
        torch.cuda.empty_cache()

    # allocate kv cache memory blocks for model
    def allocate_kv_cache(self):
        # find all available memory
        free_mem, total_mem = torch.cuda.mem_get_info()
        total_free_mem = free_mem * self.config['gpu_memory_utilization']
        peak_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.peak']
        current_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.current']
        # reserve some room for peak memory usage during model execution
        available_mem = total_free_mem - (peak_mem_usage - current_mem_usage)
        
        # find parameters to compute kv cache size
        num_layers = self.config['num_layers']
        tp = 1 if self.attention_dp else self.world_size
        num_kv_heads = self.config['num_kv_heads'] // tp
        head_dim = self.config['head_dim'] if 'head_dim' in self.config else self.config['hidden_size'] // self.config['num_heads']

        # check whether the current free memory can hold at least one block
        # compute the actual byte required of each block
        block_bytes = self.block_size * 2 * num_layers * num_kv_heads * head_dim * self.default_dtype.itemsize
        num_available_kv_blocks = int(available_mem // block_bytes)
        assert num_available_kv_blocks >= 1, f'Not enough memory to hold at least one block of KV cache on rank {self.rank}'
        
        # Synchronize max_cached_blocks across all ranks.
        # Each rank independently computed num_available_kv_blocks from its own
        # free GPU memory. Ranks may differ slightly: rank-0 carries extra overhead
        # (NCCL buffers, process-group state) so it often has less free memory than
        # workers. Without sync, the scheduler (which runs only on rank-0) would use
        # rank-0's local value and could allocate more blocks than some rank can hold,
        # causing an OOM on that rank during KV cache writes.
        if self.world_size > 1:
            print(f"[Rank {self.rank}] Local max_cached_blocks: {num_available_kv_blocks}")
            per_rank_max_blocks_tensor = torch.tensor(
                num_available_kv_blocks,
                dtype=torch.long,
                device=f'cuda:{self.rank}'
            )
            # all_reduce with MIN: every rank learns the most conservative limit,
            # i.e. the block count that even the most memory-constrained rank can serve.
            # This single agreed-upon value is then stored in config so the Scheduler
            # (initialized afterwards on rank-0) never allocates more blocks than any
            # rank can physically hold.
            dist.all_reduce(per_rank_max_blocks_tensor, op=dist.ReduceOp.MIN)
            self.config['max_cached_blocks'] = per_rank_max_blocks_tensor.item()
        else:
            # Single GPU: no cross-rank sync needed; use the local value directly.
            self.config['max_cached_blocks'] = num_available_kv_blocks
        if self.rank == 0:
            print(f"[Rank 0] Global max_cached_blocks (min): {self.config['max_cached_blocks']}")

        # allocate max possible kv cache for the model, instead for each sequence
        # this is the key for paged attention: one giant KV cache pool, divided into blocks
        # IMPORTANT: Use zeros() instead of empty() to avoid garbage values
        allocated_kv_cache = torch.zeros(2, self.config['num_layers'], self.config['max_cached_blocks'], self.block_size, num_kv_heads, head_dim, dtype=self.default_dtype, device=f'cuda:{self.rank}')
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, 'k_cache') and hasattr(module, 'v_cache'):
                module.k_cache = allocated_kv_cache[0, layer_id]
                module.v_cache = allocated_kv_cache[1, layer_id]
                layer_id += 1

    # given seqs
    # prepare the data needed for a prefill forward pass
    # taking prefix cache into consideration: 
    # input_ids, positions, cu_seqlens_q/k, slot_mapping (where to write new KV values), block_tables (where to read KV values)
    # cu_seqlens_q = [0, 3, 5, 9]
    #               │  │  │  │
    #               │  │  │  └─ end of seq3 (position 9)
    #               │  │  └──── end of seq2 (position 5)
    #               │  └─────── end of seq1 (position 3)
    #               └────────── start (position 0)
    def prepare_prefill(self, seqs: list[Sequence], pad=0) -> torch.Tensor:
        # length: sum of all input_ids after prefix cache
        input_ids = []
        # length: sum of all input_ids after prefix cache
        slot_mappings = []
        # length: num_seqs
        seqlens_q = []
        # length: num_seqs
        seqlens_k = []
        # length: num_seqs + 1
        cu_seqlens_q = [0]
        # length: num_seqs + 1
        cu_seqlens_k = [0]
        # block_tables: num_seqs x num_blocks (padded)
        block_tables = []
        for seq in seqs:
            token_ids = seq.token_ids
            num_cached_tokens = seq.num_cached_tokens
            if num_cached_tokens and 'moe' in self.config:
                # Prefill 算子只读本批的 K/V。重算前缀，但不覆盖共享的物理页。
                slot_mappings.extend([-1] * num_cached_tokens)
                num_cached_tokens = 0
            input_ids.extend(token_ids[num_cached_tokens:])
            seqlens_q.append(len(token_ids) - num_cached_tokens)
            seqlens_k.append(len(token_ids))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlens_q[-1])
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlens_k[-1])
            if seq.block_table:
                for i, block_id in enumerate(seq.block_table[seq.num_cached_blocks:]):
                    if seq.num_cached_blocks + i != seq.num_blocks - 1:
                        slot_mappings.extend(list(range(block_id * self.block_size, (block_id+1) * self.block_size)))
                    else:
                        slot_mappings.extend(list(range(block_id * self.block_size, block_id * self.block_size + seq.last_block_num_tokens)))
        if pad:
            # 独立的占位序列不影响其他请求的注意力，也不写入 KV。
            input_ids.extend([0] * pad)
            slot_mappings.extend([-1] * pad)
            seqlens_q.append(pad)
            seqlens_k.append(pad)
            cu_seqlens_q.append(cu_seqlens_q[-1] + pad)
            cu_seqlens_k.append(cu_seqlens_k[-1] + pad)
        if cu_seqlens_q[-1] < cu_seqlens_k[-1]:
            # pad block_tables
            all_block_tables = [seq.block_table for seq in seqs]
            max_num_blocks = max(len(bt) for bt in all_block_tables)
            for i, seq in enumerate(seqs):
                block_table = seq.block_table + [-1]*(max_num_blocks - len(seq.block_table))
                block_tables.append(block_table)
        input_ids = torch.tensor(input_ids, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        slot_mapping_tensor = torch.tensor(slot_mappings, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)

        set_context(
            is_prefill=True,
            cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            cu_seqlens_k=torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            max_seqlen_q=max(seqlens_q),
            max_seqlen_k=max(seqlens_k),
            slot_mapping=slot_mapping_tensor,
            context_lens=None,
            block_tables=torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True) if block_tables else None,
        )
        return input_ids


    # prepare input data for decoding
    def prepare_decode(self, seqs: list[Sequence], pad=0) -> torch.Tensor:
        input_ids = []
        context_lens = []   
        slot_mappings = []  
        block_tables = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            context_lens.append(len(seq))
            slot_mappings.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        width = max((len(seq.block_table) for seq in seqs), default=1)
        for seq in seqs:
            block_tables.append(seq.block_table + [-1] * (width - len(seq.block_table)))
        input_ids.extend([0] * pad)
        context_lens.extend([1] * pad)
        slot_mappings.extend([-1] * pad)
        block_tables.extend([[0] * width] * pad)
        input_ids = torch.tensor(input_ids, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        set_context(
            is_prefill=False,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seqlen_q=0,
            max_seqlen_k=0,
            slot_mapping=torch.tensor(slot_mappings, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            context_lens=torch.tensor(context_lens, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            block_tables=torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True) if block_tables else None,
        )
        return input_ids    

    # prepare the temperature
    def prepare_sample(self, seqs: list[Sequence]) -> None:
        return torch.tensor([seq.temperature for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, is_prefill: bool, counts=None) -> torch.Tensor:
        bs = len(input_ids)
        if is_prefill or self.enforce_eager or bs > self.graph_sizes[-1]:
            hidden = self.model(input_ids)
        else:
            # 捕获时从大到小共享内存，回放时选能容纳当前批次的最小图。
            size = next(n for n in self.graph_sizes if n >= bs)
            ctx = get_context()
            buf = self.graph_vars
            buf["input_ids"][:bs].copy_(input_ids)
            buf["slot_mapping"][:bs].copy_(ctx.slot_mapping)
            buf["context_lens"][:bs].copy_(ctx.context_lens)
            buf["block_tables"][:bs, :ctx.block_tables.size(1)].copy_(ctx.block_tables)

            # 补齐行不写 KV。长度为 1，避免 PagedAttention 对空序列做归一化。
            buf["slot_mapping"][bs:size].fill_(-1)
            buf["context_lens"][bs:size].fill_(1)
            self.graphs[size].replay()
            hidden = buf["outputs"][:bs]

        # LM Head 和采样只处理真实请求。
        if counts is not None:
            return self.model.compute_logits(hidden, counts)
        return self.model.compute_logits(hidden)

    # prepare prefill
    # prepare sample
    # run model
    # sample logits
    # reset context
    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        local, counts, pad = seqs, None, 0
        if self.attention_dp:
            # 共享内存里已有整个调度批次，两个进程都能直接算出相同的通信长度和图档位。
            batches = [[s for s in seqs if s.dp_rank == r] for r in range(self.world_size)]
            local = batches[self.rank]
            counts = [len(batch) for batch in batches]
            sizes = [sum(map(len, batch)) for batch in batches] if is_prefill else counts
            pad = max(sizes) - sizes[self.rank]
        prepare = self.prepare_prefill if is_prefill else self.prepare_decode
        logits = self.run_model(prepare(local, pad), is_prefill, counts)
        # only sample when rank == 0
        token_ids = None
        if self.rank == 0:
            token_ids = self.sampler(logits, self.prepare_sample(seqs))
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        limit = min(self.config["max_num_sequences"], 512)
        if self.attention_dp:
            limit = (limit + 1) // 2
        self.graph_sizes = graph_batch_sizes(limit)
        pages = math.ceil(self.config["max_model_length"] / self.block_size)
        device = f"cuda:{self.rank}"
        width = self.model.lm_head.weight.size(1)

        # 图记录的是地址。每次 Decode 只改内容，RoPE 位置由 context_lens 推出。
        ids = torch.zeros(limit, dtype=torch.long, device=device)
        slots = torch.full_like(ids, -1)
        lengths = torch.ones_like(ids)
        tables = torch.zeros(limit, pages, dtype=torch.int32, device=device)
        outputs = torch.empty(limit, width, dtype=self.default_dtype, device=device)
        self.graph_vars = dict(input_ids=ids, slot_mapping=slots, context_lens=lengths,
                               block_tables=tables, outputs=outputs)
        self.graphs = {}
        pool = None
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for n in reversed(self.graph_sizes):
            set_context(False, slot_mapping=slots[:n], context_lens=lengths[:n],
                        block_tables=tables[:n])
            # 两个 rank 按相同顺序预热并捕获，图中包含逐层集合通信。
            with torch.cuda.stream(stream):
                self.model(ids[:n])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                outputs[:n].copy_(self.model(ids[:n]))
            if pool is None:
                pool = graph.pool()
            self.graphs[n] = graph
        reset_context()
        print(f"[Rank {self.rank}] Decode CUDA Graph batches: {self.graph_sizes}")
