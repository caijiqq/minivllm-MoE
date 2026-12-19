# 跟着三个请求理解 Continuous Batching

先读 `main_moe_batch.py`，再跟一次 `engine/moe_batch.py` 的 step，最后看 `models/qwen3_moe_batch.py`。原来的 `main_moe.py` 仍保留作单请求对照。

## 观察一次补位

默认示例只给两个请求留位置。A 先做一次 prefill 和一次 decode，B、C 随后到达。只要 A 还没结束，就会看到下面的调度过程。

| 步骤 | 本次模型输入 | 谁继续等待 |
|---|---|---|
| A 预填充 | A 的提示词 | 无 |
| A 解码 | A 的上一个输出 | 无 |
| B 预填充 | B 的提示词 | A 暂停一轮，C 等位置 |
| A、B 解码 | 各一个 token，合成一次前向 | C |
| B 结束后，C 预填充 | C 的提示词 | A 暂停一轮 |
| A、C 解码 | 各一个 token，合成一次前向 | 无 |

可以在任意两次 `step()` 之间调用 `add_prompt()`。返回的请求 ID 用来匹配完成结果。短请求先返回，长请求保留自己的 KV。沿用原调度器的 prefill 优先策略，一步只做一种阶段。暂未实现同一步混合 prefill 与 decode。

## 哪些逻辑来自原引擎？

- BatchEngine 的 pending 只安放超出驻留上限的请求。旧 Scheduler 的 max_num_sequences 只限制一轮能选几个请求。默认按每条最长 2048 token 预留足够的总容量，由 BlockManager 按需分配物理块。
- 原有 LLMEngine.step 调用 Scheduler.schedule、模型和 Scheduler.postprocess。原有 BlockManager 负责分配、追加、前缀引用计数和释放。单卡直接调用 ModelRunner.call，不需要 NCCL。
- 沿用原 FP8 加载器、按需反量化和 PyTorch 专家循环。固定贪心解码，沿用 Scheduler 对 EOS 和长度的判断。使用 `add_prompt` 时传入已套好聊天模板的文本，已有 token ID 可以直接用 `add_tokens`。

## 为什么不会串台？

设 A、B 在本轮分别有 3 个和 2 个待算 token，且没有缓存前缀。

- 展平后得到 [A0,A1,A2,B0,B1]。RoPE 位置是 [0,1,2,0,1]。投影和 MoE 一次处理这 5 行。
- 注意力临时补齐到相同长度，用独立的 batch 维区分两个请求。遮罩限制每个 query 只能看到本序列的历史。输出立即去掉 padding。
- 最后取第 2 和第 4 行算 logits。下一轮解码只有两行输入，但每行都能按自己的块表访问整个历史。
- 若 A 首块是物理块 2，第二块是 0，块长 4，逻辑位置 4 对应物理槽 0。位置编码仍然用 4。
- 共享前缀只读不重复写。整段命中时仍计算最后一个 query，拿到下一词预测。原块管理器只共享仍在使用的块。

## 怎样验证？

在项目根目录执行 CPU 对照测试，无需加载 30B 权重。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_moe.py tests/test_moe_batch.py
```

仅在已经确认 GPU 空闲且允许使用时运行真实 FP8 示例。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:?先指定空闲卡}" HF_HUB_OFFLINE=1 .venv/bin/python -B main_moe_batch.py
```

观察日志中 decode 的请求 ID 如何变化，以及最后空闲块是否全部归还。这里使用 PyTorch SDPA 和显式 gather，读 KV 会产生临时张量。示例验证正确性，未针对长上下文或吞吐量调优。
