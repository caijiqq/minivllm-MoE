# Qwen3 MoE 接入 MinivLLM 的注意力算子

在项目根目录使用已有的 FP8 权重和 .venv。先确认目标 GPU 空闲。默认走原 Triton 算子，第二条命令逐步对照，第三条单独运行旧的 SDPA 路径。

```bash
.venv/bin/python main_moe_kernels.py
.venv/bin/python main_moe_kernels.py --compare
.venv/bin/python main_moe_kernels.py --sdpa
.venv/bin/python -m pytest -s -q tests/test_moe_kernels.py
```

## 从一次调度步看起

1. `engine/moe_kernels.py` 继承 `BatchEngine`。原来的 Scheduler 决定这一批请求，BlockManager 分配物理块。模型、FP8 权重、专家路由、贪心采样规则不变。
2. `models/qwen3_moe_kernels.py` 的 `KernelBatch` 先放无前缀的 prefill，再放需要读历史的查询。每条请求的最后一行存在 `last`，输出 logits 前按它恢复原顺序。RoPE 用序列中的逻辑位置。
3. 每层先用 `store_kvcache` 写所有新增 KV。这样同一批中后来的请求也能看见前面刚分配的共享前缀。缓存用 view 拆出块维度。
4. `flash_attention_prefill` 用累计长度区分各个冷请求。它只接收本轮的 Q/K/V，无法从块表里补读之前的前缀。
5. Decode 和命中前缀的 prefill 共用 `paged_attention_decode`。一个 query 对应一行块表及一个可见长度，整个集合一次调用。若命中 128 个 token 后还要处理 3 个，位置为 128、129、130，可见长度为 129、130、131。整段命中只算最后一行，写地址 -1 让原算子跳过写入。

## 如何检查

示例特意把一个块设为首个 prompt 的长度，平时 KernelEngine 默认每块 128 个 token。第一条请求开始生成后，再提交续写、独立问题和完全相同的 prompt。看第二次 prefill 的命中长度、Flash/Paged 行数和请求顺序。所有请求结束后检查空闲块数。

`--compare` 共享模型，分开保存两份 KV。由 Triton 路径选 token，下一步两边继续读同一份 token 历史。打印每一步 logits 的最大与平均绝对误差、最小余弦相似度以及 top-1 一致数。数值对照会增加显存和计算开销，不能用来衡量速度。测试还用 FP32 SDPA 单独核对 BF16 注意力输出及共享块是否被改写。

沿用原 BlockManager 的生命周期，只有仍被引用的整块可以命中。最后一个引用释放后，不保留该块供将来命中。长后缀会重复块表并按查询读取历史，当前优先复用原算子，尚未为长后缀实现专用的 paged prefill。
