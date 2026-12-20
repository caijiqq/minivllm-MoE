# 双卡 Attention DP + EP

Qwen3-30B-A3B BF16 默认走 Attention TP + EP。加 `--attention-dp` 后，两个进程各自持有完整的 Attention、输入词嵌入与 64 个专家。两个进程共同推理一个模型，服务端口和在线压测入口不变。

## 运行

在仓库根目录使用项目的虚拟环境。先确认目标 GPU 和本机端口空闲。以下示例使用 GPU 2、3，进程组在 localhost:12345 初始化，HTTP 仅监听回环地址。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 \
NCCL_SOCKET_IFNAME=lo NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
.venv/bin/python serve.py --world-size 2 --attention-dp --moe-backend triton \
  --max-seqs 32 --max-length 8320 --host 127.0.0.1 --port 18110
```

去掉 `--attention-dp` 可复测 TP。加 `--enforce-eager` 可关闭 Decode CUDA Graph。离线入口 `main.py` 也接受这两个开关。BGL 客户端的输入和参数见 [SERVING.md](SERVING.md)，另传 `--base-url http://127.0.0.1:18110`。性能对照用固定 8192 输入、128 输出、64 条请求和 32 并发。

## 一步推理

1. [DPScheduler](src/myvllm/engine/dp_scheduler.py) 在主进程维护两套原调度器。新请求交给等待与运行请求数较少的一侧，后续留在该侧。每卡有独立页表，页号可以重复。两侧统一优先 Prefill，都取不到新输入才 Decode。
2. [ModelRunner](src/myvllm/engine/model_runner.py) 将调度结果按 rank 排好，通过原共享内存发送。每个进程从中取出本地请求。Prefill 的每卡 token 预算仍为 max_length。Decode 用两侧较大的条数选择同一图档位。较短的一侧补齐，补齐行的 KV 写入位置为 −1，Prefill 补齐形成单独一段，避免污染真实上下文。
3. [Qwen3Attention](src/myvllm/models/qwen3.py) 用完整的 Q/K/V/O 权重计算本地 token。KV Cache 每卡使用 4 个 KV 头。权重名未变，原加载器仅切分仍带 TP 标记的层。
4. [MoE](src/myvllm/layers/moe.py) 将两份等长的隐藏状态 All-Gather 到每张卡，沿用原 Top-8 路由和本地专家。两卡局部加权和经 Reduce-Scatter 求和并按 rank 归还，残差留在本卡。每层只需要这两次集合通信。
5. [ParallelLMHead](src/myvllm/layers/embedding_head.py) 继续按词表切分。各卡先提取每条请求最后的隐藏行，再集合并裁去占位行。词表分片计算后仍由 rank 0 合并 logits 和采样，结果按原调度批次写回。

## 适用范围

- 面向两卡、等长、并发足够的请求。单独请求时空闲卡仍参加所有集合通信。长短输入差异越大，补齐越多。本版按请求数分配，未实现按长度分桶、请求迁移、专家热度重排或 All-to-All。
- 启动时用双卡满长输入预热，以较小的 KV 页容量为准。页长 256，8320 需 33 页/条。32 并发至少需要 DP 每卡 528 页或 TP 每卡 1056 页。异步服务会根据实际容量限制活跃请求。原在线路径禁用前缀共享的策略保持不变。
- 测试见 [test_attention_dp.py](tests/test_attention_dp.py)。CPU 上 Gloo 运行两个进程，并用小模型对照 Transformers。真实权重下 TP 归约与完整矩阵的运算顺序不同，使用相同历史比较 logits 分布。
