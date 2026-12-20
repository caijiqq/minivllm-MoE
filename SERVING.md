# 从 LLMEngine 到流式服务

沿用 [main.py](main.py) 的 Qwen3-0.6B 配置、权重加载、采样器和注意力。这里只接入异步服务与压测，离线入口仍然可用。

## 启动

在已安装项目依赖的 Linux 环境下，选择一张空闲 GPU。原版 ModelRunner 即使在单卡也会用 localhost:12345 初始化 NCCL，启动前请确认这个端口和 HTTP 端口都空闲。

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:?请指定空闲卡}" .venv/bin/python serve.py \
  --model /path/to/Qwen3-0.6B --max-seqs 4 --max-length 2048 --port 8001
```

本地权重目录名须为 `Qwen3-0.6B`，原版按目录名选择模型。省略 `--model` 会使用原版的 `Qwen/Qwen3-0.6B`，可能触发下载。HTTP 请求中使用的模型名是 `Qwen3-0.6B`。

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/v1/models
curl -N http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"介绍一下杭州"}],"stream":true,"max_tokens":32,"stream_options":{"include_usage":true}}'
```

支持文本 Chat Completions 的常用子集。省略 `stream` 返回一次性 JSON。沿用原采样器，温度默认 0.6，范围是 (1e-10, 2]，不支持温度 0。聊天模板计入输入长度。

## 请求如何合批

1. [serve.py](serve.py) 用引擎自己的 tokenizer 构造输入，普通和流式响应都消费同一条异步生成器。
2. [AsyncEngine](src/myvllm/engine/async_engine.py) 为每条 Sequence 分配一个输出队列。驱动循环在两步之间接收新请求和处理取消，只有一个推理线程。满批时多余请求等待补位。
3. [LLMEngine.step_sequences](src/myvllm/engine/llm_engine.py) 执行原来的 schedule → run → postprocess。在线端读每条序列的 last_token，离线 step 仍只返回完成的序列和统计信息。
4. 原版 Dense prefill 不读取缓存前缀，位置也从零开始。在线模式关闭跨请求前缀复用，避免两条请求共享整块前缀时漏算。单请求 Decode 继续使用分页 KV。退出异步引擎后恢复原设置。

`--max-length` 限制单条输入加输出的总长度，也用作单步调度的 token 预算。并发上限还受 KV 总容量约束，按每条都能生成到最长计算可接纳的请求数，实际 KV 块仍按需分配。

## 在线压测

另开客户端。第一条命令保持 4 个并发客户端，第二条按平均每秒 2 个请求的 Poisson 过程发送长短混合请求。

```bash
.venv/bin/python bench_serving.py --num-prompts 16 --max-concurrency 4 \
  --input-len 64 --output-len 16 --ignore-eos --output fixed.json
.venv/bin/python bench_serving.py --num-prompts 16 --request-rate 2 \
  --input-len 64 256 --output-len 8 32 --ignore-eos --output mixed.csv
```

- 默认连接 `http://127.0.0.1:8001`。用 `--base-url` 改地址。预热 1 次，正式统计不含预热。输出文件使用新路径，避免覆盖已有结果。
- `--input-len` 指用户消息的数字位数，准确输入 token 数取服务端 usage。多组长度按顺序循环。扩展参数 `--ignore-eos` 固定输出长度。`--seed` 只控制负载，不控制模型采样。
- TTFT 从发请求计到首次采样。ITL 是相邻采样事件间隔。TPOT 是单请求的平均间隔。E2E 计到流结束。均以毫秒汇总均值、P50、P95、P99。单 token 请求没有 ITL 和 TPOT。
- 流内每次采样附带 `token_id`，即使汉字还没拼完整也计一次。其他服务缺少逐 token 标记时，按首个非空文本块计算 TTFT，ITL 和 TPOT 留空。
- 吞吐按成功请求的 token 数除以整轮墙钟时间。JSON 保存配置、汇总和明细，CSV 保存逐请求明细。两种模式都在终端输出汇总。

## CPU 回归

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m pytest -q -p no:cacheprovider
```

测试用确定性的 CPU 输出替代 GPU 前向，执行真实的调度与块管理。服务测试覆盖 JSON、SSE 和中文增量解码。CPU 测试不验证模型输出质量或 GPU 性能。
