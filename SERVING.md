# 从 LLMEngine 到流式服务

这个分支使用 Qwen3-30B-A3B 的原始 BF16 检查点，沿用离线引擎的调度、采样和注意力。当前 MoE 按专家循环计算，只支持单卡 eager 模式。全模型权重约 56.9 GiB，另需 KV 缓存和计算空间。48 GiB 卡请运行下面的单层验证。

## 在单卡上验证第 0 层

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:?请指定空闲卡}" .venv/bin/python check_layer.py \
  --model /path/to/Qwen3-30B-A3B --output layer.json
```

输出文件需使用新路径。对照脚本用 Transformers 4.57.3 的 eager 实现作参考，只读首个分片中的词嵌入和第 0 层。Prefill 使用原有 FlashAttention，Decode 在 256 个已有 token 后写入不连续的新页，并核对完整 KV。比较的是给定相同输入的单层输出，不涉及生成质量。

- `layer.rel_l2` 是完整层输出差的 L2 范数除以参考输出的 L2 范数。每次比较都包含两次残差相加。
- `topk_set_match` 统计每个 token 选中的专家集合完全相同的比例。注意力舍入可能改变路由边界附近的选择。
- `same_input_moe` 给两个 MoE 相同的归一化输入。`same_kernel_layer` 只在单序列 Prefill 中将注意力内核换成 HF eager，用于定位数值差异。

## 启动全模型服务（需要足够显存）

在已安装项目依赖的 Linux 环境下，选择一张空闲 GPU。原版 ModelRunner 即使在单卡也会用 localhost:12345 初始化 NCCL，启动前请确认这个端口和 HTTP 端口都空闲。

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:?请指定空闲卡}" .venv/bin/python serve.py \
  --model /path/to/Qwen3-30B-A3B --max-seqs 4 --max-length 2048 --port 8001
```

`--model` 指向含 `config.json` 和 `model.safetensors.index.json` 的本地 BF16 权重目录，默认路径为 `/data/qiuyuhao/models/Qwen3-30B-A3B`。HTTP 请求中的模型名固定为 `Qwen3-30B-A3B`。

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/v1/models
curl -N http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-30B-A3B","messages":[{"role":"user","content":"介绍一下杭州"}],"stream":true,"max_tokens":32,"stream_options":{"include_usage":true}}'
```

支持文本 Chat Completions 的常用子集。省略 `stream` 返回一次性 JSON。沿用原采样器，温度默认 0.6，范围是 (1e-10, 2]，不支持温度 0。聊天模板计入输入长度。

## 请求如何合批

1. [serve.py](serve.py) 用引擎自己的 tokenizer 构造输入，普通和流式响应都消费同一条异步生成器。
2. [AsyncEngine](src/myvllm/engine/async_engine.py) 为每条 Sequence 分配一个输出队列。驱动循环在两步之间接收新请求和处理取消，只有一个推理线程。满批时多余请求等待补位。
3. [LLMEngine.step_sequences](src/myvllm/engine/llm_engine.py) 执行原来的 schedule → run → postprocess。在线端读每条序列的 last_token，离线 step 仍只返回完成的序列和统计信息。
4. 在线模式关闭跨请求前缀复用。离线模式若命中正在使用的共享前缀，仍计算完整 Prefill，并跳过共享页写入。两者的 Decode 都从分页 KV 缓存取历史数据。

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

服务测试用确定性的 CPU 输出替代 GPU 前向，执行真实的调度与块管理。服务测试覆盖 JSON、SSE 和中文增量解码。另用小型随机两层 MoE 检查权重加载和最后一个位置的 logits。
