# 从 LLMEngine 到流式服务

这个分支使用 Qwen3-30B-A3B 的原始 BF16 检查点，沿用离线引擎的调度、采样和注意力。默认单卡，加 `--world-size 2` 会启动两个进程。全模型 BF16 权重约 56.9 GiB，双卡时每卡约 28.45 GiB，另需 KV 缓存和计算空间。

## 双卡执行

只运行一次入口脚本。LLMEngine 自己启动第二个进程，两个进程共用一组 NCCL 通信。Rank 0 调度、采样并通过共享内存发送批次和页表。Prefill 发送完整输入，Decode 只发送最后一个 token 和必要元数据。

1. 两卡各持有半张词表。Embedding 求和后，每张卡看到相同的 token 隐状态。
2. 每层 Q/K/V 按输出通道切分，每卡计算 16 个 Q 头和 2 个 KV 头。输出投影按输入通道切分，由 RowParallelLinear 执行 All-Reduce。
3. 两卡各自对全部 128 个专家做 Top-8 路由。Rank 0 计算专家 0 至 63，Rank 1 计算 64 至 127。按原始路由权重加权后做 All-Reduce，再加残差。不使用 All-to-All。
4. LM Head 在词表维度分片，Rank 0 收集 logits 后采样。

## 切换 BF16 专家计算

main.py 和 serve.py 默认使用 `--moe-backend torch`。传入 `--moe-backend triton` 后，
每层只在加载时将本卡专家的三组权重分别堆叠。Triton Dispatch 先统计本卡各专家的命中数，
再计算行偏移和 GEMM 行块，最后在搬运 token 时写出逆置换。非本卡槽位记为 -1。
同一专家内的行顺序可变，Combine 通过逆置换按原始 Top-K 顺序读取 down 投影结果，
按原始 Top-K 权重做 FP32 加权求和，最后一次写回 BF16。与原来逐次 BF16 累加可能存在舍入差异。
两条路径共用 Router 和跨卡 All-Reduce。切换后端需要重新加载模型。

预留空间和网格大小只依赖输入形状，专家实际命中数留在 GPU 上。分组布局在三次投影间复用。

## Decode CUDA Graph

- `--moe-backend triton` 在启动时捕获 Decode 的模型前向，包含 Attention、MoE 和双卡 All-Reduce。
- 加上 `--enforce-eager` 可用同一套 Triton 算子做 Eager 对照。默认的 torch 后端始终走 Eager。
- Prefill、LM Head、采样及调度都在图外。批次上限为 32 时捕获 1、2、4、8、16、32 六档。
  每步选能容纳真实批次的最小图，更新 token、长度、KV 写入位置和页表。
  补齐行不写 KV，也不参与采样。超过 512 条的批次回退 Eager。

分档捕获与共享内存池的思路参考 [nano-vLLM ModelRunner](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)。

## 验证第 0 层并运行离线推理

```bash
# GPU_IDS 指定两张空闲卡，例如 2,3。只做单卡单层验证时可改为一张卡并省略 --world-size。
export CUDA_VISIBLE_DEVICES="${GPU_IDS:?请指定空闲卡}"
.venv/bin/python check_layer.py --world-size 2 --model /path/to/Qwen3-30B-A3B --output layer.json
.venv/bin/python main.py --world-size 2 --model /path/to/Qwen3-30B-A3B
```

输出文件需使用新路径。对照脚本用 Transformers 4.57.3 的 eager 实现作参考，只读首个分片中的词嵌入和第 0 层。Prefill 使用原有 FlashAttention，Decode 在 256 个已有 token 后写入不连续的新页，并核对完整 KV。在两卡上分别逐项核对本次写入的 K/V，再用完整历史对照 HF。双卡时记录两卡中较大的 KV 误差。引擎和对照脚本均关闭 BF16 矩阵乘法中间归约的低精度舍入，模型权重、激活和缓存仍为 BF16。

- `layer.rel_l2` 是完整层输出差的 L2 范数除以参考输出的 L2 范数。每次比较都包含两次残差相加。
- `topk_set_match` 统计每个 token 选中的专家集合完全相同的比例。注意力舍入可能改变路由边界附近的选择。
- `same_input_moe` 给两个 MoE 相同的归一化输入。`same_kernel_layer` 只在单序列 Prefill 中将注意力内核换成 HF eager，用于定位数值差异。

## 启动全模型服务（需要足够显存）

在已安装项目依赖的 Linux 环境下指定两张空闲 GPU。引擎及双卡对照使用 localhost:12345 初始化 NCCL，请依次运行并确保端口空闲。

```bash
CUDA_VISIBLE_DEVICES="${GPU_IDS:?请指定两张空闲卡}" .venv/bin/python serve.py --world-size 2 \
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

## SSE 增量反分词

Qwen3 默认使用 `--detokenizer incremental`。每个请求独立记录已确认的 token 边界。
使用 Qwen3 的 ByteLevel 后端解码新 token 和尚未完成的尾段。遇到可能跨 token 的
UTF-8 字符时，先发送完整前缀，保留尾段并记住已发送的字符数，结束时再输出剩余文本。
每次采样仍发送一个带 `token_id` 的事件，即使本次新增文本为空。

传入 `--detokenizer full` 可复现每步重解码完整输出的原路径。普通 JSON 响应仍在生成结束后
一次性解码。若换成依赖前文空格或其他上下文的分词器，使用 full 并重新验证输出。
服务不修改 Python 线程切换间隔。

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

### BGL 系统日志

解压 [LogHub BGL](https://github.com/logpai/loghub/tree/master/BGL) 的原始 BGL.log。使用与服务相同的本地 Qwen3 tokenizer。下例要求服务端 `--max-length 8320 --max-seqs 32` 或更高。

```bash
.venv/bin/python bench_serving.py --dataset bgl --dataset-path data/BGL.log \
  --tokenizer /path/to/Qwen3-30B-A3B --max-input-tokens 8192 \
  --num-prompts 64 --max-concurrency 32 --output-len 128 --ignore-eos --output bgl.json
```

客户端按字节将文件分为等数的不重叠区段，每段取一段连续日志，丢弃边界行和每行第一列的告警标签，添加分析指令并按 token 预算截断。最后一条日志可能不完整。`--seed` 只打乱请求顺序。准备数据在计时前完成，实际输入长度以服务端 usage 为准。此模式用于性能压测，不评估异常检测准确率。

## CPU 回归

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m pytest -q -p no:cacheprovider
```

服务测试用确定性的 CPU 输出替代 GPU 前向，执行真实的调度与块管理。服务测试覆盖 JSON、SSE 和中文增量解码。另用小型随机两层 MoE 检查单进程和双进程 Gloo 的权重加载以及最后一个位置的 logits。
