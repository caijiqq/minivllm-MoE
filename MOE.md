# 用一条请求读懂 Qwen3 MoE

先看 `src/myvllm/layers/moe.py` 的 `Qwen3MoE.forward`，再看一个 Expert 内部的三次矩阵乘法。最后从 `main_moe.py` 跟一次完整生成。旧的 `main.py` 仍然跑 Dense 模型。

## 1. 同一个 token 为什么会出现八次？

设一批展平后有 T 个 token。路由器把 [T, 2048] 映射到 [T, 128]。每行选 8 个专家，选中权重重新归一化。路由器 gate 选择专家，专家内部的 gate_proj 参与 SwiGLU，二者的作用不同。

拿两个 token、每个选两个专家的例子。假设 ids 为 [[3, 1], [1, 2]]，weights 为 [[0.7, 0.3], [0.8, 0.2]]。

- 专家 1 需要处理第 0、1 个 token。torch.where 返回 token=[0,1] 和 slot=[1,0]，查出对应权重 [0.3,0.8]。
- 计算完所有专家，第 0 行等于 0.7 E3(x0) + 0.3 E1(x0)。index_add_ 负责把同一 token 的多份贡献加回原行。
- 只遍历命中的专家。这里的 Python 循环和 tolist 会同步 GPU，先保留这种直观写法，之后可用 Grouped GEMM 替换。

## 2. 为什么装得下？

`utils/loader_moe.py` 在 meta 上搭结构，从七个 safetensors 分片载入真实张量。名字和 checkpoint 保持一致，Q、K、V 以及 gate、up 分开存。FP8Linear 用 128×128 块的 weight_scale_inv 乘回原来的量级，再临时转成 BF16 调用 F.linear。按需展开一块投影矩阵，模型其余 FP8 权重保持不变。

这是 FP8 权重、BF16 激活的 W8A16 参考路径。没有模拟官方动态激活量化，也没有原生 W8A8 GEMM。两种路径不保证逐 token 一致。

## 3. 一次生成怎么走？

1. `engine/moe_runner.py` 复用原有 Sequence、ModelRunner.run、prepare_prefill 和 prepare_decode。单卡单请求固定贪心解码，输入和输出合计最多 2048 token。单请求顺序分配 KV 块，绕开依赖 xxhash 的多请求调度器。
2. Prefill 输入整段，第一步用最后一行 logits 预测新 token。Decode 每次只输入上一步的新 token。
3. `models/qwen3_moe.py` 复用项目的 RoPE 函数。逻辑位置用于 RoPE，物理槽位由块表决定。单步 decode 已经只能看到当前和过去的 K/V，因此不再添加三角掩码。
4. 每层先做 GQA 和残差，再做 MoE 和残差。注意力用 PyTorch SDPA，未新增自定义算子。没有启用多卡、CUDA Graph 或跨请求前缀复用。

## 4. 动手验证

项目根目录下先做 CPU 测试。分别检查各块 scale、双分片权重加载、逐 token 与按专家分组的结果、非连续物理块上的增量解码与整段重算。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python3 -B tests/test_moe.py -v
```

确认有独占空闲卡并获得使用许可后再运行单卡示例。将 GPU_ID 设为那张卡的物理编号。请勿与正在运行的推理服务共用显存。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID:?请先指定空闲卡}" \
  HF_HUB_OFFLINE=1 python3 -B main_moe.py --prompt '只回答数字：1+1等于几？' --max-tokens 16
```

可在 `Qwen3MoE.route` 返回前查看第一层的 ids[0] 和 weights[0]，再对比 prefill 和 decode 的 x.shape。默认关闭思考模式。入口没有网络服务，也不会启动 NCCL。
