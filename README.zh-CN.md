# LLM Systems Lab · PyTorch 训练性能实验

[English](README.md) · [MiniGPT 源码](Chapter1/multi_head_attention.py) · [实验脚本](benchmarks/attention.py) · [原始测量数据](benchmarks/rtx4060.json) · [EvanYangX/llm-systems-lab](https://github.com/EvanYangX/llm-systems-lab)

**把注意力算子换成更快的实现，整个 Transformer 层能快多少？**

这个实验仓库从一个 PyTorch 解码器出发，逐步研究训练速度和显存开销。第一个实验将显式计算因果注意力的实现与 PyTorch 的缩放点积注意力（SDPA）对照。两者共用 MiniGPT 的模型代码，只需切换一个参数。

## 实验 01 · 从注意力到完整解码器块

在一台配备 RTX 4060 Laptop GPU 的电脑上，序列长度为 1,024 时，切换到 SDPA 后，**注意力前后向的加速比为 3.60×，完整解码器块的加速比为 1.25×**。线性投影、归一化、RoPE、残差和 SwiGLU 仍占用时间。完整块的新增峰值显存减少了 **81.43 MiB**。这里统计一次前向和反向传播，不含优化器更新或数据加载。

| 测量范围 | 序列长度 | Eager（ms） | SDPA（ms） | 加速比 | 新增显存峰值 MiB，Eager → SDPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 注意力 | 256 | 1.574 | 0.653 | **2.41×** | 9.06 → 4.53 |
| 解码器块 | 256 | 8.237 | 6.807 | **1.21×** | 20.07 → 18.02 |
| 注意力 | 512 | 1.913 | 0.694 | **2.76×** | 34.25 → 7.06 |
| 解码器块 | 512 | 9.871 | 8.314 | **1.19×** | 49.27 → 41.05 |
| 注意力 | 1024 | 4.003 | 1.112 | **3.60×** | 133.00 → 14.13 |
| 解码器块 | 1024 | 9.707 | 7.741 | **1.25×** | 147.53 → 66.10 |

表中记录一次 Windows 实验的耗时中位数。环境为 Python 3.12.14、PyTorch 2.11.0+cu128 和 FP16，批量大小为 2，共 8 个注意力头，每头 64 维。**请在同一行内比较两种实现。** 长度 512 和 1,024 的整块耗时接近，研究长度与耗时的关系还需要控制设备频率并重复实验。

## 复现实验

使用 Python 3.12 和[适合本机的 PyTorch 版本](https://pytorch.org/get-started/locally/)。激活虚拟环境后，克隆仓库并运行测试与基准实验。已有可用环境时可跳过安装步骤。

```bash
git clone https://github.com/EvanYangX/llm-systems-lab.git
cd llm-systems-lab
python -m pip install torch==2.11.0
python -m unittest discover -s tests -v
python -m benchmarks.attention
```

默认使用单线程 CPU 和 FP32。复现上方的 GPU 实验需要支持 CUDA 的 PyTorch。下列命令会将每次耗时以及输出、梯度的最大绝对误差保存到本地报告。

```bash
python -m benchmarks.attention --device cuda --dtype float16 --batch 2 --heads 8 --head-dim 64 --lengths 256 512 1024 --warmup 10 --repeats 30 --json local-results.json
```

显存有限时，可以先缩短序列长度。运行后可与[原始数据](benchmarks/rtx4060.json)对照。PyTorch 会根据运行环境选择 SDPA 后端，实验未单独确认具体使用了哪种融合内核。

## 如何理解数据

- **注意力**以形状为 `[批量, 头数, 序列长度, 每头维度]` 的 Q、K、V 为输入。Eager 路径显式构建完整分数矩阵和因果掩码。两条路径都计算 Q、K、V 的梯度。
- **解码器块**以隐藏状态为输入。两条路径共用参数、输入和上游梯度，关闭 dropout，计算输入及全部 18 个参数张量的梯度。
- **先校验再计时**。每组配置都按 [`check()`](benchmarks/attention.py) 中对应精度的容差逐个核对输出和梯度。[单元测试](tests/test_attention.py)还覆盖因果掩码、双精度梯度和 MiniGPT 参数更新。
- **计时**时，GPU 实验中两种实现各预热 10 次，随后交替顺序测量 30 组。每次运行结束时同步 GPU，耗时包含 Python 调度和自动微分。加速比为 Eager 耗时中位数除以 SDPA 耗时中位数。
- **显存**另测一次。用 PyTorch 记录的分配峰值减去本次运行前已分配给张量的显存。常驻权重、驱动开销和分配器预留空间不计入这项增量。CPU 路径不报告显存。

## 运行 MiniGPT

```bash
python -m Chapter1.multi_head_attention --steps 2 --implementation eager
python -m Chapter1.multi_head_attention --steps 2 --implementation sdpa
```

[第一章学习笔记](Chapter1/notebook.md)讲解因果掩码、RoPE、SwiGLU、权重共享、AdamW 和贪心解码。输入是独立随机采样的 token ID，可用于检查训练和生成流程。这里的损失与输出序列无法评价模型的语言能力。

## 接下来想回答的问题

1. 加入多层网络和优化器更新后，单层加速能转化为多少训练吞吐收益？
2. 处理更长的序列时，哪些激活值值得重计算？
3. 扩展到多卡后，集合通信还有多少时间落在训练的关键路径上？
