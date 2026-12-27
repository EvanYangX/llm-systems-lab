# 第一章 · 用 PyTorch 写一个 MiniGPT

[返回实验首页](../README.zh-CN.md) · [模型实现](multi_head_attention.py) · [注意力对照实验](../benchmarks/attention.py)

这一章从词嵌入开始，把因果注意力、RoPE、SwiGLU 和训练循环串成一个小型解码器。可以在仓库根目录先跑两步，观察损失与生成的 token ID。

```bash
python -m Chapter1.multi_head_attention --steps 2
```

## 1. 从 token ID 到 logits

| 符号 | 含义 | 演示默认值 |
| --- | --- | ---: |
| B | 批量大小 | 64 |
| S | 送入模型的序列长度 | 63 |
| C | 隐藏层维度 | 256 |
| H | 注意力头数 | 8 |
| D | 每个头的维度，C / H | 32 |
| V | 词表大小 | 128 |

每条样本有 64 个随机 ID。前 63 个作为输入，后 63 个作为预测目标，所以位置 t 学习预测位置 t+1 的 token。

```text
Token IDs [B,S]
      ↓
Embedding [B,S,C]
      ↓
4 × Decoder Block
      ↓
LayerNorm
      ↓
Linear [B,S,V]   ← 与 Embedding 共享权重
```

先看 `MiniGPT.forward`，再进入 `Transformer.forward`。每个块有两条残差路径，注意力和前馈网络之前都做 LayerNorm。

```text
h = x + Dropout(Attention(LayerNorm(x)))
y = h + Dropout(FeedForward(LayerNorm(h)))
```

## 2. 注意力和因果掩码

`MultiHeadAttention` 对归一化后的输入做三次线性投影，随后把 Q、K、V 的形状从 `[B,S,C]` 整理成 `[B,H,S,D]`。每个头独立计算注意力。

```text
scores  = Q @ Kᵀ / sqrt(D)
weights = softmax(mask(scores))
output  = weights @ V
```

因果掩码把主对角线上方的分数设为负无穷。第 t 行只能读取第 0 到 t 列。取 Q 和 K 全为零，V 为 `[1, 3, 8]`，三个位置的输出就是各自可见前缀的均值 `[1, 2, 4]`。[测试](../tests/test_attention.py)用这个例子核对两种实现。

显式路径会物化形状为 `[B,H,S,S]` 的分数矩阵，序列长度翻倍就需要四倍的分数元素。切换到 `--implementation sdpa` 可复用同一模型，观察另一条计算路径。

## 3. 位置、前馈网络与输出层

`RoPE` 按位置旋转 Q 和 K 中相邻的偶数维与奇数维，V 保持不变。模型缓存正弦和余弦表，序列超出预设范围会触发异常。

```text
even' = even × cos − odd × sin
odd'  = even × sin + odd × cos
```

前馈网络用两条线性投影实现 SwiGLU 门控，逐元素相乘后投影回隐藏层维度。去掉训练时的 dropout 后，它可以写成下式。

```text
FFN(x) = W3(SiLU(W1(x)) ⊙ W2(x))
```

最后一层与词嵌入共享权重。这里用标准差 0.02 初始化共享矩阵，避免初始 logits 被输入 token 的自相似性主导。

## 4. 训练和生成

训练循环计算交叉熵，执行反向传播、梯度裁剪和 AdamW 更新。默认训练 2,000 步，先做学习率预热，再按余弦曲线下降。极短的演示只覆盖预热阶段。生成时使用贪心解码，每步重新计算全部前缀，选择得分最高的下一个 token。

样本中的 token 独立均匀采样，前缀不携带下一项的信息。对 128 个类别做均匀预测时，交叉熵约为 `ln(128) ≈ 4.85`，准确率约为 `1/128 ≈ 0.78%`。这些数值帮助检查流程。评价文本质量还需要真实语料、分词器和独立验证集。

## 5. 从学习记录到实验

第一章留下了两个自然的问题。训练时，能否在保持输出和梯度一致的前提下降低注意力开销？生成时，KV 缓存又能省下多少重复计算？[首个实验](../README.zh-CN.md)比较注意力和整层的前后向开销。增量推理与 KV 缓存留待后续探索。
