# 架构说明

## 模型变体

| 模型 | Tokenizer | 上下文长度 | 参数量 |
|------|-----------|-----------|--------|
| Kronos-mini | Kronos-Tokenizer-2k | 2048 | 4.1M |
| Kronos-small | Kronos-Tokenizer-base | 512 | 24.7M |
| Kronos-base | Kronos-Tokenizer-base | 512 | 102.3M |

## 分层 Token 表示

Tokenizer 将每个时间步量化为一个复合码本向量，然后拆分为两部分：

- **s1 (pre tokens)**: 粗粒度表示，先预测
- **s2 (post tokens)**: 细粒度表示，以 s1 为条件预测

这体现在：
- `HierarchicalEmbedding` (`model/module.py`): 分别嵌入 s1 和 s2 的 ID，通过线性投影融合
- `DualHead` (`model/module.py`): s1 和 s2 使用独立的投影层 (`proj_s1` / `proj_s2`)
- `DependencyAwareLayer` (`model/module.py`): 交叉注意力层，让 s2 解码以 s1 嵌入为条件

## 核心模块 (`model/module.py`)

### TransformerBlock

Pre-norm Transformer，包含：
- `RMSNorm` 归一化
- `MultiHeadAttentionWithRoPE` — 自注意力 + RoPE (Rotary Positional Embeddings)
- `FeedForward` — SwiGLU: `silu(w1(x)) * w3(x)`

### MultiHeadAttentionWithRoPE / MultiHeadCrossAttentionWithRoPE

- 使用 `F.scaled_dot_product_attention`
- 训练时启用因果掩码 (`is_causal=True`)
- 交叉注意力版本用于 DependencyAwareLayer

### 其他关键模块

- **`TemporalEmbedding`**: 固定或可学习的位置嵌入，组合 minute/hour/weekday/day/month
- **`BinarySphericalQuantizer`**: 基于 arxiv:2406.07548 的二进制球面量化器。将连续向量转换为双极 {-1, 1} 码，支持软熵损失以提高训练稳定性。
- **`BSQuantizer`**: 包装器，将量化结果拆分为 s1_bits 和 s2_bits

## 推理流程 (`model/kronos.py`)

1. `KronosPredictor.predict()` 对输入 OHLCV 数据做 z-score 归一化，计算时间戳特征
2. `auto_regressive_inference()` 用 `tokenizer.encode(half=True)` 对上下文做 tokenization，然后自回归生成 s1 和 s2 token
3. `tokenizer.decode(half=True)` 从生成的 token 重建连续预测值
4. Predictor 反归一化并返回 pandas DataFrame

自回归循环逐时间步生成，使用滑动窗口缓冲区（长度 `max_context`）。s2 解码时使用采样得到的 s1 token（非 teacher forcing），通过 `DependencyAwareLayer` 实现。

## DDP 训练架构

`finetune/train_tokenizer.py` 和 `finetune/train_predictor.py` 均设计为仅通过 `torchrun` 启动：

- 使用 `DistributedDataParallel`，NCCL 后端
- 依赖 `torchrun` 设置的环境变量 `WORLD_SIZE`, `RANK`, `LOCAL_RANK`
- 使用 `DistributedSampler` 加载数据
- 通过 `dist.all_reduce` 同步验证指标
- 通过 `model.module.save_pretrained()` (来自 `PyTorchModelHubMixin`) 保存检查点

## 数据归一化约定

所有输入数据按序列做 z-score 归一化，**仅使用历史（lookback）窗口的 mean/std**。值被 clip 到 `[-clip, clip]`（默认 5.0）。缺失的 `volume`/`amount` 列用零填充。

归一化发生在：
- `KronosPredictor.predict()` / `predict_batch()` — 推理
- `QlibDataset.__getitem__()` — Qlib 训练
