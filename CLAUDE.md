# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 提供针对本仓库的行为规范与技术指引。

**取舍：** 以下准则偏向谨慎而非速度。对于简单任务（单文件修改、明显的一行修复），请自行判断，不必严格执行每一步。

---

## 1. 动手前先思考

**不要假设。不要隐藏困惑。暴露取舍。**

实现之前：
- 明确陈述你的假设。如果不确定，问，不要猜。
- 如果存在多种理解方式，列出来，不要默默选一种。
- 如果存在更简单的方案，说出来。必要时反驳不合理的请求。
- 如果遇到不清楚的地方，停下来。指出困惑所在，然后提问。

## 2. 简洁优先

**最少代码解决问题。不要臆测。**

- 不要添加超出请求范围的功能。
- 不要为一次性代码创建抽象。
- 不要添加未被要求的"灵活性"或"可配置性"。
- 不要为不可能发生的场景添加错误处理。
- 如果写了 200 行但可以 50 行搞定，重写。

问自己："资深工程师会说这过度复杂了吗？" 如果是，简化。

## 3. 精准修改

**只碰必须碰的。只清理自己制造的。**

编辑现有代码时：
- 不要"优化"相邻代码、注释或格式。
- 不要重构没坏的东西。
- 匹配现有风格，即使你自己会写得不一样。
- 如果发现无关的死代码，提一下，但不要删除。

你的修改产生孤儿代码时：
- 删除**你的**修改导致不再使用的 import/变量/函数。
- 不要删除预先存在的死代码，除非被明确要求。

**检验标准：** 每一行修改都应该能直接追溯到用户的请求。

## 4. 目标驱动执行

**定义成功标准。循环验证直到满足。**

将任务转化为可验证的目标：

| 不要这样 | 要这样 |
|---------|--------|
| "添加验证" | "为无效输入写测试，然后让它们通过" |
| "修复 bug" | "写一个能复现 bug 的测试，然后让它通过" |
| "重构 X" | "确保重构前后测试都能通过" |

多步骤任务时，给出简要计划：
```
1. [步骤] → 验证: [检查点]
2. [步骤] → 验证: [检查点]
3. [步骤] → 验证: [检查点]
```

明确的成功标准能让模型独立循环。模糊的标准（"让它跑起来"）需要反复确认。

---

## 项目速览

Kronos 是一个面向金融 K 线时间序列预测的 decoder-only 基础模型。两阶段架构：

1. **Tokenizer** (`KronosTokenizer`): 编码器-解码器 Transformer，将连续 OHLCV 数据通过 Binary Spherical Quantization (BSQ) 量化为分层离散 token。
2. **Predictor** (`Kronos`): 自回归 Transformer，在 token 序列上训练以预测未来价格。

模型发布于 Hugging Face Hub (`NeoQuasar/`)。论文: arxiv:2508.02739。

## 快速参考

```bash
# 安装依赖
pip install -r requirements.txt          # 基础依赖
pip install -r webui/requirements.txt    # Web UI 额外依赖
pip install pyqlib                       # Qlib 微调需要

# 回归测试
pytest tests/test_kronos_regression.py

# 推理示例
python examples/prediction_example.py
python examples/prediction_batch_example.py

# Web UI
cd webui && python run.py   # localhost:7070

# 微调 (两套独立 pipeline，见 docs/finetune.md)
# Qlib: torchrun --standalone --nproc_per_node=2 finetune/train_tokenizer.py
# CSV:  python finetune_csv/train_sequential.py --config CONFIG.yaml
```

## 关键约定

- **模型加载**: 使用 `huggingface_hub.PyTorchModelHubMixin` 的 `.from_pretrained()` 和 `.save_pretrained()`，支持 Hub ID 和本地路径。
- **路径处理**: 子目录脚本大量使用 `sys.path.append("../")` 或类似代码，因为项目未使用包安装方式，import 依赖相对路径。
- **两套微调 pipeline 互不兼容**: `finetune/` 依赖 Qlib；`finetune_csv/` 处理任意 CSV。不要混用。
- **上下文长度限制**: Kronos-small/base 的 `max_context=512`；Kronos-mini 为 2048。
- **数据归一化**: z-score 归一化（仅用历史窗口的 mean/std），clip 到 `[-5, 5]`。推理在 `KronosPredictor.predict()` 中自动处理。
- **finetune/ 目录注释**: 大量注释由 AI 生成，可能存在不准确之处，以代码逻辑本身为准。

## 文档索引

详细文档见 `docs/` 目录：

- [`docs/architecture.md`](docs/architecture.md) — 模型架构详解
- [`docs/examples.md`](docs/examples.md) — 推理与使用示例
- [`docs/finetune.md`](docs/finetune.md) — 微调指南（Qlib + CSV 两套 pipeline）
- [`docs/webui.md`](docs/webui.md) — Web UI 使用说明
- [`docs/tests.md`](docs/tests.md) — 测试说明
