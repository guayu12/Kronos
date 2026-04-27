# 微调指南

本项目提供**两套独立的微调 pipeline**，分别针对不同数据源：

| Pipeline | 数据源 | 配置方式 | 位置 |
|----------|--------|---------|------|
| Qlib-based | Microsoft Qlib (A股) | Python class (`finetune/config.py`) | `finetune/` |
| CSV-based | 任意 CSV 文件 | YAML 文件 | `finetune_csv/` |

**两套 pipeline 互不兼容，不要混用。**

---

## Pipeline A: Qlib-based (`finetune/`)

针对中国 A 股市场数据，使用 Microsoft Qlib 作为数据后端。

### 前置条件

```bash
pip install pyqlib
```

需要准备 Qlib 数据，参考 [Qlib 官方指南](https://github.com/microsoft/qlib)。

### 步骤

#### 1. 配置 (`finetune/config.py`)

编辑以下路径：

```python
self.qlib_data_path = "~/.qlib/qlib_data/cn_data"          # Qlib 数据目录
self.dataset_path = "./data/processed_datasets"            # 处理后数据保存目录
self.save_path = "./outputs/models"                        # 模型检查点保存目录
self.pretrained_tokenizer_path = "NeoQuasar/Kronos-Tokenizer-base"  # 预训练 tokenizer
self.pretrained_predictor_path = "NeoQuasar/Kronos-small"           # 预训练 predictor
```

其他可调参数：
- `lookback_window`: 历史时间步数（默认 90）
- `predict_window`: 预测时间步数（默认 10）
- `epochs`: 训练轮数（默认 30）
- `batch_size`: 每 GPU batch size（默认 50）
- `tokenizer_learning_rate`: 2e-4
- `predictor_learning_rate`: 4e-5

如果不用 Comet.ml，设置 `use_comet = False`。

#### 2. 数据预处理

```bash
python finetune/qlib_data_preprocess.py
```

运行后在 `dataset_path` 下生成 `train_data.pkl`, `val_data.pkl`, `test_data.pkl`。

#### 3. 微调 Tokenizer

```bash
# 替换 NUM_GPUS 为你想使用的 GPU 数量
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_tokenizer.py
```

#### 4. 微调 Predictor

```bash
torchrun --standalone --nproc_per_node=NUM_GPUS finetune/train_predictor.py
```

#### 5. 回测评估

```bash
python finetune/qlib_test.py --device cuda:0
```

---

## Pipeline B: CSV-based (`finetune_csv/`)

针对任意 CSV 格式的金融数据。

### 数据格式

CSV 必须包含以下列：

| 列名 | 说明 |
|------|------|
| `timestamps` | 时间戳 |
| `open` | 开盘价 |
| `high` | 最高价 |
| `low` | 最低价 |
| `close` | 收盘价 |
| `volume` | 交易量 |
| `amount` | 交易金额（没有可填 0） |

参考示例: `finetune_csv/data/HK_ali_09988_kline_5min_all.csv`

### 配置 (YAML)

参考 `finetune_csv/configs/config_ali09988_candle-5min.yaml`：

```yaml
data:
  data_path: "/path/to/your/data.csv"
  lookback_window: 512
  predict_window: 48
  max_context: 512
  train_ratio: 0.9
  val_ratio: 0.1

training:
  tokenizer_epochs: 30
  basemodel_epochs: 20
  batch_size: 32
  tokenizer_learning_rate: 0.0002
  predictor_learning_rate: 0.000001

model_paths:
  pretrained_tokenizer: "/path/to/Kronos-Tokenizer-base"
  pretrained_predictor: "/path/to/Kronos-base"
  exp_name: "my_experiment"
  base_path: "/path/to/save"
```

### 训练方式

#### 方式 1: 顺序训练（推荐）

```bash
# 完整训练（tokenizer + predictor）
python finetune_csv/train_sequential.py --config finetune_csv/configs/config_ali09988_candle-5min.yaml

# 跳过已存在的模型
python finetune_csv/train_sequential.py --config CONFIG.yaml --skip-existing

# 只训练 tokenizer
python finetune_csv/train_sequential.py --config CONFIG.yaml --skip-basemodel

# 只训练 predictor
python finetune_csv/train_sequential.py --config CONFIG.yaml --skip-tokenizer
```

#### 方式 2: 独立组件训练

```bash
# Step 1: 训练 tokenizer
python finetune_csv/finetune_tokenizer.py --config CONFIG.yaml

# Step 2: 训练 predictor（需要已微调的 tokenizer）
python finetune_csv/finetune_base_model.py --config CONFIG.yaml
```

#### 多 GPU DDP 训练

```bash
DIST_BACKEND=nccl \
torchrun --standalone --nproc_per_node=8 \
  finetune_csv/train_sequential.py --config CONFIG.yaml
```

CPU 或混合环境将 `DIST_BACKEND` 改为 `gloo`。

### 输出结构

```
{base_save_path}/{exp_name}/
├── tokenizer/best_model/     # 微调后的 tokenizer
├── basemodel/best_model/     # 微调后的 predictor
└── logs/                     # 训练日志
```

---

## 训练注意事项

- 两套 pipeline 的训练脚本均设计为通过 `torchrun` 启动，使用 `DistributedDataParallel` (NCCL 后端)
- Tokenizer 训练使用 AdamW + OneCycleLR，loss = (recon_loss + bsq_loss) / 2
- Predictor 训练使用交叉熵 loss，s1 和 s2 各计算 CE 后取平均
- 梯度裁剪：tokenizer max_norm=2.0，predictor max_norm=3.0
- 验证集上 loss 最低的检查点会被自动保存为 best_model
