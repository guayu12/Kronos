# 使用示例

## 基础推理

```python
from model import Kronos, KronosTokenizer, KronosPredictor
import pandas as pd

# 1. 加载模型和 Tokenizer
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. 创建 Predictor
predictor = KronosPredictor(model, tokenizer, max_context=512)

# 3. 准备数据
df = pd.read_csv("./data/XSHG_5min_600977.csv")
df['timestamps'] = pd.to_datetime(df['timestamps'])

lookback = 400
pred_len = 120

x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback-1, 'timestamps']
y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']

# 4. 预测
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,          # 采样温度
    top_p=0.9,      # Nucleus sampling
    sample_count=1  # 采样次数（结果自动平均）
)
```

**注意**: `Kronos-small` 和 `Kronos-base` 的 `max_context` 为 **512**。输入长度（lookback）不要超过此限制，`KronosPredictor` 会自动截断。

## 批量推理

```python
df_list = [df1, df2, df3]
x_timestamp_list = [x_ts1, x_ts2, x_ts3]
y_timestamp_list = [y_ts1, y_ts2, y_ts3]

pred_df_list = predictor.predict_batch(
    df_list=df_list,
    x_timestamp_list=x_timestamp_list,
    y_timestamp_list=y_timestamp_list,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9,
    sample_count=1,
    verbose=True
)
```

批量推理要求：
- 所有序列的历史长度一致
- 所有序列的预测长度一致（`pred_len`）
- 每个 DataFrame 必须包含 `['open', 'high', 'low', 'close']`
- `volume` 和 `amount` 可选，缺失时自动填零

## 无 Volume/Amount 的推理

```python
# DataFrame 只需包含 open/high/low/close
# volume 和 amount 会自动填充为 0
pred_df = predictor.predict(
    df=x_df[['open', 'high', 'low', 'close']],  # 不含 volume/amount
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,
    top_p=0.9
)
```

## 完整可运行脚本

- `examples/prediction_example.py` — 基础推理 + 可视化
- `examples/prediction_batch_example.py` — 批量推理
- `examples/prediction_wo_vol_example.py` — 无 volume/amount 的推理
- `examples/prediction_new.py` — 更丰富的推理选项
- `examples/prediction_cn_markets_day.py` — 中国市场日频数据推理
