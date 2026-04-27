# 测试说明

## 回归测试

测试文件: `tests/test_kronos_regression.py`

### 运行全部测试

```bash
pytest tests/test_kronos_regression.py
```

### 运行特定测试

```bash
# 特定参数化的回归测试
pytest tests/test_kronos_regression.py::test_kronos_predictor_regression -v

# 特定上下文长度的测试
pytest tests/test_kronos_regression.py::test_kronos_predictor_regression -k "512"
```

### 测试内容

#### 1. 回归测试 (`test_kronos_predictor_regression`)

验证推理输出是否与已知正确的 CSV 数据一致。参数化测试两种上下文长度：

- `context_len=512`
- `context_len=256`

比较预测结果与 `tests/data/regression_output_{context_len}.csv` 的数值差异，使用相对容差 `rtol=1e-5`。

#### 2. MSE 回归测试 (`test_kronos_predictor_mse`)

从验证区域随机抽取 4 个样本，计算预测值与真实值之间的 MSE，验证平均 MSE 是否符合预期值：

| 上下文长度 | 预期 MSE |
|-----------|---------|
| 512 | 0.008979 |
| 256 | 0.003741 |

容差: `1e-6`

### 测试数据

- 输入: `tests/data/regression_input.csv`
- 预期输出: `tests/data/regression_output_512.csv`, `tests/data/regression_output_256.csv`

### 确定性保证

测试固定了以下随机种子和模型版本以确保可重复性：

```python
SEED = 123
MODEL_REVISION = "901c26c1332695a2a8f243eb2f37243a37bea320"
TOKENIZER_REVISION = "0e0117387f39004a9016484a186a908917e22426"
DEVICE = "cpu"
```

模型从 Hugging Face Hub 下载，首次运行需要网络连接。

### 测试环境要求

- Python 3.10+
- PyTorch (CPU 版本即可)
- pytest
- pandas, numpy
- 足够的磁盘空间用于下载模型检查点

## 添加新测试

如需添加新的回归测试：

1. 在 `tests/data/` 下准备输入数据和预期输出
2. 在 `test_kronos_regression.py` 中添加新的测试函数
3. 确保固定随机种子和模型版本
4. 运行测试并验证输出是否与预期一致
