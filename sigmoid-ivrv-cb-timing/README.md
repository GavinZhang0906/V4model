# Sigmoid-IVRV 可转债战术择时策略

## 项目概述

基于五维因子体系的可转债战术择时策略，采用 Sigmoid 非线性映射和 IV-RV 情绪核叠加，实现稳健的多因子择时框架。

### 核心特性

- **真实数据驱动**：多源数据验证，禁止模拟数据降级
- **T+1 执行**：严格无未来函数，所有信号延后一天执行
- **分层权重设计**：主因子权重 + 子因子权重的层次化结构
- **IV-RV 情绪核**：三段核设计（倒U核 + 尖刺惩罚 + 风险厌恶）
- **Walk-Forward 优化**：滚动重训练 + Optuna 多目标优化
- **稳健性验证**：参数敏感性分析 + 蒙特卡洛验证

## 技术栈

- **Python 3.10+**
- **核心库**：polars, numpy, pandas, statsmodels, vectorbt, quantstats
- **数据源**：akshare（宏观/转债/指数数据）
- **优化**：optuna, plotly
- **测试**：pytest

## 项目结构

```
sigmoid-ivrv-cb-timing/
├─ README.md
├─ pyproject.toml
├─ config/
│  └─ config.yaml
├─ data/                    # 原始与衍生数据
├─ notebooks/
│  └─ exploration.ipynb
├─ src/
│  ├─ __init__.py
│  ├─ data_manager.py       # 多源数据获取/校验
│  ├─ processors.py         # Hampel + Winsor + Rolling Z
│  ├─ factors.py            # 五维因子引擎
│  ├─ signal.py             # 分层权重合成 + Sigmoid 映射
│  ├─ emotion_kernel.py     # IV–RV 倒U + 尖刺惩罚 + 风险厌恶
│  ├─ executor.py           # 平滑/死区/ΔW上限/断路器/恢复
│  ├─ backtester.py         # VectorBT 目标仓位回测
│  ├─ optimize.py           # 参数空间 + Walk-Forward + Optuna
│  └─ utils.py              # 时间、日志、校验、指标聚合
├─ scripts/
│  ├─ run_backtest.py       # 单轮回测
│  ├─ run_optimize.py       # Walk-Forward 优化
│  └─ export_reports.py     # 生成报告
└─ tests/
   ├─ test_no_lookahead.py
   ├─ test_position_bounds.py
   ├─ test_constraints.py
   └─ test_wf_consistency.py
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置参数

编辑 `config/config.yaml` 设置数据源、参数范围等。

### 3. 运行回测

```bash
python scripts/run_backtest.py --config config/config.yaml
```

### 4. 参数优化

```bash
python scripts/run_optimize.py --config config/config.yaml --stage core
```

## 策略框架

### 数据流

```
[数据获取] → [多源验证] → [质量评分] → [选择最优]
                                            ↓
[Hampel滤波] → [Winsor截尾] → [滚动标准化] → [稳健因子]
                                            ↓
[计算11个子因子] → [层次加权合成] → [综合得分]
                                            ↓
[Sigmoid映射] → [情绪核调节] → [执行约束] → [T+1仓位信号]
                                            ↓
[VectorBT回测] → [性能指标] → [可视化] → [结果保存]
```

### 五维因子体系

| 主因子 | 子因子 | 计算方法 |
|--------|--------|----------|
| **股性因子** | equity_trend | WLS回归斜率(EWMA权重) |
| | equity_breadth | 价格/MA20相对位置 |
| | equity_vol_supp | -实现波动率(取负) |
| **利率因子** | rate_slope | 10Y-1Y国债利差 |
| | rate_momentum | 利率20日动量 |
| | rate_volatility | 利率21日滚动标准差 |
| **信用因子** | credit_spread | 信用利差绝对值 |
| | credit_lvh | 利差变化率(取负) |
| | credit_liquidity | -FDR007变化(取负) |
| **估值因子** | valuation_premium | -价格历史分位(取负) |
| | valuation_purebond | -价格偏离MA120(取负) |
| **资金流向** | fund_flow_obv | OBV标准化 |
| | fund_flow_divergence | -量价背离度(取负) |

### IV-RV 情绪核

```
情绪得分 = g(q_t) × p(Δ_t) × h(RV_t)

其中：
g(q_t) = 1 - 4(q_t - 0.5)²  # 倒U核("中等波最好")
p(Δ_t) = 1 - α·max(Δ_zscore, 0)  # 尖刺惩罚
h(RV_t) = 1/(1 + exp(βRV_zscore))  # 风险厌恶
```

## 性能指标

### 交易指标
- 夏普比率（目标>1.5）
- 最大回撤（目标<15%）
- 卡玛比率
- 索提诺比率

### 因子指标
- IC值（信息系数）
- 因子覆盖度
- 因子衰减分析

### 执行指标
- 年化换手率
- 平均持仓
- 信号稳定性

## 优化策略

### 分阶段优化

1. **Stage 1: 核心参数**（11个）
   - 5个主因子权重
   - sigmoid_slope
   - 3个情绪核参数
   - 2个执行参数

2. **Stage 2: 因子参数**（+5个）
   - 各类窗口参数

3. **Stage 3: 子权重**（+4个）
   - 关键主因子内部权重细调

### Walk-Forward 机制

```
时间轴：2020-01-01 ━━━━━━━━━━━━━━━━ 2023-12-31

Window 1: [训练: 2020.01-2021.12] → [测试: 2022.01-2022.06]
Window 2:       [训练: 2020.04-2022.03] → [测试: 2022.07-2022.12]
Window 3:             [训练: 2020.07-2022.06] → [测试: 2023.01-2023.06]
```

### 多目标优化

```
Score = Sharpe×1.0 - MaxDD×2.0 - Turnover×0.5 + Stability×0.3
```

## 稳健性验证

1. **敏感性分析**：扰动参数±10%，识别脆弱参数
2. **蒙特卡洛验证**：100次随机扰动，评估稳定性
3. **参数稳定性**：追踪跨窗口参数漂移

## 注意事项

- 仅做多，目标仓位域 [0,1]
- 所有信号 shift(1) 严格 T+1 执行
- 禁止任何形式的未来函数
- 使用真实数据与多源交叉验证
- 缺失或低质数据必须报错，禁止降级为模拟数据

## 许可证

MIT License
