# Sigmoid-IVRV 可转债战术择时策略

## 策略概述

Sigmoid-IVRV策略是一个基于五维因子体系的可转债战术择时策略，通过Sigmoid非线性映射和IV-RV情绪核调整，实现风险调整后的收益最大化。

### 核心思想

1. **五维因子体系**：从股性、利率、信用、估值、资金流向五个维度构建综合信号
2. **Sigmoid非线性映射**：将线性因子得分映射为非线性仓位信号
3. **IV-RV情绪核**：基于隐含波动率与实现波动率的差异调整仓位
4. **四重保护机制**：EWMA平滑、单日变动限制、死区过滤、断路器保护

## 数学公式

### 1. 因子合成

#### 主因子得分计算
$$S_t^{(i)} = \sum_{j} w_j^{(i)} \cdot f_{j,t}^{(i)}$$

其中：
- $S_t^{(i)}$ 为第 $i$ 个主因子在时间 $t$ 的得分
- $w_j^{(i)}$ 为第 $i$ 个主因子的第 $j$ 个子因子权重
- $f_{j,t}^{(i)}$ 为第 $i$ 个主因子的第 $j$ 个子因子值

#### 综合得分
$$S_t = \sum_{i} W_i \cdot S_t^{(i)}$$

其中：
- $S_t$ 为时间 $t$ 的综合得分
- $W_i$ 为主因子权重
- $S_t^{(i)}$ 为第 $i$ 个主因子得分

### 2. Sigmoid映射

$$P_t^{*} = \sigma(a \cdot S_t) = \frac{1}{1 + e^{-a \cdot S_t}}$$

其中：
- $P_t^{*}$ 为基础仓位信号
- $a$ 为Sigmoid斜率参数
- $\sigma(\cdot)$ 为Sigmoid函数

### 3. IV-RV情绪核

#### 倒U核（中等波动最优）
$$g(q_t) = 1 - 4(q_t - 0.5)^2$$

其中 $q_t = \text{pctRank}(IV_{30,t}, \text{rolling}=252)$

#### 尖刺惩罚
$$p_t = \text{clip}(1 - \alpha \cdot z^{*}(\Delta RV_t), 0, 1)$$

其中：
- $\Delta RV_t = RV_{30,t} - RV_{30,t-5}$
- $z^{*}(\cdot)$ 为标准化函数
- $\alpha$ 为尖刺惩罚系数

#### 风险厌恶
$$h_t = \sigma(-\beta \cdot Z(VRP_t))$$

其中：
- $VRP_t = IV_{30,t} - RV_{30,t}$ 为波动率风险溢价
- $\beta$ 为风险厌恶系数

#### 综合情绪分
$$M_t = \text{EMA}(g(q_t) \cdot p_t \cdot h_t, \text{span}=w)$$

### 4. 最终仓位

$$P_t = \text{clip}(M_t \cdot P_t^{*}, 0, 1)$$

### 5. 执行约束

#### EWMA平滑
$$\tilde{P}_t = \alpha \cdot P_t + (1-\alpha) \cdot \tilde{P}_{t-1}$$

#### 单日变动限制
$$\Delta P_t = \text{clip}(P_t - P_{t-1}, -\Delta_{\max}, \Delta_{\max})$$

#### 死区过滤
$$P_t^{final} = \begin{cases}
P_{t-1} & \text{if } |\Delta P_t| < \theta \\
P_t & \text{otherwise}
\end{cases}$$

## 因子详细说明

### 1. 股性因子（Equity）

#### 趋势因子
使用WLS-EMA方法计算价格趋势斜率：
$$f_{trend,t} = \text{WLS-Slope}(\log(P_t), \text{weights}=\text{EMA})$$

#### 广度因子
$$f_{breadth,t} = \frac{P_t}{MA_t} - 1$$

其中 $MA_t$ 为滚动均线。

#### 波动压制因子
$$f_{vol\_supp,t} = -\sigma_t$$

其中 $\sigma_t$ 为滚动波动率。

### 2. 利率因子（Rate）

#### 利率曲线斜度
$$f_{slope,t} = R_{10y,t} - R_{1y,t}$$

#### 利率动量
$$f_{momentum,t} = R_{10y,t} - R_{10y,t-k}$$

#### 利率波动
$$f_{volatility,t} = \sigma(\Delta R_{10y,t})$$

### 3. 信用因子（Credit）

#### 信用利差
$$f_{spread,t} = \text{CreditSpread}_{3y,t}$$

#### 信用高低切换
$$f_{lvh,t} = -\Delta \text{CreditSpread}_{3y,t}$$

#### 流动性指标
$$f_{liquidity,t} = -\Delta \text{FDR007}_t$$

### 4. 估值因子（Valuation）

#### 转债溢价率
$$f_{premium,t} = -\text{pctRank}(P_t, \text{lookback}=252)$$

#### 纯债溢价
$$f_{purebond,t} = -\frac{P_t - MA_{long,t}}{MA_{long,t}}$$

### 5. 资金流向因子（Fund Flow）

#### OBV能量潮
$$f_{obv,t} = \text{OBV}_t$$

#### 量价背离
$$f_{divergence,t} = -\Delta P_t \cdot \Delta V_t$$

## 数据预处理

### 1. Hampel滤波
去除极值点，使用滚动中位数和MAD：
$$\text{MAD} = \text{median}(|x_i - \text{median}(x)|)$$
$$\text{threshold} = k \cdot \text{MAD} \cdot 1.4826$$

### 2. Winsor截尾
$$x_{winsor} = \text{clip}(x, \text{quantile}(x, 0.025), \text{quantile}(x, 0.975))$$

### 3. 滚动Z-score标准化
$$z_t = \frac{x_t - \mu_t}{\sigma_t}$$

其中 $\mu_t$ 和 $\sigma_t$ 为滚动均值和标准差。

## 风险控制

### 1. 断路器机制
当风险指标超过阈值时触发：
- 波动率Z-score > 阈值
- 最大回撤 < -15%

### 2. 线性恢复
$$P_{recovery,t} = P_{lockdown} + (P_{target} - P_{lockdown}) \cdot \frac{t}{T_{recovery}}$$

## 性能指标

### 1. 收益指标
- 总收益率：$R_{total} = \prod_{t=1}^T (1 + r_t) - 1$
- 年化收益率：$R_{annual} = (1 + R_{total})^{252/T} - 1$

### 2. 风险指标
- 年化波动率：$\sigma_{annual} = \sigma \cdot \sqrt{252}$
- 最大回撤：$\text{MDD} = \max_t \left(\frac{\text{Peak}_t - \text{Valley}_t}{\text{Peak}_t}\right)$

### 3. 风险调整收益
- 夏普比率：$\text{Sharpe} = \frac{R_{annual} - R_f}{\sigma_{annual}}$
- 索提诺比率：$\text{Sortino} = \frac{R_{annual} - R_f}{\sigma_{down}}$
- 卡玛比率：$\text{Calmar} = \frac{R_{annual}}{|\text{MDD}|}$

## 参数优化

### 1. 参数空间
- 主因子权重：$[0.1, 0.5]$
- Sigmoid斜率：$[0.5, 8.0]$
- 情绪核参数：$\alpha \in [0.1, 0.6]$, $\beta \in [0.3, 1.2]$

### 2. 多目标优化
$$\text{Score} = \text{Sharpe} \times 1.0 - \text{MaxDD} \times 2.0 - \text{Turnover} \times 0.5 + \text{Stability} \times 0.3$$

### 3. Walk-Forward验证
- 训练窗口：730天
- 测试窗口：180天
- 重训练频率：90天

## 实施建议

### 1. 数据要求
- 转债价格数据：日度OHLCV
- 宏观数据：利率、信用利差、流动性指标
- 波动率数据：IV30、RV30（可选）

### 2. 计算频率
- 因子计算：日度
- 信号生成：日度
- 参数优化：月度/季度

### 3. 风险控制
- 仓位上限：100%
- 单日变动：≤10%
- 断路器触发：自动降仓至10%

## 注意事项

1. **数据质量**：确保数据完整性和准确性
2. **参数稳定性**：定期检查参数漂移
3. **市场环境**：关注市场结构变化对策略的影响
4. **交易成本**：考虑实际交易成本对收益的影响

## 免责声明

本策略仅供研究参考，不构成投资建议。投资有风险，入市需谨慎。策略表现可能因市场环境变化而波动，过往表现不代表未来收益。
