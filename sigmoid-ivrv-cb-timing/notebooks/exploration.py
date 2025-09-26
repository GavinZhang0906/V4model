"""
Sigmoid-IVRV 策略探索性分析

本脚本用于探索性数据分析、因子分析和策略验证。
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import StrategyParams, load_config
from data_manager import DataManager
from signal import SignalGenerator
from emotion_kernel import EmotionKernel
from executor import PositionExecutor
from backtester import VectorBTBacktester
from factors import FactorEngine


def main():
    """主函数"""
    
    print("="*60)
    print("Sigmoid-IVRV策略探索性分析")
    print("="*60)
    
    # 1. 数据加载与探索
    print("\n1. 数据加载与探索")
    print("-" * 40)
    
    # 加载配置
    config = load_config('../config/config.yaml')
    print("配置加载完成")
    
    # 创建数据管理器
    data_manager = DataManager(config)
    
    # 获取数据
    print("开始获取数据...")
    price_data = data_manager.fetch_cb_data(
        config['data']['start_date'], 
        config['data']['end_date']
    )
    macro_data = data_manager.fetch_macro_data(
        config['data']['start_date'], 
        config['data']['end_date']
    )
    
    print(f"价格数据: {len(price_data)} 行")
    print(f"宏观数据: {len(macro_data)} 个表")
    print(f"数据时间范围: {price_data['date'].min()} 到 {price_data['date'].max()}")
    
    # 2. 因子分析
    print("\n2. 因子分析")
    print("-" * 40)
    
    # 创建策略参数
    strategy_params = StrategyParams(
        hampel_window=config['preprocess']['hampel_window'],
        hampel_sigma=config['preprocess']['hampel_sigma'],
        winsor_lower=config['preprocess']['winsor_lower'],
        winsor_upper=config['preprocess']['winsor_upper'],
        zscore_window=config['preprocess']['zscore_window'],
        trend_window=config['factors']['trend_window'],
        trend_halflife=config['factors']['trend_halflife'],
        breadth_window=config['factors']['breadth_window'],
        vol_window=config['factors']['vol_window'],
        rate_momentum_window=config['factors']['rate_momentum_window'],
        valuation_lookback=config['factors']['valuation_lookback'],
        purebond_window=config['factors']['purebond_window'],
        iv_rv_rolling=config['emotion_kernel']['iv_rv_rolling'],
        spike_penalty_alpha=config['emotion_kernel']['spike_penalty_alpha'],
        risk_aversion_beta=config['emotion_kernel']['risk_aversion_beta'],
        emotion_smooth_window=config['emotion_kernel']['emotion_smooth_window'],
        sigmoid_slope=config['mapping']['sigmoid_slope'],
        position_smooth_alpha=config['execution']['position_smooth_alpha'],
        max_daily_change=config['execution']['max_daily_change'],
        dead_zone_threshold=config['execution']['dead_zone_threshold'],
        circuit_breaker_threshold=config['execution']['circuit_breaker_threshold'],
        lockdown_position=config['execution']['lockdown_position'],
        recovery_days=config['execution']['recovery_days'],
        cost_bps=config['cost']['cost_bps'],
        main_factor_weights=config['weights']['main'],
        equity_sub_weights=config['weights']['equity'],
        rate_sub_weights=config['weights']['rate'],
        credit_sub_weights=config['weights']['credit'],
        valuation_sub_weights=config['weights']['valuation'],
        fund_flow_sub_weights=config['weights']['fund_flow']
    )
    
    print("策略参数创建完成")
    
    # 计算因子
    factor_engine = FactorEngine(strategy_params)
    factors = factor_engine.calculate_all_factors(price_data, macro_data)
    
    print("因子计算完成")
    print(f"主因子数量: {len(factors)}")
    for main_factor, sub_factors in factors.items():
        print(f"{main_factor}: {len(sub_factors)} 个子因子")
    
    # 3. 信号生成与分析
    print("\n3. 信号生成与分析")
    print("-" * 40)
    
    # 生成交易信号
    signal_generator = SignalGenerator(strategy_params)
    signals = signal_generator.generate_signals(price_data, macro_data)
    
    print("信号生成完成")
    print(f"信号数据: {len(signals)} 行")
    print(f"信号列: {signals.columns}")
    
    # 计算情绪核
    emotion_kernel = EmotionKernel(strategy_params)
    emotion_score = emotion_kernel.calculate_emotion_score(price_data)
    
    print("情绪核计算完成")
    print(f"情绪分数范围: [{emotion_score.min():.3f}, {emotion_score.max():.3f}]")
    
    # 应用执行约束
    executor = PositionExecutor(strategy_params)
    final_position = executor.apply_execution_constraints(
        signals.get_column('base_position'),
        emotion_score,
        price_data
    )
    
    print("执行约束应用完成")
    print(f"最终仓位范围: [{final_position.min():.3f}, {final_position.max():.3f}]")
    
    # 4. 回测分析
    print("\n4. 回测分析")
    print("-" * 40)
    
    # 执行回测
    backtester = VectorBTBacktester(strategy_params)
    portfolio = backtester.run_backtest(price_data, signals)
    
    print("回测执行完成")
    
    # 计算性能指标
    metrics = backtester.calculate_metrics(portfolio)
    
    print("性能指标:")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")
    
    # 5. 因子有效性分析
    print("\n5. 因子有效性分析")
    print("-" * 40)
    
    # 计算因子IC
    if hasattr(portfolio, 'returns'):
        returns = portfolio.returns()
    else:
        returns = portfolio['returns']
    
    forward_returns = returns.shift(-1)  # T+1收益
    ic_results = factor_engine.calculate_factor_ic(all_factors, forward_returns)
    
    print("因子IC分析:")
    for factor_name, ic in ic_results.items():
        print(f"{factor_name}: {ic:.4f}")
    
    # 计算因子IR
    ir_results = factor_engine.calculate_factor_ir(all_factors, forward_returns)
    
    print("因子IR分析:")
    for factor_name, ir in ir_results.items():
        print(f"{factor_name}: {ir:.4f}")
    
    # 6. 策略分析总结
    print("\n6. 策略分析总结")
    print("-" * 40)
    
    print(f"数据概况:")
    print(f"- 数据时间范围: {price_data['date'].min()} 到 {price_data['date'].max()}")
    print(f"- 价格数据: {len(price_data)} 行")
    print(f"- 宏观数据: {len(macro_data)} 个表")
    
    print(f"因子体系:")
    print(f"- 主因子数量: {len(factors)}")
    total_sub_factors = sum(len(sub_factors) for sub_factors in factors.values())
    print(f"- 子因子总数: {total_sub_factors}")
    
    print(f"信号生成:")
    print(f"- 信号数据: {len(signals)} 行")
    print(f"- 综合得分范围: [{signals['composite_score'].min():.3f}, {signals['composite_score'].max():.3f}]")
    print(f"- 基础仓位范围: [{signals['base_position'].min():.3f}, {signals['base_position'].max():.3f}]")
    print(f"- 最终仓位范围: [{final_position.min():.3f}, {final_position.max():.3f}]")
    
    print(f"性能表现:")
    print(f"- 总收益率: {metrics.get('total_return', 0):.2%}")
    print(f"- 年化收益率: {metrics.get('annual_return', 0):.2%}")
    print(f"- 年化波动率: {metrics.get('annual_volatility', 0):.2%}")
    print(f"- 夏普比率: {metrics.get('sharpe_ratio', 0):.3f}")
    print(f"- 最大回撤: {metrics.get('max_drawdown', 0):.2%}")
    print(f"- 卡玛比率: {metrics.get('calmar_ratio', 0):.3f}")
    
    print(f"因子有效性:")
    positive_ic_count = sum(1 for ic in ic_results.values() if ic > 0)
    print(f"- 正IC因子数量: {positive_ic_count}/{len(ic_results)}")
    avg_ic = np.mean(list(ic_results.values()))
    print(f"- 平均IC: {avg_ic:.4f}")
    
    print(f"策略特点:")
    print(f"- 五维因子体系: 股性、利率、信用、估值、资金流向")
    print(f"- Sigmoid非线性映射: 将线性得分映射为非线性仓位")
    print(f"- IV-RV情绪核: 基于波动率差异调整仓位")
    print(f"- 四重保护机制: EWMA平滑、变动限制、死区过滤、断路器")
    
    print("\n分析完成！")


if __name__ == "__main__":
    main()
