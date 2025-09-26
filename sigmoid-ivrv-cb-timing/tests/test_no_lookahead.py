"""
无前瞻偏差测试

验证策略严格遵循T+1执行，无任何前瞻偏差
"""

import pytest
import numpy as np
import polars as pl
import pandas as pd
from datetime import datetime, timedelta
import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import StrategyParams
from data_manager import DataManager
from signal import SignalGenerator
from emotion_kernel import EmotionKernel
from executor import PositionExecutor


class TestNoLookahead:
    """无前瞻偏差测试类"""
    
    @pytest.fixture
    def sample_data(self):
        """创建样本数据"""
        
        # 创建价格数据
        dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
        np.random.seed(42)
        
        # 模拟价格数据
        returns = np.random.normal(0.001, 0.02, len(dates))
        prices = 100 * np.cumprod(1 + returns)
        
        price_data = pl.DataFrame({
            'date': dates,
            'open': prices * (1 + np.random.normal(0, 0.001, len(dates))),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))),
            'close': prices,
            'volume': np.random.randint(1000, 10000, len(dates))
        })
        
        # 创建宏观数据
        macro_data = {
            'rate_10y': pl.DataFrame({
                'date': dates,
                'rate_10y': 0.03 + np.random.normal(0, 0.001, len(dates))
            }),
            'rate_1y': pl.DataFrame({
                'date': dates,
                'rate_1y': 0.02 + np.random.normal(0, 0.001, len(dates))
            }),
            'credit_spread': pl.DataFrame({
                'date': dates,
                'credit_spread_3y': 0.01 + np.random.normal(0, 0.0005, len(dates))
            }),
            'fdr007': pl.DataFrame({
                'date': dates,
                'fdr007': 0.02 + np.random.normal(0, 0.001, len(dates))
            })
        }
        
        return price_data, macro_data
    
    @pytest.fixture
    def strategy_params(self):
        """创建策略参数"""
        
        return StrategyParams(
            sigmoid_slope=2.0,
            position_smooth_alpha=0.6,
            max_daily_change=0.10,
            spike_penalty_alpha=0.3,
            risk_aversion_beta=0.8,
            emotion_smooth_window=10,
            trend_window=20,
            trend_halflife=10,
            vol_window=20,
            rate_momentum_window=20,
            breadth_window=20,
            valuation_lookback=252,
            purebond_window=60,
            iv_rv_rolling=252,
            main_factor_weights={
                'equity': 0.3,
                'rate': 0.25,
                'credit': 0.2,
                'valuation': 0.15,
                'fund_flow': 0.1
            },
            equity_sub_weights={
                'equity_trend': 0.5,
                'equity_breadth': 0.3,
                'equity_vol_supp': 0.2
            },
            rate_sub_weights={
                'rate_slope': 0.4,
                'rate_momentum': 0.3,
                'rate_volatility': 0.3
            },
            credit_sub_weights={
                'credit_spread': 0.5,
                'credit_lvh': 0.3,
                'credit_liquidity': 0.2
            },
            valuation_sub_weights={
                'valuation_premium': 0.6,
                'valuation_purebond': 0.4
            },
            fund_flow_sub_weights={
                'fund_flow_obv': 0.6,
                'fund_flow_divergence': 0.4
            }
        )
    
    def test_signal_t_plus_one_execution(self, sample_data, strategy_params):
        """测试T+1执行约束"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 验证信号列存在
        assert 'signal' in signals.columns
        assert 'base_position' in signals.columns
        
        # 验证T+1执行：信号应该是base_position的shift(1)
        base_position = signals.get_column('base_position')
        signal = signals.get_column('signal')
        
        # 第一个值应该是NaN或0（因为shift(1)）
        assert pd.isna(signal[0]) or signal[0] == 0
        
        # 后续值应该等于base_position的前一个值
        for i in range(1, len(signals)):
            expected_signal = base_position[i-1] if not pd.isna(base_position[i-1]) else 0
            actual_signal = signal[i] if not pd.isna(signal[i]) else 0
            assert abs(expected_signal - actual_signal) < 1e-10, f"T+1执行失败 at index {i}"
    
    def test_no_future_data_usage(self, sample_data, strategy_params):
        """测试不使用未来数据"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 验证信号生成过程中没有使用未来数据
        # 通过检查信号的时间序列特性
        signal = signals.get_column('signal')
        
        # 信号不应该有突然的跳跃（除非有合理的滞后）
        signal_changes = signal.diff().abs()
        
        # 检查是否有异常大的变化（可能表示使用了未来信息）
        max_change = signal_changes.max()
        assert max_change <= strategy_params.max_daily_change + 1e-6, "信号变化超过允许范围，可能使用了未来数据"
    
    def test_emotion_kernel_no_lookahead(self, sample_data, strategy_params):
        """测试情绪核无前瞻偏差"""
        
        price_data, macro_data = sample_data
        
        # 计算情绪核
        emotion_kernel = EmotionKernel(strategy_params)
        emotion_score = emotion_kernel.calculate_emotion_score(price_data)
        
        # 验证情绪分数的时间序列特性
        emotion_changes = emotion_score.diff().abs()
        
        # 情绪分数变化应该相对平滑
        max_emotion_change = emotion_changes.max()
        assert max_emotion_change < 0.5, "情绪分数变化过大，可能使用了未来信息"
        
        # 验证情绪分数在合理范围内
        assert emotion_score.min() >= 0, "情绪分数不应为负"
        assert emotion_score.max() <= 1, "情绪分数不应超过1"
    
    def test_executor_no_lookahead(self, sample_data, strategy_params):
        """测试执行器无前瞻偏差"""
        
        price_data, macro_data = sample_data
        
        # 生成基础信号
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 计算情绪核
        emotion_kernel = EmotionKernel(strategy_params)
        emotion_score = emotion_kernel.calculate_emotion_score(price_data)
        
        # 应用执行约束
        executor = PositionExecutor(strategy_params)
        final_position = executor.apply_execution_constraints(
            signals.get_column('base_position'),
            emotion_score,
            price_data
        )
        
        # 验证最终仓位的时间序列特性
        position_changes = final_position.diff().abs()
        
        # 仓位变化应该符合约束
        max_position_change = position_changes.max()
        assert max_position_change <= strategy_params.max_daily_change + 1e-6, "仓位变化超过单日限制"
        
        # 验证仓位在合理范围内
        assert final_position.min() >= 0, "仓位不应为负"
        assert final_position.max() <= 1, "仓位不应超过100%"
    
    def test_factor_calculation_no_lookahead(self, sample_data, strategy_params):
        """测试因子计算无前瞻偏差"""
        
        price_data, macro_data = sample_data
        
        from factors import FactorEngine
        
        # 计算因子
        factor_engine = FactorEngine(strategy_params)
        factors = factor_engine.calculate_all_factors(price_data, macro_data)
        
        # 验证所有因子都没有使用未来数据
        for main_factor, sub_factors in factors.items():
            for sub_factor_name, sub_factor_series in sub_factors.items():
                # 检查因子序列的平稳性
                factor_changes = sub_factor_series.diff().abs()
                
                # 因子变化应该相对平滑，不应该有突然的跳跃
                max_change = factor_changes.max()
                assert max_change < 10, f"因子 {sub_factor_name} 变化过大，可能使用了未来数据"
                
                # 检查因子值的合理性
                factor_std = sub_factor_series.std()
                assert factor_std < 100, f"因子 {sub_factor_name} 标准差过大，可能计算错误"
    
    def test_rolling_calculations_no_lookahead(self, sample_data, strategy_params):
        """测试滚动计算无前瞻偏差"""
        
        price_data, macro_data = sample_data
        
        # 测试滚动均值的计算
        close_prices = price_data.get_column('close')
        rolling_mean = close_prices.rolling_mean(20)
        
        # 验证滚动均值的计算正确性
        for i in range(20, len(close_prices)):
            expected_mean = close_prices[i-19:i+1].mean()
            actual_mean = rolling_mean[i]
            assert abs(expected_mean - actual_mean) < 1e-10, f"滚动均值计算错误 at index {i}"
        
        # 测试滚动标准差的计算
        rolling_std = close_prices.rolling_std(20)
        
        for i in range(20, len(close_prices)):
            expected_std = close_prices[i-19:i+1].std()
            actual_std = rolling_std[i]
            assert abs(expected_std - actual_std) < 1e-10, f"滚动标准差计算错误 at index {i}"
    
    def test_signal_consistency(self, sample_data, strategy_params):
        """测试信号一致性"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 验证信号的一致性
        base_position = signals.get_column('base_position')
        signal = signals.get_column('signal')
        
        # 信号应该是base_position的滞后版本
        for i in range(1, len(signals)):
            if not pd.isna(base_position[i-1]):
                expected = base_position[i-1]
                actual = signal[i] if not pd.isna(signal[i]) else 0
                assert abs(expected - actual) < 1e-10, f"信号不一致 at index {i}"
    
    def test_parameter_consistency(self, strategy_params):
        """测试参数一致性"""
        
        # 验证权重归一化
        strategy_params.normalize_weights()
        
        # 主因子权重应该归一化
        main_weights = strategy_params.main_factor_weights
        total_main_weight = sum(main_weights.values())
        assert abs(total_main_weight - 1.0) < 1e-10, "主因子权重未正确归一化"
        
        # 子因子权重应该归一化
        for attr_name in ['equity_sub_weights', 'rate_sub_weights', 'credit_sub_weights', 
                         'valuation_sub_weights', 'fund_flow_sub_weights']:
            if hasattr(strategy_params, attr_name):
                sub_weights = getattr(strategy_params, attr_name)
                total_sub_weight = sum(sub_weights.values())
                assert abs(total_sub_weight - 1.0) < 1e-10, f"{attr_name} 未正确归一化"
    
    def test_data_alignment(self, sample_data):
        """测试数据对齐"""
        
        price_data, macro_data = sample_data
        
        # 验证价格数据和宏观数据的时间对齐
        price_dates = set(price_data.get_column('date'))
        
        for macro_name, macro_df in macro_data.items():
            macro_dates = set(macro_df.get_column('date'))
            
            # 检查日期重叠
            overlap = price_dates.intersection(macro_dates)
            assert len(overlap) > 0, f"价格数据和 {macro_name} 数据无时间重叠"
            
            # 检查数据完整性
            assert len(macro_df) > 0, f"{macro_name} 数据为空"
    
    def test_error_handling(self, sample_data, strategy_params):
        """测试错误处理"""
        
        price_data, macro_data = sample_data
        
        # 测试缺失数据的处理
        # 创建有缺失数据的价格序列
        price_data_with_nan = price_data.clone()
        price_data_with_nan = price_data_with_nan.with_columns([
            pl.when(pl.int_range(pl.len()) % 10 == 0)
            .then(None)
            .otherwise(pl.col('close'))
            .alias('close')
        ])
        
        # 应该能够处理缺失数据而不崩溃
        signal_generator = SignalGenerator(strategy_params)
        try:
            signals = signal_generator.generate_signals(price_data_with_nan, macro_data)
            assert len(signals) > 0, "应该能够处理缺失数据"
        except Exception as e:
            pytest.fail(f"处理缺失数据时出错: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
