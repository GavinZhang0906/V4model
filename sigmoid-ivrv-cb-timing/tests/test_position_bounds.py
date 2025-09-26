"""
仓位边界测试

验证仓位信号严格在[0,1]范围内，且符合单日变动限制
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
from signal import SignalGenerator
from emotion_kernel import EmotionKernel
from executor import PositionExecutor


class TestPositionBounds:
    """仓位边界测试类"""
    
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
            dead_zone_threshold=0.02,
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
    
    def test_position_bounds(self, sample_data, strategy_params):
        """测试仓位边界约束"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 验证仓位边界
        assert final_position.min() >= 0, "仓位不应为负"
        assert final_position.max() <= 1, "仓位不应超过100%"
        
        # 验证没有NaN值
        assert not final_position.is_null().any(), "仓位不应包含NaN值"
    
    def test_daily_change_limit(self, sample_data, strategy_params):
        """测试单日变动限制"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 计算仓位变化
        position_changes = final_position.diff().abs()
        
        # 验证单日变动限制
        max_change = position_changes.max()
        assert max_change <= strategy_params.max_daily_change + 1e-6, f"单日变动超过限制: {max_change:.4f} > {strategy_params.max_daily_change}"
        
        # 验证大部分变动都在限制内
        changes_within_limit = (position_changes <= strategy_params.max_daily_change).sum()
        total_changes = position_changes.count()
        assert changes_within_limit / total_changes >= 0.95, "超过5%的变动超出限制"
    
    def test_dead_zone_filter(self, sample_data, strategy_params):
        """测试死区过滤"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 计算仓位变化
        position_changes = final_position.diff().abs()
        
        # 验证死区过滤：小变化应该被过滤掉
        small_changes = position_changes.filter(position_changes < strategy_params.dead_zone_threshold)
        assert len(small_changes) == 0, "死区过滤未生效，存在小于阈值的变动"
    
    def test_sigmoid_mapping_bounds(self, sample_data, strategy_params):
        """测试Sigmoid映射边界"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 验证基础仓位边界
        base_position = signals.get_column('base_position')
        
        assert base_position.min() >= 0, "基础仓位不应为负"
        assert base_position.max() <= 1, "基础仓位不应超过100%"
        
        # 验证信号边界
        signal = signals.get_column('signal')
        
        assert signal.min() >= 0, "信号不应为负"
        assert signal.max() <= 1, "信号不应超过100%"
    
    def test_emotion_score_bounds(self, sample_data, strategy_params):
        """测试情绪分数边界"""
        
        price_data, macro_data = sample_data
        
        # 计算情绪核
        emotion_kernel = EmotionKernel(strategy_params)
        emotion_score = emotion_kernel.calculate_emotion_score(price_data)
        
        # 验证情绪分数边界
        assert emotion_score.min() >= 0, "情绪分数不应为负"
        assert emotion_score.max() <= 1, "情绪分数不应超过1"
        
        # 验证情绪分数的合理性
        emotion_mean = emotion_score.mean()
        assert 0.1 <= emotion_mean <= 0.9, f"情绪分数均值不合理: {emotion_mean:.3f}"
    
    def test_position_smoothness(self, sample_data, strategy_params):
        """测试仓位平滑性"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 计算仓位变化的统计量
        position_changes = final_position.diff().abs()
        
        # 验证仓位变化的平滑性
        change_std = position_changes.std()
        assert change_std < 0.1, f"仓位变化过于剧烈: {change_std:.4f}"
        
        # 验证仓位变化的连续性
        large_changes = position_changes.filter(position_changes > 0.05)
        assert len(large_changes) < len(position_changes) * 0.1, "大变动过于频繁"
    
    def test_circuit_breaker_bounds(self, sample_data, strategy_params):
        """测试断路器边界"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 验证断路器状态下的仓位边界
        if executor.circuit_breaker_active:
            # 断路器激活时，仓位应该接近锁定仓位
            expected_position = strategy_params.lockdown_position
            actual_position = final_position.mean()
            
            # 允许一定的误差
            assert abs(actual_position - expected_position) < 0.1, "断路器状态下的仓位不正确"
    
    def test_extreme_signal_handling(self, sample_data, strategy_params):
        """测试极端信号处理"""
        
        price_data, macro_data = sample_data
        
        # 创建极端信号数据
        extreme_signals = pl.DataFrame({
            'date': price_data.get_column('date'),
            'base_position': pl.Series([1.5, -0.5, 2.0, 0.0, 1.0] * (len(price_data) // 5 + 1))[:len(price_data)],
            'composite_score': pl.Series([10.0, -10.0, 5.0, 0.0, 2.0] * (len(price_data) // 5 + 1))[:len(price_data)]
        })
        
        # 计算情绪核
        emotion_kernel = EmotionKernel(strategy_params)
        emotion_score = emotion_kernel.calculate_emotion_score(price_data)
        
        # 应用执行约束
        executor = PositionExecutor(strategy_params)
        final_position = executor.apply_execution_constraints(
            extreme_signals.get_column('base_position'),
            emotion_score,
            price_data
        )
        
        # 验证极端信号被正确处理
        assert final_position.min() >= 0, "极端负信号未被正确处理"
        assert final_position.max() <= 1, "极端正信号未被正确处理"
        
        # 验证没有NaN值
        assert not final_position.is_null().any(), "极端信号处理产生NaN值"
    
    def test_position_consistency(self, sample_data, strategy_params):
        """测试仓位一致性"""
        
        price_data, macro_data = sample_data
        
        # 生成信号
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
        
        # 验证仓位的一致性
        # 仓位应该与基础仓位和情绪分数相关
        base_position = signals.get_column('base_position')
        overlay_position = base_position * emotion_score
        
        # 最终仓位应该接近叠加仓位（考虑平滑和约束）
        correlation = final_position.corr(overlay_position)
        assert correlation > 0.5, f"最终仓位与叠加仓位相关性过低: {correlation:.3f}"
    
    def test_parameter_sensitivity(self, sample_data):
        """测试参数敏感性"""
        
        price_data, macro_data = sample_data
        
        # 测试不同的max_daily_change参数
        for max_change in [0.05, 0.10, 0.20]:
            params = StrategyParams(
                sigmoid_slope=2.0,
                position_smooth_alpha=0.6,
                max_daily_change=max_change,
                dead_zone_threshold=0.02,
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
                }
            )
            
            # 生成信号
            signal_generator = SignalGenerator(params)
            signals = signal_generator.generate_signals(price_data, macro_data)
            
            # 计算情绪核
            emotion_kernel = EmotionKernel(params)
            emotion_score = emotion_kernel.calculate_emotion_score(price_data)
            
            # 应用执行约束
            executor = PositionExecutor(params)
            final_position = executor.apply_execution_constraints(
                signals.get_column('base_position'),
                emotion_score,
                price_data
            )
            
            # 验证参数影响
            position_changes = final_position.diff().abs()
            max_actual_change = position_changes.max()
            
            assert max_actual_change <= max_change + 1e-6, f"参数 {max_change} 未生效: {max_actual_change:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
