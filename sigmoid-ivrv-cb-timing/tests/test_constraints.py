"""
执行约束测试

验证四重保护机制的正确性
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
from executor import PositionExecutor, RiskManager, PositionAnalyzer


class TestConstraints:
    """执行约束测试类"""
    
    @pytest.fixture
    def sample_price_data(self):
        """创建样本价格数据"""
        
        dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
        np.random.seed(42)
        
        # 模拟价格数据
        returns = np.random.normal(0.001, 0.02, len(dates))
        prices = 100 * np.cumprod(1 + returns)
        
        return pl.DataFrame({
            'date': dates,
            'open': prices * (1 + np.random.normal(0, 0.001, len(dates))),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))),
            'close': prices,
            'volume': np.random.randint(1000, 10000, len(dates))
        })
    
    @pytest.fixture
    def strategy_params(self):
        """创建策略参数"""
        
        return StrategyParams(
            position_smooth_alpha=0.6,
            max_daily_change=0.10,
            dead_zone_threshold=0.02,
            circuit_breaker_threshold=2.0,
            lockdown_position=0.1,
            recovery_days=5,
            cost_bps=2.0
        )
    
    def test_ewma_smoothing(self, sample_price_data, strategy_params):
        """测试EWMA平滑处理"""
        
        # 创建有噪声的仓位信号
        np.random.seed(42)
        noisy_positions = pl.Series("position", 
            [0.5 + 0.1 * np.sin(i/10) + 0.05 * np.random.normal() 
             for i in range(len(sample_price_data))])
        
        executor = PositionExecutor(strategy_params)
        smoothed_positions = executor._apply_smoothing(noisy_positions)
        
        # 验证平滑效果
        original_std = noisy_positions.std()
        smoothed_std = smoothed_positions.std()
        
        assert smoothed_std < original_std, "EWMA平滑未生效"
        assert smoothed_std > 0, "平滑后不应为常数"
        
        # 验证平滑后的边界
        assert smoothed_positions.min() >= 0, "平滑后仓位不应为负"
        assert smoothed_positions.max() <= 1, "平滑后仓位不应超过100%"
    
    def test_daily_change_limit(self, sample_price_data, strategy_params):
        """测试单日变动上限"""
        
        # 创建极端变动的仓位信号
        extreme_positions = pl.Series("position", [0.0, 0.8, 0.2, 0.9, 0.1, 0.7])
        
        executor = PositionExecutor(strategy_params)
        constrained_positions = executor._apply_daily_change_limit(extreme_positions)
        
        # 验证变动限制
        position_changes = constrained_positions.diff().abs()
        max_change = position_changes.max()
        
        assert max_change <= strategy_params.max_daily_change + 1e-6, f"单日变动超过限制: {max_change:.4f}"
        
        # 验证约束后的边界
        assert constrained_positions.min() >= 0, "约束后仓位不应为负"
        assert constrained_positions.max() <= 1, "约束后仓位不应超过100%"
    
    def test_dead_zone_filter(self, sample_price_data, strategy_params):
        """测试死区过滤"""
        
        # 创建微小变动的仓位信号
        small_changes = pl.Series("position", [0.5, 0.51, 0.52, 0.51, 0.53, 0.52])
        
        executor = PositionExecutor(strategy_params)
        filtered_positions = executor._apply_dead_zone_filter(small_changes)
        
        # 验证死区过滤效果
        position_changes = filtered_positions.diff().abs()
        small_changes_count = (position_changes < strategy_params.dead_zone_threshold).sum()
        
        assert small_changes_count == 0, "死区过滤未生效，存在小于阈值的变动"
        
        # 验证过滤后的连续性
        assert len(filtered_positions) == len(small_changes), "过滤后长度不应改变"
    
    def test_circuit_breaker_trigger(self, sample_price_data, strategy_params):
        """测试断路器触发"""
        
        # 创建高风险的价格数据
        high_risk_data = sample_price_data.clone()
        high_risk_data = high_risk_data.with_columns([
            pl.col('close') * (1 + 0.1 * np.random.normal(0, 1, len(high_risk_data)))
        ])
        
        executor = PositionExecutor(strategy_params)
        
        # 计算风险指标
        risk_metrics = executor._calculate_risk_metrics(high_risk_data)
        
        # 验证风险指标计算
        assert 'volatility_zscore' in risk_metrics
        assert 'max_drawdown' in risk_metrics
        assert 'current_volatility' in risk_metrics
        
        # 验证断路器触发条件
        should_trigger = executor._should_trigger_circuit_breaker(risk_metrics)
        assert isinstance(should_trigger, bool), "断路器触发判断应返回布尔值"
    
    def test_circuit_breaker_logic(self, sample_price_data, strategy_params):
        """测试断路器逻辑"""
        
        # 创建仓位信号
        positions = pl.Series("position", [0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        
        executor = PositionExecutor(strategy_params)
        
        # 手动激活断路器
        executor._activate_circuit_breaker()
        assert executor.circuit_breaker_active, "断路器未正确激活"
        
        # 应用断路器逻辑
        circuit_positions = executor._apply_circuit_breaker_logic(positions)
        
        # 验证断路器效果
        assert len(circuit_positions) == len(positions), "断路器不应改变长度"
        
        # 验证锁定仓位
        expected_locked = strategy_params.lockdown_position
        actual_locked = circuit_positions.mean()
        
        # 允许一定的误差
        assert abs(actual_locked - expected_locked) < 0.1, f"断路器锁定仓位不正确: {actual_locked:.3f} vs {expected_locked:.3f}"
    
    def test_circuit_breaker_recovery(self, sample_price_data, strategy_params):
        """测试断路器恢复"""
        
        executor = PositionExecutor(strategy_params)
        
        # 激活断路器
        executor._activate_circuit_breaker()
        executor.circuit_breaker_start_date = datetime.now() - timedelta(days=10)
        executor.recovery_days_elapsed = 10
        
        # 验证恢复逻辑
        executor._deactivate_circuit_breaker()
        assert not executor.circuit_breaker_active, "断路器未正确解除"
        assert executor.circuit_breaker_start_date is None, "断路器开始时间未重置"
        assert executor.recovery_days_elapsed == 0, "恢复天数未重置"
    
    def test_risk_metrics_calculation(self, sample_price_data, strategy_params):
        """测试风险指标计算"""
        
        risk_manager = RiskManager(strategy_params)
        
        # 创建收益率序列
        returns = pl.Series("returns", np.random.normal(0.001, 0.02, 100))
        
        # 测试VaR计算
        var_5pct = risk_manager.calculate_var(returns, 0.05)
        assert var_5pct <= 0, "VaR应为负值"
        assert not np.isnan(var_5pct), "VaR不应为NaN"
        
        # 测试期望损失计算
        es_5pct = risk_manager.calculate_expected_shortfall(returns, 0.05)
        assert es_5pct <= 0, "期望损失应为负值"
        assert not np.isnan(es_5pct), "期望损失不应为NaN"
        
        # 测试最大回撤计算
        max_dd = risk_manager.calculate_max_drawdown(returns)
        assert max_dd <= 0, "最大回撤应为负值"
        assert not np.isnan(max_dd), "最大回撤不应为NaN"
        
        # 测试夏普比率计算
        sharpe = risk_manager.calculate_sharpe_ratio(returns)
        assert not np.isnan(sharpe), "夏普比率不应为NaN"
        
        # 测试索提诺比率计算
        sortino = risk_manager.calculate_sortino_ratio(returns)
        assert not np.isnan(sortino), "索提诺比率不应为NaN"
        
        # 测试卡玛比率计算
        calmar = risk_manager.calculate_calmar_ratio(returns)
        assert not np.isnan(calmar), "卡玛比率不应为NaN"
    
    def test_position_analysis(self, sample_price_data, strategy_params):
        """测试仓位分析"""
        
        analyzer = PositionAnalyzer()
        
        # 创建仓位序列
        positions = pl.Series("position", [0.5, 0.6, 0.7, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        
        # 测试仓位变化分析
        change_analysis = analyzer.analyze_position_changes(positions)
        
        assert 'total_changes' in change_analysis
        assert 'avg_change' in change_analysis
        assert 'max_change' in change_analysis
        assert 'positive_changes' in change_analysis
        assert 'negative_changes' in change_analysis
        
        # 验证分析结果的合理性
        assert change_analysis['total_changes'] >= 0, "总变化数不应为负"
        assert change_analysis['avg_change'] >= 0, "平均变化不应为负"
        assert change_analysis['max_change'] >= 0, "最大变化不应为负"
        
        # 测试仓位分布分析
        distribution_analysis = analyzer.analyze_position_distribution(positions)
        
        assert 'mean' in distribution_analysis
        assert 'std' in distribution_analysis
        assert 'min' in distribution_analysis
        assert 'max' in distribution_analysis
        assert 'median' in distribution_analysis
        
        # 验证分布统计的合理性
        assert distribution_analysis['min'] >= 0, "最小仓位不应为负"
        assert distribution_analysis['max'] <= 1, "最大仓位不应超过100%"
        assert distribution_analysis['mean'] >= 0, "平均仓位不应为负"
        assert distribution_analysis['mean'] <= 1, "平均仓位不应超过100%"
        
        # 测试仓位持续性分析
        persistence_analysis = analyzer.analyze_position_persistence(positions)
        
        assert 'change_frequency' in persistence_analysis
        assert 'avg_holding_period' in persistence_analysis
        assert 'max_holding_period' in persistence_analysis
        assert 'min_holding_period' in persistence_analysis
        
        # 验证持续性统计的合理性
        assert 0 <= persistence_analysis['change_frequency'] <= 1, "变化频率应在[0,1]范围内"
        assert persistence_analysis['avg_holding_period'] >= 0, "平均持仓期不应为负"
        assert persistence_analysis['max_holding_period'] >= 0, "最大持仓期不应为负"
        assert persistence_analysis['min_holding_period'] >= 0, "最小持仓期不应为负"
    
    def test_execution_summary(self, sample_price_data, strategy_params):
        """测试执行摘要"""
        
        # 创建原始和最终仓位
        original_positions = pl.Series("original", [0.5, 0.6, 0.7, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        final_positions = pl.Series("final", [0.5, 0.55, 0.6, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35])
        
        executor = PositionExecutor(strategy_params)
        summary = executor.get_execution_summary(original_positions, final_positions)
        
        # 验证摘要结构
        assert 'original_stats' in summary
        assert 'final_stats' in summary
        assert 'execution_metrics' in summary
        
        # 验证统计信息
        for stats_key in ['mean', 'std', 'min', 'max']:
            assert stats_key in summary['original_stats']
            assert stats_key in summary['final_stats']
        
        # 验证执行指标
        execution_metrics = summary['execution_metrics']
        assert 'avg_daily_change' in execution_metrics
        assert 'max_daily_change' in execution_metrics
        assert 'position_stability' in execution_metrics
        assert 'circuit_breaker_triggered' in execution_metrics
        
        # 验证指标合理性
        assert execution_metrics['avg_daily_change'] >= 0, "平均日变化不应为负"
        assert execution_metrics['max_daily_change'] >= 0, "最大日变化不应为负"
        assert isinstance(execution_metrics['circuit_breaker_triggered'], bool), "断路器状态应为布尔值"
    
    def test_constraint_interaction(self, sample_price_data, strategy_params):
        """测试约束交互"""
        
        # 创建复杂的仓位信号
        complex_positions = pl.Series("position", 
            [0.5, 0.8, 0.2, 0.9, 0.1, 0.7, 0.3, 0.6, 0.4, 0.5])
        
        executor = PositionExecutor(strategy_params)
        
        # 应用所有约束
        final_positions = executor.apply_execution_constraints(
            complex_positions, 
            pl.Series("emotion", [0.8] * len(complex_positions)),
            sample_price_data
        )
        
        # 验证最终结果的合理性
        assert final_positions.min() >= 0, "最终仓位不应为负"
        assert final_positions.max() <= 1, "最终仓位不应超过100%"
        assert not final_positions.is_null().any(), "最终仓位不应包含NaN值"
        
        # 验证约束效果
        position_changes = final_positions.diff().abs()
        max_change = position_changes.max()
        
        assert max_change <= strategy_params.max_daily_change + 1e-6, f"约束未生效: {max_change:.4f}"
        
        # 验证平滑效果
        original_std = complex_positions.std()
        final_std = final_positions.std()
        
        # 平滑后标准差应该减小
        assert final_std <= original_std, "平滑效果未生效"
    
    def test_edge_cases(self, sample_price_data, strategy_params):
        """测试边界情况"""
        
        executor = PositionExecutor(strategy_params)
        
        # 测试空序列
        empty_positions = pl.Series("position", [])
        try:
            result = executor.apply_execution_constraints(
                empty_positions, 
                pl.Series("emotion", []),
                sample_price_data
            )
            assert len(result) == 0, "空序列处理不正确"
        except Exception as e:
            # 空序列可能引发异常，这是可以接受的
            assert "empty" in str(e).lower() or "length" in str(e).lower()
        
        # 测试常数序列
        constant_positions = pl.Series("position", [0.5] * 10)
        result = executor.apply_execution_constraints(
            constant_positions,
            pl.Series("emotion", [0.8] * 10),
            sample_price_data
        )
        
        assert len(result) == 10, "常数序列长度应保持不变"
        assert result.std() < 1e-10, "常数序列不应有变化"
        
        # 测试极值序列
        extreme_positions = pl.Series("position", [0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        result = executor.apply_execution_constraints(
            extreme_positions,
            pl.Series("emotion", [0.8] * 6),
            sample_price_data
        )
        
        assert result.min() >= 0, "极值序列处理结果不应为负"
        assert result.max() <= 1, "极值序列处理结果不应超过100%"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
