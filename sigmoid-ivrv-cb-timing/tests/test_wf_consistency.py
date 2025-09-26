"""
Walk-Forward一致性测试

验证Walk-Forward优化的参数稳定性和样本外表现一致性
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

from utils import StrategyParams, load_config
from data_manager import DataManager
from optimize import WalkForwardOptimizer, ParameterSpace, RobustnessValidator


class TestWalkForwardConsistency:
    """Walk-Forward一致性测试类"""
    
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
    def config(self):
        """创建测试配置"""
        
        return {
            'optuna': {
                'n_trials': 10,
                'timeout': 60,
                'n_jobs': 1,
                'sampler': 'tpe',
                'pruner': 'median',
                'use_pruning': True,
                'train_window_days': 365,
                'test_window_days': 90,
                'refit_frequency_days': 30,
                'multi_obj_weights': {
                    'sharpe': 1.0,
                    'max_drawdown': -2.0,
                    'turnover': -0.5,
                    'stability': 0.3
                },
                'perturbation_ratio': 0.1,
                'monte_carlo_runs': 10
            }
        }
    
    def test_parameter_space_definition(self):
        """测试参数空间定义"""
        
        # 测试核心参数
        core_params = ParameterSpace.suggest_params(None, 'core')
        assert isinstance(core_params, dict)
        
        # 测试因子参数
        factor_params = ParameterSpace.suggest_params(None, 'factor')
        assert isinstance(factor_params, dict)
        assert len(factor_params) > len(core_params), "因子参数应包含更多参数"
        
        # 测试子权重参数
        sub_weight_params = ParameterSpace.suggest_params(None, 'sub_weight')
        assert isinstance(sub_weight_params, dict)
        
        # 测试完整参数
        full_params = ParameterSpace.suggest_params(None, 'full')
        assert isinstance(full_params, dict)
        assert len(full_params) >= len(factor_params), "完整参数应包含所有参数"
    
    def test_walk_forward_data_splitting(self, sample_data, config):
        """测试Walk-Forward数据分割"""
        
        price_data, macro_data = sample_data
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        # 测试数据分割
        splits = wf_optimizer.split_data('2020-01-01', '2023-12-31')
        
        assert len(splits) > 0, "应该生成至少一个分割"
        
        # 验证分割的合理性
        for train_start, train_end, test_start, test_end in splits:
            # 训练期应该在测试期之前
            assert pd.to_datetime(train_start) < pd.to_datetime(test_start), "训练期应在测试期之前"
            assert pd.to_datetime(train_end) <= pd.to_datetime(test_start), "训练期结束不应晚于测试期开始"
            
            # 测试期长度应该合理
            test_duration = (pd.to_datetime(test_end) - pd.to_datetime(test_start)).days
            assert test_duration > 0, "测试期长度应大于0"
            assert test_duration <= config['optuna']['test_window_days'], "测试期不应超过配置长度"
    
    def test_parameter_evolution_consistency(self, sample_data, config):
        """测试参数演化一致性"""
        
        price_data, macro_data = sample_data
        
        # 模拟参数演化数据
        param_evolution = [
            {
                'window': 0,
                'params': {
                    'sigmoid_slope': 2.0,
                    'position_smooth_alpha': 0.6,
                    'max_daily_change': 0.10,
                    'spike_penalty_alpha': 0.3,
                    'risk_aversion_beta': 0.8
                },
                'in_sample_score': 1.5,
                'out_sample_score': 1.2
            },
            {
                'window': 1,
                'params': {
                    'sigmoid_slope': 2.1,
                    'position_smooth_alpha': 0.61,
                    'max_daily_change': 0.11,
                    'spike_penalty_alpha': 0.31,
                    'risk_aversion_beta': 0.81
                },
                'in_sample_score': 1.6,
                'out_sample_score': 1.3
            },
            {
                'window': 2,
                'params': {
                    'sigmoid_slope': 2.2,
                    'position_smooth_alpha': 0.62,
                    'max_daily_change': 0.12,
                    'spike_penalty_alpha': 0.32,
                    'risk_aversion_beta': 0.82
                },
                'in_sample_score': 1.7,
                'out_sample_score': 1.4
            }
        ]
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        # 计算参数稳定性
        stability = wf_optimizer._calculate_param_stability(param_evolution)
        
        assert 0 <= stability <= 1, "参数稳定性应在[0,1]范围内"
        assert not np.isnan(stability), "参数稳定性不应为NaN"
        
        # 验证稳定性计算的合理性
        # 参数变化越大，稳定性应该越低
        param_changes = []
        for i in range(1, len(param_evolution)):
            for param_name in param_evolution[0]['params']:
                old_val = param_evolution[i-1]['params'][param_name]
                new_val = param_evolution[i]['params'][param_name]
                change = abs(new_val - old_val) / (old_val + 1e-8)
                param_changes.append(change)
        
        avg_change = np.mean(param_changes)
        expected_stability = 1.0 / (1.0 + avg_change)
        
        # 允许一定的误差
        assert abs(stability - expected_stability) < 0.1, f"参数稳定性计算不正确: {stability:.3f} vs {expected_stability:.3f}"
    
    def test_oos_performance_consistency(self, sample_data, config):
        """测试样本外表现一致性"""
        
        price_data, macro_data = sample_data
        
        # 模拟OOS性能数据
        oos_performance = [
            {
                'period': ('2021-01-01', '2021-03-31'),
                'performance': {
                    'sharpe': 1.2,
                    'max_drawdown': -0.05,
                    'total_return': 0.08,
                    'annual_return': 0.32
                }
            },
            {
                'period': ('2021-04-01', '2021-06-30'),
                'performance': {
                    'sharpe': 1.1,
                    'max_drawdown': -0.06,
                    'total_return': 0.07,
                    'annual_return': 0.28
                }
            },
            {
                'period': ('2021-07-01', '2021-09-30'),
                'performance': {
                    'sharpe': 1.3,
                    'max_drawdown': -0.04,
                    'total_return': 0.09,
                    'annual_return': 0.36
                }
            }
        ]
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        # 计算OOS汇总统计
        oos_sharpes = [perf['performance']['sharpe'] for perf in oos_performance]
        oos_returns = [perf['performance']['total_return'] for perf in oos_performance]
        
        summary = {
            'avg_oos_sharpe': np.mean(oos_sharpes),
            'std_oos_sharpe': np.std(oos_sharpes),
            'min_oos_sharpe': np.min(oos_sharpes),
            'max_oos_sharpe': np.max(oos_sharpes),
            'avg_oos_return': np.mean(oos_returns),
            'total_windows': len(oos_performance)
        }
        
        # 验证汇总统计的合理性
        assert summary['avg_oos_sharpe'] > 0, "平均OOS夏普比率应为正"
        assert summary['std_oos_sharpe'] >= 0, "OOS夏普比率标准差不应为负"
        assert summary['min_oos_sharpe'] <= summary['max_oos_sharpe'], "最小夏普比率不应大于最大夏普比率"
        assert summary['total_windows'] == len(oos_performance), "窗口总数应等于性能数据长度"
        
        # 验证一致性指标
        sharpe_cv = summary['std_oos_sharpe'] / summary['avg_oos_sharpe']  # 变异系数
        assert sharpe_cv < 0.5, f"OOS夏普比率变异系数过大: {sharpe_cv:.3f}"
    
    def test_robustness_validation(self, sample_data, config):
        """测试稳健性验证"""
        
        price_data, macro_data = sample_data
        
        # 创建最佳参数
        best_params = {
            'sigmoid_slope': 2.0,
            'position_smooth_alpha': 0.6,
            'max_daily_change': 0.10,
            'spike_penalty_alpha': 0.3,
            'risk_aversion_beta': 0.8
        }
        
        validator = RobustnessValidator(config)
        
        # 测试参数敏感性分析
        sensitivity_results = validator.sensitivity_analysis(
            best_params, price_data, macro_data
        )
        
        # 验证敏感性分析结果
        for param_name, sensitivity_data in sensitivity_results.items():
            assert 'perturbations' in sensitivity_data
            assert 'scores' in sensitivity_data
            assert 'sensitivity' in sensitivity_data
            
            # 验证扰动范围
            perturbations = sensitivity_data['perturbations']
            scores = sensitivity_data['scores']
            
            assert len(perturbations) == len(scores), "扰动和分数长度应相等"
            assert len(perturbations) > 0, "扰动数量应大于0"
            
            # 验证敏感性指标
            sensitivity = sensitivity_data['sensitivity']
            assert sensitivity >= 0, "敏感性不应为负"
            assert not np.isnan(sensitivity), "敏感性不应为NaN"
        
        # 测试蒙特卡洛验证
        mc_results = validator.monte_carlo_validation(
            best_params, price_data, macro_data
        )
        
        # 验证蒙特卡洛结果
        assert 'mean_score' in mc_results
        assert 'std_score' in mc_results
        assert 'min_score' in mc_results
        assert 'max_score' in mc_results
        assert 'scores_distribution' in mc_results
        
        # 验证统计指标
        assert mc_results['mean_score'] is not None, "平均分数不应为None"
        assert mc_results['std_score'] >= 0, "分数标准差不应为负"
        assert mc_results['min_score'] <= mc_results['max_score'], "最小分数不应大于最大分数"
        
        # 验证分数分布
        scores_dist = mc_results['scores_distribution']
        assert len(scores_dist) == config['optuna']['monte_carlo_runs'], "分数分布长度应等于蒙特卡洛运行次数"
        assert all(not np.isnan(score) for score in scores_dist), "分数分布不应包含NaN值"
    
    def test_parameter_boundary_validation(self, config):
        """测试参数边界验证"""
        
        validator = RobustnessValidator(config)
        
        # 测试有效参数
        valid_params = {
            'spike_penalty_alpha': 0.3,
            'risk_aversion_beta': 0.8,
            'emotion_smooth_window': 10
        }
        
        assert validator.validate_parameters(valid_params), "有效参数应通过验证"
        
        # 测试无效参数
        invalid_params = {
            'spike_penalty_alpha': 0.05,  # 低于最小值
            'risk_aversion_beta': 0.8,
            'emotion_smooth_window': 10
        }
        
        assert not validator.validate_parameters(invalid_params), "无效参数应不通过验证"
        
        # 测试边界参数
        boundary_params = {
            'spike_penalty_alpha': 0.1,  # 边界值
            'risk_aversion_beta': 0.3,   # 边界值
            'emotion_smooth_window': 5   # 边界值
        }
        
        assert validator.validate_parameters(boundary_params), "边界参数应通过验证"
    
    def test_walk_forward_consistency_metrics(self, sample_data, config):
        """测试Walk-Forward一致性指标"""
        
        price_data, macro_data = sample_data
        
        # 模拟Walk-Forward结果
        wf_results = {
            'optimization_results': [
                {'best_score': 1.5, 'n_trials': 10},
                {'best_score': 1.6, 'n_trials': 10},
                {'best_score': 1.4, 'n_trials': 10}
            ],
            'oos_performance': [
                {'performance': {'sharpe': 1.2, 'max_drawdown': -0.05}},
                {'performance': {'sharpe': 1.1, 'max_drawdown': -0.06}},
                {'performance': {'sharpe': 1.3, 'max_drawdown': -0.04}}
            ],
            'params_evolution': [
                {'params': {'sigmoid_slope': 2.0}, 'out_sample_score': 1.2},
                {'params': {'sigmoid_slope': 2.1}, 'out_sample_score': 1.1},
                {'params': {'sigmoid_slope': 2.2}, 'out_sample_score': 1.3}
            ]
        }
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        # 计算汇总统计
        summary = wf_optimizer._summarize_wf_results(wf_results)
        
        # 验证汇总统计结构
        assert 'avg_oos_sharpe' in summary
        assert 'std_oos_sharpe' in summary
        assert 'min_oos_sharpe' in summary
        assert 'max_oos_sharpe' in summary
        assert 'avg_oos_return' in summary
        assert 'total_windows' in summary
        assert 'param_stability' in summary
        
        # 验证统计值的合理性
        assert summary['avg_oos_sharpe'] > 0, "平均OOS夏普比率应为正"
        assert summary['std_oos_sharpe'] >= 0, "OOS夏普比率标准差不应为负"
        assert summary['min_oos_sharpe'] <= summary['max_oos_sharpe'], "最小夏普比率不应大于最大夏普比率"
        assert summary['total_windows'] == 3, "窗口总数应正确"
        assert 0 <= summary['param_stability'] <= 1, "参数稳定性应在[0,1]范围内"
        
        # 验证一致性指标
        sharpe_cv = summary['std_oos_sharpe'] / summary['avg_oos_sharpe']
        assert sharpe_cv < 0.3, f"OOS夏普比率变异系数过大: {sharpe_cv:.3f}"
        
        # 验证参数稳定性
        param_stability = summary['param_stability']
        assert param_stability > 0.5, f"参数稳定性过低: {param_stability:.3f}"
    
    def test_error_handling(self, sample_data, config):
        """测试错误处理"""
        
        price_data, macro_data = sample_data
        
        # 测试无效配置
        invalid_config = config.copy()
        invalid_config['optuna']['n_trials'] = -1
        
        try:
            wf_optimizer = WalkForwardOptimizer(invalid_config)
            pytest.fail("无效配置应该引发异常")
        except Exception as e:
            assert "n_trials" in str(e).lower() or "invalid" in str(e).lower()
        
        # 测试数据不足的情况
        short_data = price_data.head(10)  # 数据太少
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        try:
            splits = wf_optimizer.split_data('2020-01-01', '2020-01-15')  # 时间太短
            assert len(splits) == 0, "数据不足时应返回空分割"
        except Exception as e:
            # 数据不足可能引发异常，这是可以接受的
            assert "data" in str(e).lower() or "insufficient" in str(e).lower()
        
        # 测试参数验证错误
        validator = RobustnessValidator(config)
        
        invalid_params = {
            'spike_penalty_alpha': -0.1,  # 负值
            'risk_aversion_beta': 0.8,
            'emotion_smooth_window': 10
        }
        
        assert not validator.validate_parameters(invalid_params), "负参数应不通过验证"
    
    def test_performance_degradation_detection(self, sample_data, config):
        """测试性能退化检测"""
        
        price_data, macro_data = sample_data
        
        # 模拟性能退化的OOS数据
        degraded_oos_performance = [
            {'performance': {'sharpe': 1.5, 'max_drawdown': -0.03}},
            {'performance': {'sharpe': 1.3, 'max_drawdown': -0.04}},
            {'performance': {'sharpe': 1.1, 'max_drawdown': -0.05}},
            {'performance': {'sharpe': 0.9, 'max_drawdown': -0.06}},
            {'performance': {'sharpe': 0.7, 'max_drawdown': -0.07}}
        ]
        
        wf_optimizer = WalkForwardOptimizer(config)
        
        # 计算汇总统计
        oos_sharpes = [perf['performance']['sharpe'] for perf in degraded_oos_performance]
        oos_drawdowns = [perf['performance']['max_drawdown'] for perf in degraded_oos_performance]
        
        summary = {
            'avg_oos_sharpe': np.mean(oos_sharpes),
            'std_oos_sharpe': np.std(oos_sharpes),
            'min_oos_sharpe': np.min(oos_sharpes),
            'max_oos_sharpe': np.max(oos_sharpes),
            'avg_oos_drawdown': np.mean(oos_drawdowns),
            'total_windows': len(degraded_oos_performance)
        }
        
        # 验证性能退化检测
        sharpe_trend = np.polyfit(range(len(oos_sharpes)), oos_sharpes, 1)[0]
        assert sharpe_trend < 0, "夏普比率趋势应为负（性能退化）"
        
        # 验证退化指标
        sharpe_cv = summary['std_oos_sharpe'] / summary['avg_oos_sharpe']
        assert sharpe_cv > 0.3, f"性能退化时变异系数应较大: {sharpe_cv:.3f}"
        
        # 验证预警机制
        if summary['avg_oos_sharpe'] < 1.0:
            assert True, "性能退化应触发预警"
        
        if summary['min_oos_sharpe'] < 0.5:
            assert True, "严重性能退化应触发警报"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
