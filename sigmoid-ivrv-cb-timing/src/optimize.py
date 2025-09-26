"""
Walk-Forward 优化器

实现：
1. 参数空间定义
2. Walk-Forward 滚动重训练
3. Optuna 多目标优化
4. 稳健性验证
5. 参数敏感性分析
"""

import logging
import numpy as np
import polars as pl
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
import json
import pickle
from pathlib import Path

try:
    import optuna
    from optuna.pruners import HyperbandPruner, MedianPruner
    from optuna.samplers import TPESampler, CmaEsSampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logging.warning("optuna not available, using alternative optimization")

from .utils import StrategyParams, load_config, save_results


class ParameterSpace:
    """参数搜索空间定义"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    # 第一阶段：核心参数
    core_params = {
        # 主因子权重
        'equity_weight': (0.1, 0.5, 'float'),
        'rate_weight': (0.1, 0.4, 'float'),
        'credit_weight': (0.05, 0.3, 'float'),
        'valuation_weight': (0.05, 0.3, 'float'),
        'fund_flow_weight': (0.05, 0.2, 'float'),
        
        # 关键执行参数
        'sigmoid_slope': (0.5, 8.0, 'float'),
        'position_smooth_alpha': (0.3, 0.8, 'float'),
        'max_daily_change': (0.05, 0.20, 'float'),
        
        # 情绪核参数
        'spike_penalty_alpha': (0.1, 0.6, 'float'),
        'risk_aversion_beta': (0.3, 1.2, 'float'),
        'emotion_smooth_window': (5, 30, 'int')
    }
    
    # 第二阶段：因子参数
    factor_params = {
        'trend_window': (10, 60, 'int'),
        'trend_halflife': (3, 30, 'int'),
        'vol_window': (10, 60, 'int'),
        'rate_momentum_window': (10, 60, 'int'),
        'breadth_window': (10, 60, 'int')
    }
    
    # 第三阶段：子因子权重（可选）
    sub_weight_params = {
        'equity_trend_weight': (0.3, 0.7, 'float'),
        'equity_breadth_weight': (0.1, 0.5, 'float'),
        'rate_slope_weight': (0.3, 0.7, 'float'),
        'credit_spread_weight': (0.3, 0.7, 'float')
    }
    
    # 第四阶段：数据预处理
    preprocessing_params = {
        'hampel_window': (10, 50, 'int'),
        'hampel_sigma': (2, 5, 'int'),
        'zscore_window': (120, 600, 'int'),
        'winsor_lower': (0.01, 0.05, 'float'),
        'winsor_upper': (0.95, 0.99, 'float')
    }
    
    @classmethod
    def suggest_params(cls, trial: 'optuna.Trial', stage: str = 'core') -> Dict[str, Any]:
        """根据优化阶段建议参数"""
        
        params = {}
        
        if stage == 'core':
            param_dict = cls.core_params
        elif stage == 'factor':
            param_dict = {**cls.core_params, **cls.factor_params}
        elif stage == 'sub_weight':
            param_dict = {**cls.core_params, **cls.sub_weight_params}
        elif stage == 'full':
            param_dict = {**cls.core_params, **cls.factor_params, **cls.sub_weight_params}
        else:
            raise ValueError(f"Unknown stage: {stage}")
        
        for param_name, (low, high, param_type) in param_dict.items():
            if param_type == 'float':
                params[param_name] = trial.suggest_float(param_name, low, high)
            elif param_type == 'int':
                params[param_name] = trial.suggest_int(param_name, low, high)
            elif param_type == 'categorical':
                params[param_name] = trial.suggest_categorical(param_name, [low, high])
        
        return params


class WalkForwardOptimizer:
    """Walk-Forward优化器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.optimization_history = []
        
        if not OPTUNA_AVAILABLE:
            raise ImportError("optuna is required for Walk-Forward optimization")
    
    def split_data(self, start_date: str, end_date: str) -> List[Tuple[str, str, str, str]]:
        """分割训练/测试窗口"""
        
        splits = []
        current_date = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        train_window_days = self.config['optuna']['train_window_days']
        test_window_days = self.config['optuna']['test_window_days']
        refit_frequency_days = self.config['optuna']['refit_frequency_days']
        
        while current_date < end:
            # 训练窗口
            train_start = current_date
            train_end = train_start + timedelta(days=train_window_days)
            
            # 测试窗口
            test_start = train_end
            test_end = test_start + timedelta(days=test_window_days)
            
            if test_end > end:
                break
            
            splits.append((
                train_start.strftime('%Y-%m-%d'),
                train_end.strftime('%Y-%m-%d'),
                test_start.strftime('%Y-%m-%d'),
                test_end.strftime('%Y-%m-%d')
            ))
            
            # 滚动到下一个优化点
            current_date = test_start + timedelta(days=refit_frequency_days)
        
        return splits
    
    def optimize_window(self, train_start: str, train_end: str, 
                       price_data: pl.DataFrame, macro_data: Dict,
                       stage: str = 'core') -> Dict[str, Any]:
        """在单个训练窗口上优化"""
        
        # 过滤训练数据
        train_price = price_data.filter(
            (pl.col('date') >= train_start) & (pl.col('date') <= train_end)
        )
        
        # 创建study
        study = optuna.create_study(
            direction='maximize',
            sampler=self._get_sampler(),
            pruner=self._get_pruner() if self.config['optuna']['use_pruning'] else None
        )
        
        # 定义目标函数
        def objective(trial):
            return self._objective_function(trial, train_price, macro_data, stage)
        
        # 执行优化
        study.optimize(
            objective, 
            n_trials=self.config['optuna']['n_trials'],
            timeout=self.config['optuna']['timeout'],
            n_jobs=self.config['optuna']['n_jobs']
        )
        
        return {
            'best_params': study.best_params,
            'best_score': study.best_value,
            'n_trials': len(study.trials),
            'train_period': (train_start, train_end)
        }
    
    def run_walk_forward(self, start_date: str, end_date: str,
                        price_data: pl.DataFrame, macro_data: Dict,
                        stage: str = 'core') -> Dict[str, Any]:
        """执行完整的Walk-Forward优化"""
        
        splits = self.split_data(start_date, end_date)
        self.logger.info(f"Walk-Forward splits: {len(splits)} windows")
        
        results = {
            'optimization_results': [],
            'oos_performance': [],
            'params_evolution': []
        }
        
        for i, (train_start, train_end, test_start, test_end) in enumerate(splits):
            self.logger.info(f"Window {i+1}/{len(splits)}: Train [{train_start} to {train_end}], Test [{test_start} to {test_end}]")
            
            # 训练期优化
            opt_result = self.optimize_window(train_start, train_end, price_data, macro_data, stage)
            results['optimization_results'].append(opt_result)
            
            # 测试期回测
            test_price = price_data.filter(
                (pl.col('date') >= test_start) & (pl.col('date') <= test_end)
            )
            
            oos_perf = self._backtest_with_params(
                opt_result['best_params'], test_price, macro_data
            )
            results['oos_performance'].append({
                'period': (test_start, test_end),
                'performance': oos_perf
            })
            
            results['params_evolution'].append({
                'window': i,
                'params': opt_result['best_params'],
                'in_sample_score': opt_result['best_score'],
                'out_sample_score': oos_perf['sharpe']
            })
        
        # 汇总统计
        results['summary'] = self._summarize_wf_results(results)
        
        return results
    
    def _objective_function(self, trial: 'optuna.Trial', price_data: pl.DataFrame,
                           macro_data: Dict, stage: str) -> float:
        """优化目标函数"""
        
        # 建议参数
        suggested_params = ParameterSpace.suggest_params(trial, stage)
        
        # 构建StrategyParams
        strategy_params = self._build_strategy_params(suggested_params)
        
        # 执行回测
        try:
            from .signal import SignalGenerator
            from .emotion_kernel import EmotionKernel
            from .executor import PositionExecutor
            from .backtester import VectorBTBacktester
            
            # 生成信号
            signal_generator = SignalGenerator(strategy_params)
            signals = signal_generator.generate_signals(price_data, macro_data)
            
            # 情绪核
            emotion_kernel = EmotionKernel(strategy_params)
            emotion_score = emotion_kernel.calculate_emotion_score(price_data)
            
            # 执行约束
            executor = PositionExecutor(strategy_params)
            final_position = executor.apply_execution_constraints(
                signals.get_column('base_position'), emotion_score, price_data
            )
            
            # 更新信号
            signals = signals.with_columns([
                pl.Series('emotion_score', emotion_score),
                pl.Series('final_position', final_position)
            ])
            
            # 回测
            backtester = VectorBTBacktester(strategy_params)
            portfolio = backtester.run_backtest(price_data, signals)
            
            # 计算目标分数
            score = self._calculate_objective(portfolio, signals, strategy_params)
            
            return score
            
        except Exception as e:
            self.logger.warning(f"Trial failed: {e}")
            return -999.0
    
    def _calculate_objective(self, portfolio: Any, signals: pl.DataFrame, params: StrategyParams) -> float:
        """计算优化目标分数"""
        
        try:
            if hasattr(portfolio, 'returns'):
                returns = portfolio.returns()
            else:
                returns = portfolio['returns']
            
            if len(returns) == 0 or returns.std() == 0:
                return -999.0
            
            # 计算基础指标
            sharpe = returns.mean() / returns.std() * np.sqrt(252)
            max_dd = abs(returns.cumsum().cummax() - returns.cumsum()).max()
            
            # 计算换手率
            position_changes = signals.get_column('final_position').diff().abs()
            turnover = position_changes.mean() * 252
            
            # 计算稳定性
            rolling_sharpe = returns.rolling(60).apply(
                lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
            )
            stability = -rolling_sharpe.std()  # 负数表示越稳定越好
            
            # 多目标评分
            weights = self.config['optuna']['multi_obj_weights']
            score = (
                sharpe * weights['sharpe'] +
                max_dd * weights['max_drawdown'] +  # 已经是负权重
                turnover * weights['turnover'] +
                stability * weights['stability']
            )
            
            return score
            
        except Exception as e:
            self.logger.warning(f"Objective calculation failed: {e}")
            return -999.0
    
    def _build_strategy_params(self, suggested_params: Dict[str, Any]) -> StrategyParams:
        """从建议参数构建StrategyParams对象"""
        
        # 提取主因子权重
        main_weights = {}
        if 'equity_weight' in suggested_params:
            total = (suggested_params.get('equity_weight', 0.3) +
                    suggested_params.get('rate_weight', 0.25) +
                    suggested_params.get('credit_weight', 0.2) +
                    suggested_params.get('valuation_weight', 0.15) +
                    suggested_params.get('fund_flow_weight', 0.1))
            
            main_weights = {
                'equity': suggested_params['equity_weight'] / total,
                'rate': suggested_params['rate_weight'] / total,
                'credit': suggested_params['credit_weight'] / total,
                'valuation': suggested_params['valuation_weight'] / total,
                'fund_flow': suggested_params['fund_flow_weight'] / total
            }
        
        # 构建参数对象
        params = StrategyParams(
            sigmoid_slope=suggested_params.get('sigmoid_slope', 2.0),
            position_smooth_alpha=suggested_params.get('position_smooth_alpha', 0.6),
            max_daily_change=suggested_params.get('max_daily_change', 0.10),
            spike_penalty_alpha=suggested_params.get('spike_penalty_alpha', 0.3),
            risk_aversion_beta=suggested_params.get('risk_aversion_beta', 0.8),
            emotion_smooth_window=suggested_params.get('emotion_smooth_window', 10),
            trend_window=suggested_params.get('trend_window', 20),
            trend_halflife=suggested_params.get('trend_halflife', 10),
            vol_window=suggested_params.get('vol_window', 20),
            rate_momentum_window=suggested_params.get('rate_momentum_window', 20),
            breadth_window=suggested_params.get('breadth_window', 20),
            main_factor_weights=main_weights if main_weights else None
        )
        
        return params
    
    def _backtest_with_params(self, params: Dict[str, Any], price_data: pl.DataFrame,
                              macro_data: Dict) -> Dict[str, float]:
        """使用给定参数执行回测"""
        
        strategy_params = self._build_strategy_params(params)
        
        try:
            from .signal import SignalGenerator
            from .emotion_kernel import EmotionKernel
            from .executor import PositionExecutor
            from .backtester import VectorBTBacktester
            
            # 生成信号
            signal_generator = SignalGenerator(strategy_params)
            signals = signal_generator.generate_signals(price_data, macro_data)
            
            # 情绪核
            emotion_kernel = EmotionKernel(strategy_params)
            emotion_score = emotion_kernel.calculate_emotion_score(price_data)
            
            # 执行约束
            executor = PositionExecutor(strategy_params)
            final_position = executor.apply_execution_constraints(
                signals.get_column('base_position'), emotion_score, price_data
            )
            
            # 更新信号
            signals = signals.with_columns([
                pl.Series('emotion_score', emotion_score),
                pl.Series('final_position', final_position)
            ])
            
            # 回测
            backtester = VectorBTBacktester(strategy_params)
            portfolio = backtester.run_backtest(price_data, signals)
            
            # 计算性能指标
            metrics = backtester.calculate_metrics(portfolio)
            
            return {
                'sharpe': metrics.get('sharpe_ratio', 0),
                'max_drawdown': metrics.get('max_drawdown', 0),
                'total_return': metrics.get('total_return', 0),
                'annual_return': metrics.get('annual_return', 0)
            }
            
        except Exception as e:
            self.logger.warning(f"Backtest failed: {e}")
            return {
                'sharpe': 0,
                'max_drawdown': 0,
                'total_return': 0,
                'annual_return': 0
            }
    
    def _get_sampler(self):
        """获取采样器"""
        sampler_type = self.config['optuna']['sampler']
        if sampler_type == 'tpe':
            return TPESampler(seed=42, n_startup_trials=20, multivariate=True)
        elif sampler_type == 'cmaes':
            return CmaEsSampler(seed=42)
        else:
            return TPESampler(seed=42)
    
    def _get_pruner(self):
        """获取剪枝器"""
        pruner_type = self.config['optuna']['pruner']
        if pruner_type == 'hyperband':
            return HyperbandPruner(min_resource=50, max_resource=500, reduction_factor=3)
        else:
            return MedianPruner(n_startup_trials=10, n_warmup_steps=20)
    
    def _summarize_wf_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """汇总Walk-Forward结果"""
        
        oos_sharpes = [perf['performance']['sharpe'] for perf in results['oos_performance']]
        oos_returns = [perf['performance']['total_return'] for perf in results['oos_performance']]
        
        return {
            'avg_oos_sharpe': np.mean(oos_sharpes),
            'std_oos_sharpe': np.std(oos_sharpes),
            'min_oos_sharpe': np.min(oos_sharpes),
            'max_oos_sharpe': np.max(oos_sharpes),
            'avg_oos_return': np.mean(oos_returns),
            'total_windows': len(results['oos_performance']),
            'param_stability': self._calculate_param_stability(results['params_evolution'])
        }
    
    def _calculate_param_stability(self, param_evolution: List[Dict[str, Any]]) -> float:
        """计算参数稳定性"""
        
        if len(param_evolution) < 2:
            return 1.0
        
        # 提取关键参数的变化
        param_names = ['sigmoid_slope', 'position_smooth_alpha', 'max_daily_change']
        changes = []
        
        for param_name in param_names:
            values = [pe['params'].get(param_name, 0) for pe in param_evolution]
            if len(values) > 1:
                pct_changes = [abs(values[i] - values[i-1]) / (values[i-1] + 1e-8) 
                              for i in range(1, len(values))]
                changes.extend(pct_changes)
        
        # 平均变化率（越小越稳定）
        return 1.0 / (1.0 + np.mean(changes)) if changes else 1.0


class ParameterOptimizer:
    """参数优化器 - 基于Optuna"""
    
    def __init__(self, price_data: pl.DataFrame, macro_data: Dict[str, pl.DataFrame], config: Dict[str, Any]):
        self.price_data = price_data
        self.macro_data = macro_data
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        if not OPTUNA_AVAILABLE:
            raise ImportError("optuna is required for parameter optimization")
    
    def objective(self, trial: 'optuna.Trial') -> float:
        """优化目标函数"""
        
        # 定义参数搜索空间
        suggested_params = ParameterSpace.suggest_params(trial, 'core')
        
        # 构建StrategyParams
        strategy_params = self._build_strategy_params(suggested_params)
        
        try:
            from .signal import SignalGenerator
            from .emotion_kernel import EmotionKernel
            from .executor import PositionExecutor
            from .backtester import VectorBTBacktester
            
            # 生成信号
            signal_generator = SignalGenerator(strategy_params)
            signals = signal_generator.generate_signals(self.price_data, self.macro_data)
            
            # 情绪核
            emotion_kernel = EmotionKernel(strategy_params)
            emotion_score = emotion_kernel.calculate_emotion_score(self.price_data)
            
            # 执行约束
            executor = PositionExecutor(strategy_params)
            final_position = executor.apply_execution_constraints(
                signals.get_column('base_position'), emotion_score, self.price_data
            )
            
            # 更新信号
            signals = signals.with_columns([
                pl.Series('emotion_score', emotion_score),
                pl.Series('final_position', final_position)
            ])
            
            # 回测
            backtester = VectorBTBacktester(strategy_params)
            portfolio = backtester.run_backtest(self.price_data, signals)
            
            # 计算目标函数 (风险调整收益)
            metrics = backtester.calculate_metrics(portfolio)
            sharpe_ratio = metrics.get('sharpe_ratio', 0)
            max_dd = metrics.get('max_drawdown', 0)
            
            # 综合评分: 夏普比率 - 回撤惩罚
            score = sharpe_ratio - max_dd * 2
            return score
            
        except Exception as e:
            self.logger.warning(f"Optimization trial failed: {e}")
            return -999
    
    def optimize(self, n_trials: int = None, timeout: int = None) -> 'optuna.Study':
        """执行参数优化"""
        
        n_trials = n_trials or self.config['optuna']['n_trials']
        timeout = timeout or self.config['optuna']['timeout']
        
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner() if self.config['optuna']['use_pruning'] else None
        )
        
        study.optimize(self.objective, n_trials=n_trials, timeout=timeout)
        
        return study
    
    def _build_strategy_params(self, suggested_params: Dict[str, Any]) -> StrategyParams:
        """从建议参数构建StrategyParams对象"""
        
        # 提取主因子权重
        main_weights = {}
        if 'equity_weight' in suggested_params:
            total = (suggested_params.get('equity_weight', 0.3) +
                    suggested_params.get('rate_weight', 0.25) +
                    suggested_params.get('credit_weight', 0.2) +
                    suggested_params.get('valuation_weight', 0.15) +
                    suggested_params.get('fund_flow_weight', 0.1))
            
            main_weights = {
                'equity': suggested_params['equity_weight'] / total,
                'rate': suggested_params['rate_weight'] / total,
                'credit': suggested_params['credit_weight'] / total,
                'valuation': suggested_params['valuation_weight'] / total,
                'fund_flow': suggested_params['fund_flow_weight'] / total
            }
        
        # 构建参数对象
        params = StrategyParams(
            sigmoid_slope=suggested_params.get('sigmoid_slope', 2.0),
            position_smooth_alpha=suggested_params.get('position_smooth_alpha', 0.6),
            max_daily_change=suggested_params.get('max_daily_change', 0.10),
            spike_penalty_alpha=suggested_params.get('spike_penalty_alpha', 0.3),
            risk_aversion_beta=suggested_params.get('risk_aversion_beta', 0.8),
            emotion_smooth_window=suggested_params.get('emotion_smooth_window', 10),
            main_factor_weights=main_weights if main_weights else None
        )
        
        return params


class RobustnessValidator:
    """稳健性验证器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def sensitivity_analysis(self, best_params: Dict[str, Any], 
                           price_data: pl.DataFrame, macro_data: Dict[str, pl.DataFrame]) -> Dict[str, Any]:
        """参数敏感性分析"""
        
        sensitivity_results = {}
        perturbation_ratio = self.config['optuna']['perturbation_ratio']
        
        for param_name, param_value in best_params.items():
            if isinstance(param_value, (int, float)):
                # 扰动参数
                perturbed_scores = []
                perturbations = np.linspace(
                    param_value * (1 - perturbation_ratio),
                    param_value * (1 + perturbation_ratio),
                    10
                )
                
                for perturbed_value in perturbations:
                    test_params = best_params.copy()
                    test_params[param_name] = perturbed_value
                    
                    try:
                        perf = self._backtest_with_params(test_params, price_data, macro_data)
                        perturbed_scores.append(perf['sharpe'])
                    except Exception as e:
                        self.logger.warning(f"Sensitivity test failed for {param_name}: {e}")
                        perturbed_scores.append(0)
                
                sensitivity_results[param_name] = {
                    'perturbations': perturbations.tolist(),
                    'scores': perturbed_scores,
                    'sensitivity': np.std(perturbed_scores)  # 标准差衡量敏感度
                }
        
        return sensitivity_results
    
    def monte_carlo_validation(self, best_params: Dict[str, Any], 
                              price_data: pl.DataFrame, macro_data: Dict[str, pl.DataFrame]) -> Dict[str, Any]:
        """蒙特卡洛验证"""
        
        mc_scores = []
        monte_carlo_runs = self.config['optuna']['monte_carlo_runs']
        perturbation_ratio = self.config['optuna']['perturbation_ratio']
        
        for i in range(monte_carlo_runs):
            # 随机扰动参数
            perturbed_params = {}
            for k, v in best_params.items():
                if isinstance(v, (int, float)):
                    noise = np.random.normal(0, perturbation_ratio * abs(v))
                    perturbed_params[k] = v + noise
                else:
                    perturbed_params[k] = v
            
            # 回测
            try:
                perf = self._backtest_with_params(perturbed_params, price_data, macro_data)
                mc_scores.append(perf['sharpe'])
            except Exception as e:
                self.logger.warning(f"Monte Carlo trial {i} failed: {e}")
                mc_scores.append(0)
        
        return {
            'mean_score': np.mean(mc_scores),
            'std_score': np.std(mc_scores),
            'min_score': np.min(mc_scores),
            'max_score': np.max(mc_scores),
            'scores_distribution': mc_scores
        }
    
    def _backtest_with_params(self, params: Dict[str, Any], price_data: pl.DataFrame,
                              macro_data: Dict[str, pl.DataFrame]) -> Dict[str, float]:
        """使用给定参数执行回测"""
        
        try:
            from .signal import SignalGenerator
            from .emotion_kernel import EmotionKernel
            from .executor import PositionExecutor
            from .backtester import VectorBTBacktester
            
            # 构建参数对象
            strategy_params = self._build_strategy_params(params)
            
            # 生成信号
            signal_generator = SignalGenerator(strategy_params)
            signals = signal_generator.generate_signals(price_data, macro_data)
            
            # 情绪核
            emotion_kernel = EmotionKernel(strategy_params)
            emotion_score = emotion_kernel.calculate_emotion_score(price_data)
            
            # 执行约束
            executor = PositionExecutor(strategy_params)
            final_position = executor.apply_execution_constraints(
                signals.get_column('base_position'), emotion_score, price_data
            )
            
            # 更新信号
            signals = signals.with_columns([
                pl.Series('emotion_score', emotion_score),
                pl.Series('final_position', final_position)
            ])
            
            # 回测
            backtester = VectorBTBacktester(strategy_params)
            portfolio = backtester.run_backtest(price_data, signals)
            
            # 计算性能指标
            metrics = backtester.calculate_metrics(portfolio)
            
            return {
                'sharpe': metrics.get('sharpe_ratio', 0),
                'max_drawdown': metrics.get('max_drawdown', 0),
                'total_return': metrics.get('total_return', 0)
            }
            
        except Exception as e:
            self.logger.warning(f"Backtest failed: {e}")
            return {
                'sharpe': 0,
                'max_drawdown': 0,
                'total_return': 0
            }
    
    def _build_strategy_params(self, suggested_params: Dict[str, Any]) -> StrategyParams:
        """从建议参数构建StrategyParams对象"""
        
        # 提取主因子权重
        main_weights = {}
        if 'equity_weight' in suggested_params:
            total = (suggested_params.get('equity_weight', 0.3) +
                    suggested_params.get('rate_weight', 0.25) +
                    suggested_params.get('credit_weight', 0.2) +
                    suggested_params.get('valuation_weight', 0.15) +
                    suggested_params.get('fund_flow_weight', 0.1))
            
            main_weights = {
                'equity': suggested_params['equity_weight'] / total,
                'rate': suggested_params['rate_weight'] / total,
                'credit': suggested_params['credit_weight'] / total,
                'valuation': suggested_params['valuation_weight'] / total,
                'fund_flow': suggested_params['fund_flow_weight'] / total
            }
        
        # 构建参数对象
        params = StrategyParams(
            sigmoid_slope=suggested_params.get('sigmoid_slope', 2.0),
            position_smooth_alpha=suggested_params.get('position_smooth_alpha', 0.6),
            max_daily_change=suggested_params.get('max_daily_change', 0.10),
            spike_penalty_alpha=suggested_params.get('spike_penalty_alpha', 0.3),
            risk_aversion_beta=suggested_params.get('risk_aversion_beta', 0.8),
            emotion_smooth_window=suggested_params.get('emotion_smooth_window', 10),
            main_factor_weights=main_weights if main_weights else None
        )
        
        return params
