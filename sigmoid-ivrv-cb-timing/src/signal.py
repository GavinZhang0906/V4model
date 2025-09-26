"""
分层权重合成与Sigmoid映射

实现：
1. 层次化权重结构（主因子权重 + 子因子权重）
2. 分层合成：子因子 → 主因子得分 → 综合得分
3. Sigmoid非线性映射
4. T+1执行约束
"""

import logging
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from scipy.special import expit

from .utils import StrategyParams
from .factors import FactorEngine


class SignalGenerator:
    """信号生成器 - 使用层次化权重结构"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.params.normalize_weights()  # 确保权重归一化
        self.factor_engine = FactorEngine(params)
        self.logger = logging.getLogger(__name__)
        
        # 验证权重结构
        self._validate_weight_structure()
    
    def _validate_weight_structure(self):
        """验证权重结构完整性"""
        
        # 验证主因子权重
        main_factors = ['equity', 'rate', 'credit', 'valuation', 'fund_flow']
        for factor in main_factors:
            if factor not in self.params.main_factor_weights:
                raise ValueError(f"主因子权重中缺失: {factor}")
        
        # 验证子因子权重
        for main_factor in main_factors:
            sub_weights_attr = f"{main_factor}_sub_weights"
            if not hasattr(self.params, sub_weights_attr):
                raise ValueError(f"主因子 {main_factor} 缺少子权重配置")
            
            sub_weights = getattr(self.params, sub_weights_attr)
            if not isinstance(sub_weights, dict) or len(sub_weights) == 0:
                raise ValueError(f"主因子 {main_factor} 子权重配置为空")
    
    def generate_signals(self, price_data: pl.DataFrame, 
                        macro_data: Dict[str, pl.DataFrame]) -> pl.DataFrame:
        """生成交易信号 - 使用层次化权重结构"""
        
        self.logger.info("开始生成交易信号...")
        
        # 计算所有因子（分组返回）
        factor_groups = self.factor_engine.calculate_all_factors(price_data, macro_data)
        
        # 分两步合成：先合成各主因子得分，再加权合成最终得分
        composite_score = self._hierarchical_combine(factor_groups)
        
        # Sigmoid映射得到基础仓位
        base_position = self._sigmoid_mapping(composite_score)
        
        # 构造结果DataFrame
        dates = price_data.get_column("date")
        
        signal_df = pl.DataFrame({
            "date": dates,
            "composite_score": composite_score,
            "base_position": base_position
        })
        
        # T+1执行 - 信号延后一天
        signal_df = signal_df.with_columns([
            pl.col("base_position").shift(1).alias("signal")
        ]).fill_null(0)
        
        self.logger.info("交易信号生成完成")
        return signal_df
    
    def _hierarchical_combine(self, factor_groups: Dict[str, Dict[str, pl.Series]]) -> pl.Series:
        """层次化合成因子"""
        
        self.logger.debug("开始层次化因子合成...")
        
        # 第一步：计算各主因子得分
        main_factor_scores = {}
        
        for main_factor, sub_factors in factor_groups.items():
            sub_weights_attr = f"{main_factor}_sub_weights"
            sub_weights = getattr(self.params, sub_weights_attr)
            
            # 合成该主因子的得分
            main_score = None
            total_weight = 0
            
            for sub_factor_name, sub_factor_series in sub_factors.items():
                if sub_factor_name not in sub_weights:
                    raise ValueError(f"子因子 {sub_factor_name} 未定义权重")
                
                weight = sub_weights[sub_factor_name]
                weighted = sub_factor_series * weight
                
                if main_score is None:
                    main_score = weighted
                else:
                    main_score = main_score + weighted
                
                total_weight += weight
            
            # 归一化主因子得分
            if main_score is not None and total_weight > 0:
                main_score = main_score / total_weight
                main_factor_scores[main_factor] = main_score
        
        # 第二步：加权合成最终综合得分
        composite = None
        total_main_weight = 0
        
        for main_factor, main_score in main_factor_scores.items():
            main_weight = self.params.main_factor_weights[main_factor]
            weighted = main_score * main_weight
            
            if composite is None:
                composite = weighted
            else:
                composite = composite + weighted
            
            total_main_weight += main_weight
        
        # 最终归一化
        if composite is not None and total_main_weight > 0:
            composite = composite / total_main_weight
        
        result = composite.fill_nan(0) if composite is not None else pl.Series("composite", [0] * len(next(iter(next(iter(factor_groups.values())).values()))))
        
        self.logger.debug("层次化因子合成完成")
        return result
    
    def _sigmoid_mapping(self, scores: pl.Series) -> pl.Series:
        """Sigmoid非线性映射"""
        
        # 使用scipy的expit函数（数值稳定的sigmoid实现）
        sigmoid_values = expit(self.params.sigmoid_slope * scores)
        
        # 确保结果在[0,1]范围内
        sigmoid_values = sigmoid_values.clip(lower_bound=0, upper_bound=1)
        
        return sigmoid_values
    
    def get_flat_weights(self) -> Dict[str, float]:
        """获取展平的权重字典"""
        return self.params.get_flat_weights()
    
    def calculate_factor_contributions(self, factor_groups: Dict[str, Dict[str, pl.Series]]) -> Dict[str, Dict[str, float]]:
        """计算各因子的贡献度"""
        
        contributions = {}
        
        for main_factor, sub_factors in factor_groups.items():
            main_weight = self.params.main_factor_weights[main_factor]
            sub_weights_attr = f"{main_factor}_sub_weights"
            sub_weights = getattr(self.params, sub_weights_attr)
            
            main_contributions = {}
            for sub_factor_name, sub_factor_series in sub_factors.items():
                if sub_factor_name in sub_weights:
                    sub_weight = sub_weights[sub_factor_name]
                    final_weight = main_weight * sub_weight
                    
                    # 计算该因子的平均绝对贡献
                    avg_contribution = sub_factor_series.abs().mean()
                    main_contributions[sub_factor_name] = avg_contribution * final_weight
            
            contributions[main_factor] = main_contributions
        
        return contributions
    
    def analyze_signal_quality(self, signals: pl.DataFrame) -> Dict[str, float]:
        """分析信号质量"""
        
        analysis = {}
        
        # 信号统计
        signal_series = signals.get_column("signal")
        analysis['signal_mean'] = signal_series.mean()
        analysis['signal_std'] = signal_series.std()
        analysis['signal_min'] = signal_series.min()
        analysis['signal_max'] = signal_series.max()
        
        # 信号分布
        analysis['signal_skewness'] = signal_series.skew()
        analysis['signal_kurtosis'] = signal_series.kurtosis()
        
        # 信号稳定性（滚动标准差）
        rolling_std = signal_series.rolling_std(20)
        analysis['signal_stability'] = -rolling_std.mean()  # 负数表示越稳定越好
        
        # 信号变化率
        signal_changes = signal_series.diff().abs()
        analysis['avg_signal_change'] = signal_changes.mean()
        analysis['max_signal_change'] = signal_changes.max()
        
        return analysis


class WeightOptimizer:
    """权重优化器"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
    
    def optimize_weights_by_ic(self, factor_groups: Dict[str, Dict[str, pl.Series]], 
                               forward_returns: pl.Series) -> Dict[str, float]:
        """基于IC优化权重"""
        
        # 计算各因子的IC
        all_factors = {}
        for main_factors in factor_groups.values():
            all_factors.update(main_factors)
        
        factor_engine = FactorEngine(self.params)
        ic_results = factor_engine.calculate_factor_ic(all_factors, forward_returns)
        
        # 基于IC调整权重
        optimized_weights = {}
        
        for main_factor, sub_factors in factor_groups.items():
            main_weight = self.params.main_factor_weights[main_factor]
            sub_weights_attr = f"{main_factor}_sub_weights"
            sub_weights = getattr(self.params, sub_weights_attr)
            
            # 计算子因子IC权重
            ic_weights = {}
            total_ic = 0
            
            for sub_factor_name in sub_factors.keys():
                if sub_factor_name in ic_results:
                    ic_abs = abs(ic_results[sub_factor_name])
                    ic_weights[sub_factor_name] = ic_abs
                    total_ic += ic_abs
            
            # 归一化IC权重
            if total_ic > 0:
                for sub_factor_name in ic_weights:
                    ic_weights[sub_factor_name] /= total_ic
            
            # 更新子权重
            for sub_factor_name, ic_weight in ic_weights.items():
                if sub_factor_name in sub_weights:
                    optimized_weights[f"{main_factor}_{sub_factor_name}"] = main_weight * ic_weight
        
        return optimized_weights
    
    def optimize_weights_by_ir(self, factor_groups: Dict[str, Dict[str, pl.Series]], 
                               forward_returns: pl.Series) -> Dict[str, float]:
        """基于IR优化权重"""
        
        # 计算各因子的IR
        all_factors = {}
        for main_factors in factor_groups.values():
            all_factors.update(main_factors)
        
        factor_engine = FactorEngine(self.params)
        ir_results = factor_engine.calculate_factor_ir(all_factors, forward_returns)
        
        # 基于IR调整权重
        optimized_weights = {}
        
        for main_factor, sub_factors in factor_groups.items():
            main_weight = self.params.main_factor_weights[main_factor]
            sub_weights_attr = f"{main_factor}_sub_weights"
            sub_weights = getattr(self.params, sub_weights_attr)
            
            # 计算子因子IR权重
            ir_weights = {}
            total_ir = 0
            
            for sub_factor_name in sub_factors.keys():
                if sub_factor_name in ir_results:
                    ir_abs = abs(ir_results[sub_factor_name])
                    ir_weights[sub_factor_name] = ir_abs
                    total_ir += ir_abs
            
            # 归一化IR权重
            if total_ir > 0:
                for sub_factor_name in ir_weights:
                    ir_weights[sub_factor_name] /= total_ir
            
            # 更新子权重
            for sub_factor_name, ir_weight in ir_weights.items():
                if sub_factor_name in sub_weights:
                    optimized_weights[f"{main_factor}_{sub_factor_name}"] = main_weight * ir_weight
        
        return optimized_weights


class SignalAnalyzer:
    """信号分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def calculate_signal_ic(self, signals: pl.DataFrame, 
                           forward_returns: pl.Series) -> Dict[str, float]:
        """计算信号IC"""
        
        ic_results = {}
        
        for col in ['composite_score', 'base_position', 'signal']:
            if col in signals.columns:
                signal_series = signals.get_column(col)
                
                # 对齐数据
                aligned_signal = signal_series.reindex(forward_returns.index)
                aligned_returns = forward_returns.reindex(signals.index)
                
                # 去除缺失值
                mask = ~(aligned_signal.is_null() | aligned_returns.is_null())
                if mask.sum() > 10:
                    ic = aligned_signal[mask].corr(aligned_returns[mask], method='spearman')
                    ic_results[col] = ic
                else:
                    ic_results[col] = 0.0
        
        return ic_results
    
    def calculate_signal_ir(self, signals: pl.DataFrame, 
                           forward_returns: pl.Series,
                           rolling_window: int = 60) -> Dict[str, float]:
        """计算信号IR"""
        
        ir_results = {}
        
        for col in ['composite_score', 'base_position', 'signal']:
            if col in signals.columns:
                signal_series = signals.get_column(col)
                
                # 计算滚动IC
                rolling_ic = []
                
                for i in range(rolling_window, len(signal_series)):
                    window_signal = signal_series[i-rolling_window:i]
                    window_returns = forward_returns[i-rolling_window:i]
                    
                    # 去除缺失值
                    mask = ~(window_signal.is_null() | window_returns.is_null())
                    if mask.sum() > 5:
                        ic = window_signal[mask].corr(window_returns[mask], method='spearman')
                        rolling_ic.append(ic)
                
                if len(rolling_ic) > 0:
                    ic_mean = np.mean(rolling_ic)
                    ic_std = np.std(rolling_ic)
                    ir = ic_mean / ic_std if ic_std > 0 else 0
                    ir_results[col] = ir
                else:
                    ir_results[col] = 0.0
        
        return ir_results
    
    def analyze_signal_decay(self, signals: pl.DataFrame, 
                           forward_returns: pl.Series,
                           max_lookforward: int = 20) -> Dict[str, List[float]]:
        """分析信号衰减"""
        
        decay_results = {}
        
        for col in ['composite_score', 'base_position', 'signal']:
            if col in signals.columns:
                signal_series = signals.get_column(col)
                decay_curve = []
                
                for lookforward in range(1, max_lookforward + 1):
                    # 计算未来收益
                    future_returns = forward_returns.shift(-lookforward)
                    
                    # 对齐数据
                    aligned_signal = signal_series.reindex(future_returns.index)
                    aligned_returns = future_returns.reindex(signal_series.index)
                    
                    # 去除缺失值
                    mask = ~(aligned_signal.is_null() | aligned_returns.is_null())
                    if mask.sum() > 10:
                        ic = aligned_signal[mask].corr(aligned_returns[mask], method='spearman')
                        decay_curve.append(ic)
                    else:
                        decay_curve.append(0.0)
                
                decay_results[col] = decay_curve
        
        return decay_results
