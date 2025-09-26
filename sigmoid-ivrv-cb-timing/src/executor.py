"""
执行约束与风险控制模块

实现四重保护机制：
1. EWMA平滑（减少毛刺）
2. 单日变动上限（防止激进调仓）
3. 死区过滤（忽略微小变化）
4. 断路器机制（极端风险控制）
"""

import logging
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta

from .utils import StrategyParams


class PositionExecutor:
    """仓位执行器 - 四重保护机制"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
        
        # 断路器状态
        self.circuit_breaker_active = False
        self.circuit_breaker_start_date = None
        self.recovery_days_elapsed = 0
    
    def apply_execution_constraints(self, base_position: pl.Series, 
                                  emotion_score: pl.Series,
                                  price_data: pl.DataFrame) -> pl.Series:
        """应用执行约束"""
        
        self.logger.debug("开始应用执行约束...")
        
        # 1. 情绪核叠加
        overlay_position = base_position * emotion_score
        
        # 2. EWMA平滑
        smoothed_position = self._apply_smoothing(overlay_position)
        
        # 3. 单日变动上限
        constrained_position = self._apply_daily_change_limit(smoothed_position)
        
        # 4. 死区过滤
        filtered_position = self._apply_dead_zone_filter(constrained_position)
        
        # 5. 断路器检查
        final_position = self._apply_circuit_breaker(filtered_position, price_data)
        
        # 6. 边界约束
        final_position = final_position.clip(lower_bound=0, upper_bound=1)
        
        self.logger.debug("执行约束应用完成")
        return final_position
    
    def _apply_smoothing(self, positions: pl.Series) -> pl.Series:
        """EWMA平滑处理"""
        
        # 计算平滑系数
        alpha = self.params.position_smooth_alpha
        span = int(1 / alpha) if alpha > 0 else 1
        
        # EWMA平滑
        smoothed = positions.ewm_mean(span=span)
        
        return smoothed
    
    def _apply_daily_change_limit(self, positions: pl.Series) -> pl.Series:
        """单日变动上限"""
        
        constrained = []
        prev_pos = 0.0
        
        for pos in positions:
            # 计算变动
            change = pos - prev_pos
            
            # 应用变动上限
            if abs(change) > self.params.max_daily_change:
                pos = prev_pos + np.sign(change) * self.params.max_daily_change
            
            constrained.append(pos)
            prev_pos = pos
        
        return pl.Series("constrained_position", constrained)
    
    def _apply_dead_zone_filter(self, positions: pl.Series) -> pl.Series:
        """死区过滤"""
        
        filtered = []
        prev_pos = 0.0
        
        for pos in positions:
            # 检查是否在死区内
            if abs(pos - prev_pos) < self.params.dead_zone_threshold:
                pos = prev_pos  # 保持原仓位
            
            filtered.append(pos)
            prev_pos = pos
        
        return pl.Series("filtered_position", filtered)
    
    def _apply_circuit_breaker(self, positions: pl.Series, 
                              price_data: pl.DataFrame) -> pl.Series:
        """断路器机制"""
        
        # 计算风险指标
        risk_metrics = self._calculate_risk_metrics(price_data)
        
        # 检查断路器触发条件
        if self._should_trigger_circuit_breaker(risk_metrics):
            self._activate_circuit_breaker()
        
        # 应用断路器逻辑
        if self.circuit_breaker_active:
            positions = self._apply_circuit_breaker_logic(positions)
        
        return positions
    
    def _calculate_risk_metrics(self, price_data: pl.DataFrame) -> Dict[str, float]:
        """计算风险指标"""
        
        returns = price_data.select(
            (pl.col("close") / pl.col("close").shift(1) - 1).alias("returns")
        ).get_column("returns")
        
        # 计算滚动波动率
        rolling_vol = returns.rolling_std(20) * np.sqrt(252)
        
        # 计算Z-score
        vol_mean = rolling_vol.mean()
        vol_std = rolling_vol.std()
        
        if vol_std > 0:
            vol_zscore = (rolling_vol.iloc[-1] - vol_mean) / vol_std
        else:
            vol_zscore = 0.0
        
        # 计算回撤
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'volatility_zscore': vol_zscore,
            'max_drawdown': max_drawdown,
            'current_volatility': rolling_vol.iloc[-1] if len(rolling_vol) > 0 else 0.0
        }
    
    def _should_trigger_circuit_breaker(self, risk_metrics: Dict[str, float]) -> bool:
        """检查是否应该触发断路器"""
        
        # 波动率Z-score超过阈值
        if risk_metrics['volatility_zscore'] > self.params.circuit_breaker_threshold:
            return True
        
        # 回撤超过阈值（使用参数化配置）
        if risk_metrics['max_drawdown'] < self.params.circuit_breaker_drawdown_threshold:
            return True
        
        return False
    
    def _activate_circuit_breaker(self):
        """激活断路器"""
        
        if not self.circuit_breaker_active:
            self.circuit_breaker_active = True
            self.circuit_breaker_start_date = datetime.now()
            self.recovery_days_elapsed = 0
            self.logger.warning("断路器已激活")
    
    def _apply_circuit_breaker_logic(self, positions: pl.Series) -> pl.Series:
        """应用断路器逻辑"""
        
        if not self.circuit_breaker_active:
            return positions
        
        # 更新恢复天数
        if self.circuit_breaker_start_date:
            days_elapsed = (datetime.now() - self.circuit_breaker_start_date).days
            self.recovery_days_elapsed = days_elapsed
        
        # 计算恢复进度
        recovery_progress = min(self.recovery_days_elapsed / self.params.recovery_days, 1.0)
        
        # 应用断路器约束
        circuit_breaker_positions = []
        
        for pos in positions:
            # 线性恢复：从锁定仓位逐步恢复到目标仓位
            target_pos = pos
            locked_pos = self.params.lockdown_position
            
            # 恢复公式：P_t = P_lockdown + (P_target - P_lockdown) * progress
            recovered_pos = locked_pos + (target_pos - locked_pos) * recovery_progress
            circuit_breaker_positions.append(recovered_pos)
        
        # 检查是否可以解除断路器
        if self.recovery_days_elapsed >= self.params.recovery_days:
            self._deactivate_circuit_breaker()
        
        return pl.Series("circuit_breaker_position", circuit_breaker_positions)
    
    def _deactivate_circuit_breaker(self):
        """解除断路器"""
        
        if self.circuit_breaker_active:
            self.circuit_breaker_active = False
            self.circuit_breaker_start_date = None
            self.recovery_days_elapsed = 0
            self.logger.info("断路器已解除")
    
    def get_execution_summary(self, original_positions: pl.Series, 
                             final_positions: pl.Series) -> Dict[str, Any]:
        """获取执行摘要"""
        
        summary = {
            'original_stats': {
                'mean': original_positions.mean(),
                'std': original_positions.std(),
                'min': original_positions.min(),
                'max': original_positions.max()
            },
            'final_stats': {
                'mean': final_positions.mean(),
                'std': final_positions.std(),
                'min': final_positions.min(),
                'max': final_positions.max()
            },
            'execution_metrics': {
                'avg_daily_change': (final_positions - final_positions.shift(1)).abs().mean(),
                'max_daily_change': (final_positions - final_positions.shift(1)).abs().max(),
                'position_stability': -final_positions.rolling_std(20).mean(),  # 负数表示越稳定越好
                'circuit_breaker_triggered': self.circuit_breaker_active
            }
        }
        
        return summary


class RiskManager:
    """风险管理器"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
    
    def calculate_var(self, returns: pl.Series, confidence_level: float = 0.05) -> float:
        """计算VaR"""
        
        if len(returns) == 0:
            return 0.0
        
        # 历史模拟法
        var = returns.quantile(confidence_level)
        
        return var
    
    def calculate_expected_shortfall(self, returns: pl.Series, confidence_level: float = 0.05) -> float:
        """计算期望损失（ES）"""
        
        if len(returns) == 0:
            return 0.0
        
        var = self.calculate_var(returns, confidence_level)
        es = returns.filter(returns <= var).mean()
        
        return es
    
    def calculate_max_drawdown(self, returns: pl.Series) -> float:
        """计算最大回撤"""
        
        if len(returns) == 0:
            return 0.0
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        
        return drawdown.min()
    
    def calculate_sharpe_ratio(self, returns: pl.Series, risk_free_rate: float = 0.03) -> float:
        """计算夏普比率"""
        
        if len(returns) == 0 or returns.std() == 0:
            return 0.0
        
        excess_returns = returns.mean() - risk_free_rate / 252
        sharpe = excess_returns / returns.std() * np.sqrt(252)
        
        return sharpe
    
    def calculate_sortino_ratio(self, returns: pl.Series, risk_free_rate: float = 0.03) -> float:
        """计算索提诺比率"""
        
        if len(returns) == 0:
            return 0.0
        
        excess_returns = returns.mean() - risk_free_rate / 252
        downside_returns = returns.filter(returns < 0)
        
        if len(downside_returns) == 0:
            return 0.0
        
        downside_std = downside_returns.std()
        if downside_std == 0:
            return 0.0
        
        sortino = excess_returns / downside_std * np.sqrt(252)
        
        return sortino
    
    def calculate_calmar_ratio(self, returns: pl.Series) -> float:
        """计算卡玛比率"""
        
        if len(returns) == 0:
            return 0.0
        
        annual_return = returns.mean() * 252
        max_dd = abs(self.calculate_max_drawdown(returns))
        
        if max_dd == 0:
            return 0.0
        
        calmar = annual_return / max_dd
        
        return calmar
    
    def calculate_risk_metrics(self, returns: pl.Series) -> Dict[str, float]:
        """计算综合风险指标"""
        
        metrics = {
            'var_5pct': self.calculate_var(returns, 0.05),
            'expected_shortfall_5pct': self.calculate_expected_shortfall(returns, 0.05),
            'max_drawdown': self.calculate_max_drawdown(returns),
            'sharpe_ratio': self.calculate_sharpe_ratio(returns),
            'sortino_ratio': self.calculate_sortino_ratio(returns),
            'calmar_ratio': self.calculate_calmar_ratio(returns)
        }
        
        return metrics


class PositionAnalyzer:
    """仓位分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_position_changes(self, positions: pl.Series) -> Dict[str, Any]:
        """分析仓位变化"""
        
        position_changes = positions.diff().fill_nan(0)
        
        analysis = {
            'total_changes': len(position_changes.filter(position_changes != 0)),
            'avg_change': position_changes.abs().mean(),
            'max_change': position_changes.abs().max(),
            'change_std': position_changes.std(),
            'positive_changes': len(position_changes.filter(position_changes > 0)),
            'negative_changes': len(position_changes.filter(position_changes < 0)),
            'zero_changes': len(position_changes.filter(position_changes == 0))
        }
        
        return analysis
    
    def analyze_position_distribution(self, positions: pl.Series) -> Dict[str, Any]:
        """分析仓位分布"""
        
        distribution = {
            'mean': positions.mean(),
            'std': positions.std(),
            'min': positions.min(),
            'max': positions.max(),
            'median': positions.median(),
            'q25': positions.quantile(0.25),
            'q75': positions.quantile(0.75),
            'skewness': positions.skew(),
            'kurtosis': positions.kurtosis()
        }
        
        # 仓位区间分布
        low_positions = len(positions.filter(positions < 0.2))
        medium_positions = len(positions.filter((positions >= 0.2) & (positions < 0.8)))
        high_positions = len(positions.filter(positions >= 0.8))
        
        distribution['position_ranges'] = {
            'low_0_20': low_positions,
            'medium_20_80': medium_positions,
            'high_80_100': high_positions
        }
        
        return distribution
    
    def analyze_position_persistence(self, positions: pl.Series) -> Dict[str, Any]:
        """分析仓位持续性"""
        
        # 计算仓位变化频率
        position_changes = positions.diff().fill_nan(0)
        change_frequency = len(position_changes.filter(position_changes != 0)) / len(positions)
        
        # 计算平均持仓时间
        position_blocks = []
        current_block = 0
        
        for i in range(1, len(positions)):
            if positions[i] != positions[i-1]:
                if current_block > 0:
                    position_blocks.append(current_block)
                current_block = 1
            else:
                current_block += 1
        
        if current_block > 0:
            position_blocks.append(current_block)
        
        avg_holding_period = np.mean(position_blocks) if position_blocks else 0
        
        persistence = {
            'change_frequency': change_frequency,
            'avg_holding_period': avg_holding_period,
            'max_holding_period': max(position_blocks) if position_blocks else 0,
            'min_holding_period': min(position_blocks) if position_blocks else 0
        }
        
        return persistence
