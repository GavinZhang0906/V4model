"""
VectorBT 回测引擎

基于 VectorBT 的高性能回测引擎，支持：
1. 目标仓位模式回测
2. T+1 执行
3. 交易成本
4. 性能指标计算
5. 可视化分析
"""

import logging
import numpy as np
import polars as pl
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import vectorbt as vbt
    VBT_AVAILABLE = True
except ImportError:
    VBT_AVAILABLE = False
    logging.warning("vectorbt not available, using alternative backtesting")

try:
    import quantstats as qs
    QUANTSTATS_AVAILABLE = True
except ImportError:
    QUANTSTATS_AVAILABLE = False
    logging.warning("quantstats not available, using custom metrics")

from .utils import StrategyParams, calculate_returns, calculate_volatility, calculate_sharpe_ratio, calculate_max_drawdown


class VectorBTBacktester:
    """基于VectorBT的高性能回测引擎"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
        
        if not VBT_AVAILABLE:
            self.logger.warning("VectorBT不可用，将使用替代回测方法")
    
    def run_backtest(self, price_data: pl.DataFrame, signals: pl.DataFrame) -> Any:
        """执行回测"""
        
        self.logger.info("开始执行VectorBT回测...")
        
        if VBT_AVAILABLE:
            return self._run_vectorbt_backtest(price_data, signals)
        else:
            return self._run_alternative_backtest(price_data, signals)
    
    def _run_vectorbt_backtest(self, price_data: pl.DataFrame, signals: pl.DataFrame) -> vbt.Portfolio:
        """使用VectorBT执行回测"""
        
        # 转换为pandas (VectorBT需要)
        price_df = price_data.to_pandas().set_index('date')
        signal_df = signals.to_pandas().set_index('date')
        
        # 对齐数据
        aligned_data = price_df.join(signal_df, how='inner')
        
        if len(aligned_data) == 0:
            raise ValueError("价格数据和信号数据无法对齐")
        
        # 计算仓位变化
        position_changes = aligned_data['signal'].diff().fillna(aligned_data['signal'])
        
        # VectorBT回测
        try:
            pf = vbt.Portfolio.from_orders(
                close=aligned_data['close'],
                size=position_changes,
                size_type='targetpercent',  # 目标仓位百分比
                fees=self.params.cost_bps / 10000,  # 转换为小数
                freq='D'
            )
            
            self.logger.info("VectorBT回测完成")
            return pf
            
        except Exception as e:
            self.logger.error(f"VectorBT回测失败: {e}")
            raise
    
    def _run_alternative_backtest(self, price_data: pl.DataFrame, signals: pl.DataFrame) -> Dict[str, Any]:
        """替代回测方法"""
        
        self.logger.info("使用替代回测方法...")
        
        # 对齐数据
        price_df = price_data.to_pandas().set_index('date')
        signal_df = signals.to_pandas().set_index('date')
        
        aligned_data = price_df.join(signal_df, how='inner')
        
        if len(aligned_data) == 0:
            raise ValueError("价格数据和信号数据无法对齐")
        
        # 计算收益率
        returns = aligned_data['close'].pct_change().fillna(0)
        
        # 计算策略收益
        signal_returns = aligned_data['signal'] * returns
        
        # 计算交易成本
        position_changes = aligned_data['signal'].diff().abs()
        transaction_costs = position_changes * (self.params.cost_bps / 10000)
        net_returns = signal_returns - transaction_costs
        
        # 计算净值
        cumulative_returns = (1 + net_returns).cumprod()
        
        # 创建模拟组合对象
        portfolio = {
            'returns': net_returns,
            'cumulative_returns': cumulative_returns,
            'positions': aligned_data['signal'],
            'benchmark_returns': returns,
            'transaction_costs': transaction_costs
        }
        
        return portfolio
    
    def calculate_metrics(self, portfolio: Any) -> Dict[str, float]:
        """计算性能指标"""
        
        if VBT_AVAILABLE and hasattr(portfolio, 'returns'):
            return self._calculate_vectorbt_metrics(portfolio)
        else:
            return self._calculate_alternative_metrics(portfolio)
    
    def _calculate_vectorbt_metrics(self, portfolio: vbt.Portfolio) -> Dict[str, float]:
        """计算VectorBT组合指标"""
        
        returns = portfolio.returns()
        
        metrics = {
            # 核心指标
            'total_return': portfolio.total_return(),
            'annual_return': returns.mean() * 252,
            'annual_volatility': returns.std() * np.sqrt(252),
            'sharpe_ratio': returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0,
            'max_drawdown': portfolio.drawdown().max(),
            'calmar_ratio': (returns.mean() * 252) / abs(portfolio.drawdown().max()) if portfolio.drawdown().max() != 0 else 0,
            
            # 交易指标
            'total_trades': portfolio.trades.count(),
            'win_rate': portfolio.trades.win_rate(),
            'profit_factor': portfolio.trades.profit_factor(),
            
            # 其他指标
            'sortino_ratio': self._calculate_sortino_ratio(returns),
            'kelly_criterion': self._calculate_kelly_criterion(returns),
        }
        
        return metrics
    
    def _calculate_alternative_metrics(self, portfolio: Dict[str, Any]) -> Dict[str, float]:
        """计算替代回测指标"""
        
        returns = portfolio['returns']
        cumulative_returns = portfolio['cumulative_returns']
        
        metrics = {
            'total_return': cumulative_returns.iloc[-1] - 1,
            'annual_return': returns.mean() * 252,
            'annual_volatility': returns.std() * np.sqrt(252),
            'sharpe_ratio': calculate_sharpe_ratio(returns),
            'max_drawdown': calculate_max_drawdown(returns),
            'calmar_ratio': (returns.mean() * 252) / abs(calculate_max_drawdown(returns)) if calculate_max_drawdown(returns) != 0 else 0,
            'sortino_ratio': self._calculate_sortino_ratio(returns),
            'kelly_criterion': self._calculate_kelly_criterion(returns),
        }
        
        return metrics
    
    def _calculate_sortino_ratio(self, returns: pd.Series) -> float:
        """计算索提诺比率"""
        
        if len(returns) == 0 or returns.std() == 0:
            return 0.0
        
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return 0.0
        
        downside_std = downside_returns.std()
        if downside_std == 0:
            return 0.0
        
        sortino = returns.mean() / downside_std * np.sqrt(252)
        return sortino
    
    def _calculate_kelly_criterion(self, returns: pd.Series) -> float:
        """计算凯利准则"""
        
        if len(returns) == 0:
            return 0.0
        
        win_rate = (returns > 0).mean()
        avg_win = returns[returns > 0].mean()
        avg_loss = abs(returns[returns < 0].mean())
        
        if avg_loss == 0:
            return 0.0
        
        kelly = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
        return max(0, min(kelly, 1))  # 限制在[0,1]范围内
    
    def generate_performance_report(self, portfolio: Any, 
                                  benchmark_returns: Optional[pd.Series] = None) -> Dict[str, Any]:
        """生成性能报告"""
        
        metrics = self.calculate_metrics(portfolio)
        
        # 获取收益序列
        if VBT_AVAILABLE and hasattr(portfolio, 'returns'):
            returns = portfolio.returns()
            positions = portfolio.positions()
        else:
            returns = portfolio['returns']
            positions = portfolio['positions']
        
        # 计算额外指标
        additional_metrics = self._calculate_additional_metrics(returns, positions)
        metrics.update(additional_metrics)
        
        # 基准比较
        if benchmark_returns is not None:
            benchmark_metrics = self._calculate_benchmark_metrics(returns, benchmark_returns)
            metrics.update(benchmark_metrics)
        
        return {
            'metrics': metrics,
            'returns': returns,
            'positions': positions,
            'portfolio': portfolio
        }
    
    def _calculate_additional_metrics(self, returns: pd.Series, positions: pd.Series) -> Dict[str, float]:
        """计算额外指标"""
        
        additional_metrics = {}
        
        # 换手率
        position_changes = positions.diff().abs()
        turnover = position_changes.mean() * 252
        additional_metrics['annual_turnover'] = turnover
        
        # 平均持仓
        avg_position = positions.mean()
        additional_metrics['avg_position'] = avg_position
        
        # 信号稳定性
        position_std = positions.std()
        additional_metrics['position_stability'] = -position_std  # 负数表示越稳定越好
        
        # 胜率
        win_rate = (returns > 0).mean()
        additional_metrics['win_rate'] = win_rate
        
        # 盈亏比
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 0
        profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0
        additional_metrics['profit_loss_ratio'] = profit_loss_ratio
        
        return additional_metrics
    
    def _calculate_benchmark_metrics(self, strategy_returns: pd.Series, 
                                   benchmark_returns: pd.Series) -> Dict[str, float]:
        """计算基准比较指标"""
        
        # 对齐数据
        aligned_data = pd.concat([strategy_returns, benchmark_returns], axis=1, join='inner')
        strategy_aligned = aligned_data.iloc[:, 0]
        benchmark_aligned = aligned_data.iloc[:, 1]
        
        # 超额收益
        excess_returns = strategy_aligned - benchmark_aligned
        
        benchmark_metrics = {
            'excess_return': excess_returns.mean() * 252,
            'information_ratio': excess_returns.mean() / excess_returns.std() * np.sqrt(252) if excess_returns.std() > 0 else 0,
            'beta': strategy_aligned.cov(benchmark_aligned) / benchmark_aligned.var() if benchmark_aligned.var() > 0 else 0,
            'alpha': excess_returns.mean() * 252,
            'tracking_error': excess_returns.std() * np.sqrt(252)
        }
        
        return benchmark_metrics
    
    def create_visualizations(self, portfolio: Any, 
                            benchmark_returns: Optional[pd.Series] = None) -> Dict[str, Any]:
        """创建可视化图表"""
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            self.logger.warning("plotly not available, skipping visualizations")
            return {}
        
        figures = {}
        
        # 获取数据
        if VBT_AVAILABLE and hasattr(portfolio, 'returns'):
            returns = portfolio.returns()
            positions = portfolio.positions()
            cumulative_returns = (1 + returns).cumprod()
        else:
            returns = portfolio['returns']
            positions = portfolio['positions']
            cumulative_returns = portfolio['cumulative_returns']
        
        # 1. 净值曲线
        fig_nav = go.Figure()
        fig_nav.add_trace(go.Scatter(
            x=cumulative_returns.index,
            y=cumulative_returns.values,
            mode='lines',
            name='策略净值',
            line=dict(color='blue', width=2)
        ))
        
        if benchmark_returns is not None:
            benchmark_cumulative = (1 + benchmark_returns).cumprod()
            fig_nav.add_trace(go.Scatter(
                x=benchmark_cumulative.index,
                y=benchmark_cumulative.values,
                mode='lines',
                name='基准净值',
                line=dict(color='red', width=2)
            ))
        
        fig_nav.update_layout(
            title='策略净值曲线',
            xaxis_title='日期',
            yaxis_title='净值',
            height=500
        )
        figures['nav_curve'] = fig_nav
        
        # 2. 回撤曲线
        fig_dd = go.Figure()
        drawdown = (cumulative_returns - cumulative_returns.cummax()) / cumulative_returns.cummax()
        
        fig_dd.add_trace(go.Scatter(
            x=drawdown.index,
            y=-drawdown.values * 100,  # 转换为百分比
            mode='lines',
            fill='tonexty',
            name='回撤',
            line=dict(color='red', width=1),
            fillcolor='rgba(255,0,0,0.3)'
        ))
        
        fig_dd.update_layout(
            title='策略回撤曲线',
            xaxis_title='日期',
            yaxis_title='回撤 (%)',
            height=400
        )
        figures['drawdown_curve'] = fig_dd
        
        # 3. 仓位轨迹
        fig_pos = go.Figure()
        fig_pos.add_trace(go.Scatter(
            x=positions.index,
            y=positions.values * 100,
            mode='lines',
            name='仓位 (%)',
            line=dict(color='green', width=2)
        ))
        
        fig_pos.update_layout(
            title='仓位变化轨迹',
            xaxis_title='日期',
            yaxis_title='仓位 (%)',
            height=400
        )
        figures['position_trajectory'] = fig_pos
        
        # 4. 滚动夏普比率
        rolling_sharpe = returns.rolling(252).apply(
            lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
        )
        
        fig_sharpe = go.Figure()
        fig_sharpe.add_trace(go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe.values,
            mode='lines',
            name='滚动夏普比率',
            line=dict(color='purple', width=2)
        ))
        
        fig_sharpe.update_layout(
            title='滚动夏普比率',
            xaxis_title='日期',
            yaxis_title='夏普比率',
            height=400
        )
        figures['rolling_sharpe'] = fig_sharpe
        
        return figures


class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_factor_effectiveness(self, signals: pl.DataFrame, 
                                   returns: pd.Series) -> Dict[str, Any]:
        """分析因子有效性"""
        
        try:
            # 转换数据格式
            signals_pd = signals.to_pandas()
            
            # 计算IC (信息系数)
            forward_returns = returns.shift(-1)  # T+1收益
            
            ic_results = {}
            
            for col in ['composite_score', 'base_position', 'signal']:
                if col in signals_pd.columns:
                    # 对齐数据
                    aligned_factor = signals_pd[col].reindex(forward_returns.index)
                    aligned_returns = forward_returns.reindex(signals_pd.index)
                    
                    # 去除缺失值
                    mask = ~(aligned_factor.isna() | aligned_returns.isna())
                    if mask.sum() > 10:  # 至少10个有效观测
                        ic = aligned_factor[mask].corr(aligned_returns[mask], method='spearman')
                        ic_results[col] = {
                            'ic': ic,
                            'ic_abs': abs(ic),
                            'observations': mask.sum()
                        }
            
            return ic_results
            
        except Exception as e:
            self.logger.warning(f"因子有效性分析失败: {e}")
            return {}
    
    def analyze_risk_attribution(self, returns: pd.Series, 
                               positions: pd.Series) -> Dict[str, float]:
        """分析风险归因"""
        
        # 计算仓位调整后的风险
        position_adjusted_risk = returns.var() * (positions ** 2).mean()
        
        # 计算基准风险（满仓）
        benchmark_risk = returns.var()
        
        # 风险调整比例
        risk_adjustment_ratio = position_adjusted_risk / benchmark_risk
        
        risk_attribution = {
            'position_adjusted_risk': position_adjusted_risk,
            'benchmark_risk': benchmark_risk,
            'risk_adjustment_ratio': risk_adjustment_ratio,
            'risk_reduction': 1 - risk_adjustment_ratio
        }
        
        return risk_attribution
    
    def analyze_turnover_impact(self, returns: pd.Series, 
                               positions: pd.Series,
                               cost_bps: float = 2.0) -> Dict[str, float]:
        """分析换手率影响"""
        
        # 计算换手率
        position_changes = positions.diff().abs()
        turnover = position_changes.mean() * 252
        
        # 计算交易成本
        transaction_costs = position_changes * (cost_bps / 10000)
        annual_cost = transaction_costs.sum() * 252
        
        # 成本对收益的影响
        gross_returns = returns + transaction_costs
        net_returns = returns
        
        cost_impact = {
            'annual_turnover': turnover,
            'annual_transaction_cost': annual_cost,
            'cost_drag': annual_cost,
            'gross_return': gross_returns.mean() * 252,
            'net_return': net_returns.mean() * 252,
            'cost_impact_pct': annual_cost / abs(gross_returns.mean() * 252) * 100 if gross_returns.mean() != 0 else 0
        }
        
        return cost_impact
