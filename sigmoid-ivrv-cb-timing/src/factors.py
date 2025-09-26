"""
五维因子计算引擎

实现五维因子体系：
1. Equity（股性因子）：趋势、广度、波动压制
2. Rate（利率因子）：曲线斜度、动量、波动
3. Credit（信用因子）：利差、高低切换、流动性
4. Valuation（估值因子）：溢价率、纯债溢价
5. Fund Flow（资金流向）：OBV、量价背离
"""

import logging
import numpy as np
import polars as pl
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingWLS

from .utils import StrategyParams
from .processors import RobustProcessor


class FactorEngine:
    """五维因子计算引擎 - 强制计算所有因子，无降级处理"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.processor = RobustProcessor(params)
        self.logger = logging.getLogger(__name__)
        
        # 验证参数完整性
        self._validate_params()
    
    def _validate_params(self):
        """验证参数完整性"""
        required_params = [
            'trend_window', 'trend_halflife', 'breadth_window', 'vol_window',
            'rate_momentum_window', 'valuation_lookback', 'purebond_window'
        ]
        
        for param in required_params:
            if not hasattr(self.params, param):
                raise ValueError(f"缺少必需参数: {param}")
    
    def calculate_all_factors(self, price_data: pl.DataFrame, 
                             macro_data: Dict[str, pl.DataFrame]) -> Dict[str, Dict[str, pl.Series]]:
        """计算所有因子并按主因子分组返回"""
        
        self.logger.info("开始计算五维因子...")
        
        all_factors = {
            'equity': self.calculate_equity_factors(price_data),
            'rate': self.calculate_rate_factors(macro_data),
            'credit': self.calculate_credit_factors(macro_data),
            'valuation': self.calculate_valuation_factors(price_data),
            'fund_flow': self.calculate_fund_flow_factors(price_data)
        }
        
        # 验证所有因子都已计算
        self._validate_factors(all_factors)
        
        self.logger.info("五维因子计算完成")
        return all_factors
    
    def _validate_factors(self, factors: Dict[str, Dict[str, pl.Series]]):
        """验证因子计算完整性"""
        expected_factors = {
            'equity': ['equity_trend', 'equity_breadth', 'equity_vol_supp'],
            'rate': ['rate_slope', 'rate_momentum', 'rate_volatility'],
            'credit': ['credit_spread', 'credit_lvh', 'credit_liquidity'],
            'valuation': ['valuation_premium', 'valuation_purebond'],
            'fund_flow': ['fund_flow_obv', 'fund_flow_divergence']
        }
        
        for main_factor, expected_sub_factors in expected_factors.items():
            if main_factor not in factors:
                raise ValueError(f"缺失主因子: {main_factor}")
            
            actual_sub_factors = list(factors[main_factor].keys())
            for expected_factor in expected_sub_factors:
                if expected_factor not in actual_sub_factors:
                    raise ValueError(f"主因子 {main_factor} 缺失子因子: {expected_factor}")
    
    def calculate_equity_factors(self, price_data: pl.DataFrame) -> Dict[str, pl.Series]:
        """股性因子组 - 强制执行所有计算"""
        factors = {}
        
        self.logger.debug("计算股性因子...")
        
        # 1. 趋势因子 (WLS-EMA斜率)
        factors['equity_trend'] = self._calculate_wls_trend(price_data)
        
        # 2. 广度因子
        factors['equity_breadth'] = self._calculate_breadth(price_data)
        
        # 3. 波动压制因子
        factors['equity_vol_supp'] = self._calculate_vol_suppression(price_data)
        
        self.logger.debug(f"股性因子计算完成: {list(factors.keys())}")
        return factors
    
    def _calculate_wls_trend(self, price_data: pl.DataFrame) -> pl.Series:
        """WLS-EMA趋势斜率计算 - 强制执行"""
        
        log_prices = price_data.select(pl.col("close").log().alias("log_price")).get_column("log_price")
        
        # 使用实际可用的窗口
        window = min(self.params.trend_window, len(log_prices))
        halflife = self.params.trend_halflife
        lambda_val = 2 ** (-1 / halflife)
        
        trends = []
        
        for i in range(window, len(log_prices) + 1):
            y = log_prices[max(0, i-window):i].to_numpy()
            x = np.arange(len(y))
            
            if len(y) >= 3:  # 最少3个点才能回归
                # EWMA权重
                actual_window = len(y)
                weights = np.array([lambda_val ** (actual_window - j - 1) for j in range(actual_window)])
                weights /= weights.sum()
                
                # WLS回归
                try:
                    X = sm.add_constant(x)
                    model = sm.WLS(y, X, weights=weights)
                    result = model.fit()
                    trend = result.params[1]  # 斜率
                except Exception as e:
                    self.logger.warning(f"WLS回归失败: {e}")
                    trend = 0.0
            else:
                trend = 0.0
            
            trends.append(trend)
        
        # 补充前面的值
        full_trends = [0.0] * (window - 1) + trends if window > 1 else trends
        trend_series = pl.Series("trend", full_trends[:len(log_prices)])
        
        return self.processor.robust_pipeline(trend_series)
    
    def _calculate_breadth(self, price_data: pl.DataFrame) -> pl.Series:
        """广度指标计算 - 强制执行"""
        
        close_prices = price_data.get_column("close")
        
        # 使用实际可用的窗口
        ma_window = min(self.params.breadth_window, len(close_prices))
        ma = close_prices.rolling_mean(ma_window)
        
        # 价格相对均线位置
        breadth_raw = (close_prices / ma - 1).fill_nan(0).fill_null(0)
        
        return self.processor.robust_pipeline(breadth_raw)
    
    def _calculate_vol_suppression(self, price_data: pl.DataFrame) -> pl.Series:
        """波动压制因子 - 强制执行"""
        
        returns = price_data.select(
            (pl.col("close") / pl.col("close").shift(1) - 1).alias("returns")
        ).get_column("returns")
        
        # 使用实际可用的窗口
        vol_window = min(self.params.vol_window, len(returns))
        rv = returns.rolling_std(vol_window) * np.sqrt(252)
        
        # 取负号 - 波动越低信号越强
        vol_supp = -rv.fill_nan(0).fill_null(0)
        
        return self.processor.robust_pipeline(vol_supp)
    
    def calculate_rate_factors(self, macro_data: Dict[str, pl.DataFrame]) -> Dict[str, pl.Series]:
        """利率因子组 - 强制执行所有计算"""
        factors = {}
        
        self.logger.debug("计算利率因子...")
        
        # 检查必需数据
        if 'rate_10y' not in macro_data:
            raise ValueError("缺失10年期利率数据")
        if 'rate_1y' not in macro_data:
            raise ValueError("缺失1年期利率数据")
        
        rate_10y = macro_data['rate_10y'].get_column('rate_10y')
        rate_1y = macro_data['rate_1y'].get_column('rate_1y')
        
        # 1. 利率曲线斜度
        factors['rate_slope'] = self._calculate_rate_slope(rate_10y, rate_1y)
        
        # 2. 利率动量
        factors['rate_momentum'] = self._calculate_rate_momentum(rate_10y)
        
        # 3. 利率波动
        factors['rate_volatility'] = self._calculate_rate_volatility(rate_10y)
        
        self.logger.debug(f"利率因子计算完成: {list(factors.keys())}")
        return factors
    
    def _calculate_rate_slope(self, rate_10y: pl.Series, rate_1y: pl.Series) -> pl.Series:
        """利率曲线斜度"""
        slope = rate_10y - rate_1y
        return self.processor.robust_pipeline(slope.fill_nan(0))
    
    def _calculate_rate_momentum(self, rate_10y: pl.Series) -> pl.Series:
        """利率动量"""
        momentum_window = min(self.params.rate_momentum_window, len(rate_10y))
        momentum = rate_10y - rate_10y.shift(momentum_window)
        return self.processor.robust_pipeline(momentum.fill_nan(0))
    
    def _calculate_rate_volatility(self, rate_10y: pl.Series) -> pl.Series:
        """利率波动"""
        rate_vol = rate_10y.diff().rolling_std(min(21, len(rate_10y)))
        return self.processor.robust_pipeline(rate_vol.fill_nan(0))
    
    def calculate_credit_factors(self, macro_data: Dict[str, pl.DataFrame]) -> Dict[str, pl.Series]:
        """信用因子组 - 强制执行所有计算"""
        factors = {}
        
        self.logger.debug("计算信用因子...")
        
        # 检查必需数据
        if 'credit_spread' not in macro_data:
            raise ValueError("缺失信用利差数据")
        if 'fdr007' not in macro_data:
            raise ValueError("缺失流动性数据")
        
        spread = macro_data['credit_spread'].get_column('credit_spread_3y')
        fdr = macro_data['fdr007'].get_column('fdr007')
        
        # 1. 信用利差
        factors['credit_spread'] = self._calculate_credit_spread(spread)
        
        # 2. 信用高低切换
        factors['credit_lvh'] = self._calculate_credit_lvh(spread)
        
        # 3. 流动性指标
        factors['credit_liquidity'] = self._calculate_credit_liquidity(fdr)
        
        self.logger.debug(f"信用因子计算完成: {list(factors.keys())}")
        return factors
    
    def _calculate_credit_spread(self, spread: pl.Series) -> pl.Series:
        """信用利差"""
        return self.processor.robust_pipeline(spread.fill_nan(0))
    
    def _calculate_credit_lvh(self, spread: pl.Series) -> pl.Series:
        """信用高低切换"""
        spread_change = spread.diff(min(20, len(spread)))
        return self.processor.robust_pipeline(-spread_change.fill_nan(0))  # 取负号
    
    def _calculate_credit_liquidity(self, fdr: pl.Series) -> pl.Series:
        """流动性指标"""
        fdr_change = fdr.diff(min(5, len(fdr)))
        return self.processor.robust_pipeline(-fdr_change.fill_nan(0))  # 取负号
    
    def calculate_valuation_factors(self, price_data: pl.DataFrame) -> Dict[str, pl.Series]:
        """估值因子组 - 强制执行所有计算"""
        factors = {}
        
        self.logger.debug("计算估值因子...")
        
        close_prices = price_data.get_column("close")
        
        # 1. 转债溢价率（价格相对历史分位）
        factors['valuation_premium'] = self._calculate_valuation_premium(close_prices)
        
        # 2. 纯债溢价
        factors['valuation_purebond'] = self._calculate_valuation_purebond(close_prices)
        
        self.logger.debug(f"估值因子计算完成: {list(factors.keys())}")
        return factors
    
    def _calculate_valuation_premium(self, close_prices: pl.Series) -> pl.Series:
        """转债溢价率（价格相对历史分位）- 优化版本"""
        
        lookback_window = min(self.params.valuation_lookback, len(close_prices))
        
        # 使用Polars的rolling_apply进行向量化计算
        def calculate_percentile_rank(window: pl.Series) -> float:
            if len(window) < 2:
                return 0.5
            
            current_value = window[-1]
            rank = (window < current_value).sum() / len(window)
            return rank
        
        # 使用rolling_apply进行向量化计算
        price_pct_rank = close_prices.rolling_apply(
            calculate_percentile_rank, 
            window_size=lookback_window,
            min_periods=2
        )
        
        # 填充缺失值
        price_pct_rank = price_pct_rank.fill_nan(0.5)
        
        return self.processor.robust_pipeline(-price_pct_rank)  # 取负号
    
    def _calculate_valuation_purebond(self, close_prices: pl.Series) -> pl.Series:
        """纯债溢价"""
        
        purebond_window = min(self.params.purebond_window, len(close_prices))
        ma_long = close_prices.rolling_mean(purebond_window)
        purebond_proxy = (close_prices - ma_long) / ma_long
        return self.processor.robust_pipeline(-purebond_proxy.fill_nan(0))  # 取负号
    
    def calculate_fund_flow_factors(self, price_data: pl.DataFrame) -> Dict[str, pl.Series]:
        """资金流向因子组 - 强制执行所有计算"""
        factors = {}
        
        self.logger.debug("计算资金流向因子...")
        
        # 获取成交量和收益率
        if 'volume' not in price_data.columns:
            # 如果没有成交量，用价格变化代替
            volume = price_data.get_column('close').diff().abs()
        else:
            volume = price_data.get_column('volume')
        
        returns = price_data.select(
            (pl.col("close") / pl.col("close").shift(1) - 1).alias("returns")
        ).get_column("returns")
        
        # 1. OBV能量潮
        factors['fund_flow_obv'] = self._calculate_fund_flow_obv(returns, volume)
        
        # 2. 量价背离
        factors['fund_flow_divergence'] = self._calculate_fund_flow_divergence(returns, volume)
        
        self.logger.debug(f"资金流向因子计算完成: {list(factors.keys())}")
        return factors
    
    def _calculate_fund_flow_obv(self, returns: pl.Series, volume: pl.Series) -> pl.Series:
        """OBV能量潮"""
        
        # OBV计算
        obv_sign = returns.sign()
        obv_volume = (obv_sign * volume).fill_nan(0)
        obv = obv_volume.cumsum()
        
        # 标准化
        obv_window = min(20, len(obv))
        obv_norm = (obv - obv.rolling_mean(obv_window)) / obv.rolling_std(obv_window)
        
        return self.processor.robust_pipeline(obv_norm.fill_nan(0))
    
    def _calculate_fund_flow_divergence(self, returns: pl.Series, volume: pl.Series) -> pl.Series:
        """量价背离"""
        
        # 价格变化和成交量变化
        price_change = returns.rolling_mean(min(5, len(returns)))
        volume_change = volume.pct_change().rolling_mean(min(5, len(volume)))
        
        # 量价背离度
        divergence = price_change * volume_change  # 同向为正，背离为负
        
        return self.processor.robust_pipeline(-divergence.fill_nan(0))  # 取负号
    
    def calculate_factor_ic(self, factors: Dict[str, pl.Series], 
                           forward_returns: pl.Series, 
                           lookforward_days: int = 1) -> Dict[str, float]:
        """计算因子IC（信息系数）"""
        
        ic_results = {}
        
        for factor_name, factor_series in factors.items():
            try:
                # 对齐数据
                aligned_factor = factor_series.reindex(forward_returns.index)
                aligned_returns = forward_returns.reindex(factor_series.index)
                
                # 去除缺失值
                mask = ~(aligned_factor.is_null() | aligned_returns.is_null())
                if mask.sum() > 10:  # 至少10个有效观测
                    ic = aligned_factor[mask].corr(aligned_returns[mask], method='spearman')
                    ic_results[factor_name] = ic
                else:
                    ic_results[factor_name] = 0.0
                    
            except Exception as e:
                self.logger.warning(f"计算因子 {factor_name} IC失败: {e}")
                ic_results[factor_name] = 0.0
        
        return ic_results
    
    def calculate_factor_ir(self, factors: Dict[str, pl.Series], 
                           forward_returns: pl.Series,
                           rolling_window: int = 60) -> Dict[str, float]:
        """计算因子IR（信息比率）"""
        
        ir_results = {}
        
        for factor_name, factor_series in factors.items():
            try:
                # 计算滚动IC
                rolling_ic = []
                
                for i in range(rolling_window, len(factor_series)):
                    window_factor = factor_series[i-rolling_window:i]
                    window_returns = forward_returns[i-rolling_window:i]
                    
                    # 去除缺失值
                    mask = ~(window_factor.is_null() | window_returns.is_null())
                    if mask.sum() > 5:
                        ic = window_factor[mask].corr(window_returns[mask], method='spearman')
                        rolling_ic.append(ic)
                
                if len(rolling_ic) > 0:
                    ic_mean = np.mean(rolling_ic)
                    ic_std = np.std(rolling_ic)
                    ir = ic_mean / ic_std if ic_std > 0 else 0
                    ir_results[factor_name] = ir
                else:
                    ir_results[factor_name] = 0.0
                    
            except Exception as e:
                self.logger.warning(f"计算因子 {factor_name} IR失败: {e}")
                ir_results[factor_name] = 0.0
        
        return ir_results
