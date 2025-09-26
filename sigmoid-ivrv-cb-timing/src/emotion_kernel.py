"""
IV-RV 情绪核模块

实现三段核设计：
1. 倒U核（"中等波最好"）
2. 尖刺惩罚（防极端风暴）
3. 风险厌恶（IV-RV越大越谨慎）

综合公式：
M_t = EMA(g(q_t) × p(Δ_t) × h(RV_t))
"""

import logging
import numpy as np
import polars as pl
from typing import Optional, Dict, Any
from scipy.special import expit

from .utils import StrategyParams


class EmotionKernel:
    """IV-RV波动差情绪核"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
    
    def calculate_emotion_score(self, price_data: pl.DataFrame, 
                               iv_data: Optional[pl.DataFrame] = None) -> pl.Series:
        """计算综合情绪分数"""
        
        self.logger.debug("开始计算IV-RV情绪核...")
        
        # 计算RV (实现波动率)
        rv_30 = self._calculate_realized_volatility(price_data)
        
        # 获取或模拟IV数据
        iv_30 = self._get_implied_volatility(price_data, iv_data)
        
        # 计算衍生特征
        q_t = self._calculate_percentile_rank(iv_30, self.params.iv_rv_rolling)
        delta_rv = self._calculate_volatility_change(rv_30)
        vrp = self._calculate_volatility_risk_premium(iv_30, rv_30)
        
        # 三段核计算
        g_q = self._calculate_inverse_u_kernel(q_t)
        p_t = self._calculate_spike_penalty(delta_rv)
        h_t = self._calculate_risk_aversion(vrp)
        
        # 综合情绪分
        emotion_raw = g_q * p_t * h_t
        
        # EMA平滑
        emotion_smooth = emotion_raw.ewm_mean(span=self.params.emotion_smooth_window)
        
        # 最终情绪分数
        emotion_score = emotion_smooth.clip(lower_bound=0.1, upper_bound=1.0)
        
        self.logger.debug("IV-RV情绪核计算完成")
        return emotion_score
    
    def _calculate_realized_volatility(self, price_data: pl.DataFrame) -> pl.Series:
        """计算实现波动率"""
        
        returns = price_data.select(
            (pl.col("close") / pl.col("close").shift(1) - 1).alias("returns")
        ).get_column("returns")
        
        # 30日滚动年化波动率
        rv_30 = returns.rolling_std(30) * np.sqrt(252)
        
        return rv_30.fill_nan(0)
    
    def _get_implied_volatility(self, price_data: pl.DataFrame, 
                               iv_data: Optional[pl.DataFrame] = None) -> pl.Series:
        """获取隐含波动率 - 使用真实数据或基于历史波动率估算"""
        
        if iv_data is not None and 'iv' in iv_data.columns:
            # 使用真实IV数据
            return iv_data.get_column('iv')
        else:
            # 基于历史波动率估算IV（不使用随机噪声）
            rv_30 = self._calculate_realized_volatility(price_data)
            
            # 使用历史波动率的滚动均值作为IV的代理
            # 这比随机噪声更合理，因为IV通常反映市场对未来波动率的预期
            iv_30 = rv_30.rolling_mean(60)  # 使用60日滚动均值
            
            # 如果数据不足，使用当前RV作为IV
            iv_30 = iv_30.fill_nan(rv_30)
            
            return iv_30.fill_nan(0)
    
    def _calculate_percentile_rank(self, series: pl.Series, window: int) -> pl.Series:
        """计算滚动百分位排名 - 优化版本"""
        
        # 使用Polars的rolling_apply进行向量化计算
        def calculate_percentile_rank(window_data: pl.Series) -> float:
            if len(window_data) < 2:
                return 0.5
            
            current_value = window_data[-1]
            rank = (window_data < current_value).sum() / len(window_data)
            return rank
        
        # 使用rolling_apply进行向量化计算
        ranks = series.rolling_apply(
            calculate_percentile_rank,
            window_size=window,
            min_periods=2
        )
        
        # 填充缺失值
        ranks = ranks.fill_nan(0.5)
        
        return ranks
    
    def _calculate_volatility_change(self, rv_30: pl.Series) -> pl.Series:
        """计算波动率变化"""
        
        # 5日变化
        delta_rv = rv_30 - rv_30.shift(5)
        
        return delta_rv.fill_nan(0)
    
    def _calculate_volatility_risk_premium(self, iv_30: pl.Series, rv_30: pl.Series) -> pl.Series:
        """计算波动率风险溢价"""
        
        vrp = iv_30 - rv_30
        
        return vrp.fill_nan(0)
    
    def _calculate_inverse_u_kernel(self, q_t: pl.Series) -> pl.Series:
        """倒U核（"中等波最好"）"""
        
        # g(q_t) = 1 - 4(q_t - 0.5)²
        g_q = 1 - 4 * (q_t - 0.5) ** 2
        
        # 确保在[0,1]范围内
        g_q = g_q.clip(lower_bound=0, upper_bound=1)
        
        return g_q
    
    def _calculate_spike_penalty(self, delta_rv: pl.Series) -> pl.Series:
        """尖刺惩罚"""
        
        # 计算delta_rv的z-score
        delta_rv_mean = delta_rv.rolling_mean(60)
        delta_rv_std = delta_rv.rolling_std(60)
        
        # 避免除零
        delta_rv_std = delta_rv_std.replace(0.0, 1.0)
        
        delta_rv_zscore = (delta_rv - delta_rv_mean) / delta_rv_std
        
        # 只考虑正向变化（尖刺）
        delta_rv_zscore_positive = delta_rv_zscore.clip(lower_bound=0)
        
        # 尖刺惩罚：p_t = clip(1 - α * z*, 0, 1)
        p_t = (1 - self.params.spike_penalty_alpha * delta_rv_zscore_positive).clip(lower_bound=0, upper_bound=1)
        
        return p_t
    
    def _calculate_risk_aversion(self, vrp: pl.Series) -> pl.Series:
        """风险厌恶"""
        
        # 计算VRP的z-score
        vrp_mean = vrp.rolling_mean(60)
        vrp_std = vrp.rolling_std(60)
        
        # 避免除零
        vrp_std = vrp_std.replace(0.0, 1.0)
        
        vrp_zscore = (vrp - vrp_mean) / vrp_std
        
        # 风险厌恶：h_t = σ(-β * Z(VRP_t))
        h_t = expit(-self.params.risk_aversion_beta * vrp_zscore)
        
        return h_t
    
    def calculate_emotion_components(self, price_data: pl.DataFrame, 
                                   iv_data: Optional[pl.DataFrame] = None) -> Dict[str, pl.Series]:
        """计算情绪核各组件"""
        
        # 计算基础数据
        rv_30 = self._calculate_realized_volatility(price_data)
        iv_30 = self._get_implied_volatility(price_data, iv_data)
        
        # 计算衍生特征
        q_t = self._calculate_percentile_rank(iv_30, self.params.iv_rv_rolling)
        delta_rv = self._calculate_volatility_change(rv_30)
        vrp = self._calculate_volatility_risk_premium(iv_30, rv_30)
        
        # 计算各组件
        components = {
            'iv_30': iv_30,
            'rv_30': rv_30,
            'q_t': q_t,
            'delta_rv': delta_rv,
            'vrp': vrp,
            'inverse_u': self._calculate_inverse_u_kernel(q_t),
            'spike_penalty': self._calculate_spike_penalty(delta_rv),
            'risk_aversion': self._calculate_risk_aversion(vrp)
        }
        
        return components
    
    def analyze_emotion_regime(self, emotion_score: pl.Series) -> Dict[str, Any]:
        """分析情绪状态"""
        
        analysis = {
            'mean_emotion': emotion_score.mean(),
            'std_emotion': emotion_score.std(),
            'min_emotion': emotion_score.min(),
            'max_emotion': emotion_score.max(),
            'emotion_skewness': emotion_score.skew(),
            'emotion_kurtosis': emotion_score.kurtosis()
        }
        
        # 情绪状态分类
        high_emotion_threshold = 0.7
        low_emotion_threshold = 0.3
        
        high_emotion_ratio = (emotion_score > high_emotion_threshold).sum() / len(emotion_score)
        low_emotion_ratio = (emotion_score < low_emotion_threshold).sum() / len(emotion_score)
        neutral_emotion_ratio = 1 - high_emotion_ratio - low_emotion_ratio
        
        analysis['emotion_regime'] = {
            'high_emotion_ratio': high_emotion_ratio,
            'low_emotion_ratio': low_emotion_ratio,
            'neutral_emotion_ratio': neutral_emotion_ratio
        }
        
        # 情绪稳定性
        rolling_emotion = emotion_score.rolling_std(20)
        analysis['emotion_stability'] = -rolling_emotion.mean()  # 负数表示越稳定越好
        
        return analysis
    
    def calculate_emotion_ic(self, emotion_score: pl.Series, 
                            forward_returns: pl.Series) -> float:
        """计算情绪核IC"""
        
        # 对齐数据
        aligned_emotion = emotion_score.reindex(forward_returns.index)
        aligned_returns = forward_returns.reindex(emotion_score.index)
        
        # 去除缺失值
        mask = ~(aligned_emotion.is_null() | aligned_returns.is_null())
        if mask.sum() > 10:
            ic = aligned_emotion[mask].corr(aligned_returns[mask], method='spearman')
            return ic
        else:
            return 0.0
    
    def calculate_emotion_decay(self, emotion_score: pl.Series, 
                               forward_returns: pl.Series,
                               max_lookforward: int = 20) -> List[float]:
        """计算情绪核衰减"""
        
        decay_curve = []
        
        for lookforward in range(1, max_lookforward + 1):
            # 计算未来收益
            future_returns = forward_returns.shift(-lookforward)
            
            # 对齐数据
            aligned_emotion = emotion_score.reindex(future_returns.index)
            aligned_returns = future_returns.reindex(emotion_score.index)
            
            # 去除缺失值
            mask = ~(aligned_emotion.is_null() | aligned_returns.is_null())
            if mask.sum() > 10:
                ic = aligned_emotion[mask].corr(aligned_returns[mask], method='spearman')
                decay_curve.append(ic)
            else:
                decay_curve.append(0.0)
        
        return decay_curve


class EmotionKernelOptimizer:
    """情绪核优化器"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
    
    def optimize_parameters(self, price_data: pl.DataFrame, 
                          forward_returns: pl.Series,
                          parameter_ranges: Optional[Dict[str, tuple]] = None) -> Dict[str, float]:
        """优化情绪核参数"""
        
        if parameter_ranges is None:
            parameter_ranges = {
                'spike_penalty_alpha': (0.1, 0.6),
                'risk_aversion_beta': (0.3, 1.2),
                'emotion_smooth_window': (5, 30)
            }
        
        best_params = {}
        best_ic = -999
        
        # 网格搜索优化
        alpha_range = np.linspace(parameter_ranges['spike_penalty_alpha'][0], 
                                 parameter_ranges['spike_penalty_alpha'][1], 10)
        beta_range = np.linspace(parameter_ranges['risk_aversion_beta'][0], 
                                parameter_ranges['risk_aversion_beta'][1], 10)
        window_range = range(parameter_ranges['emotion_smooth_window'][0], 
                            parameter_ranges['emotion_smooth_window'][1] + 1, 5)
        
        for alpha in alpha_range:
            for beta in beta_range:
                for window in window_range:
                    # 创建临时参数
                    temp_params = StrategyParams(
                        spike_penalty_alpha=alpha,
                        risk_aversion_beta=beta,
                        emotion_smooth_window=window
                    )
                    
                    # 计算情绪核
                    emotion_kernel = EmotionKernel(temp_params)
                    emotion_score = emotion_kernel.calculate_emotion_score(price_data)
                    
                    # 计算IC
                    ic = emotion_kernel.calculate_emotion_ic(emotion_score, forward_returns)
                    
                    if ic > best_ic:
                        best_ic = ic
                        best_params = {
                            'spike_penalty_alpha': alpha,
                            'risk_aversion_beta': beta,
                            'emotion_smooth_window': window
                        }
        
        self.logger.info(f"情绪核参数优化完成，最佳IC: {best_ic:.4f}")
        return best_params
    
    def validate_parameters(self, params: Dict[str, float]) -> bool:
        """验证参数合理性"""
        
        # 检查参数范围
        if not (0.1 <= params.get('spike_penalty_alpha', 0.3) <= 0.6):
            return False
        
        if not (0.3 <= params.get('risk_aversion_beta', 0.8) <= 1.2):
            return False
        
        if not (5 <= params.get('emotion_smooth_window', 10) <= 30):
            return False
        
        return True
