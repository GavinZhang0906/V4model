"""
稳健数据预处理管线

实现三段式稳健处理：
1. Hampel 滤波（去极值）
2. Winsor 截尾（分位截尾）
3. 滚动 Z-score 标准化
"""

import logging
import numpy as np
import polars as pl
from typing import Union, Optional
from scipy import stats

try:
    from sktime.transformations.series.outlier_detection import HampelFilter
    SKTIME_AVAILABLE = True
except ImportError:
    SKTIME_AVAILABLE = False
    logging.warning("sktime not available, using custom Hampel filter")

from .utils import StrategyParams


class RobustProcessor:
    """稳健数据处理器 - 实现Hampel + Winsor + Z-score管线"""
    
    def __init__(self, params: StrategyParams):
        self.params = params
        self.logger = logging.getLogger(__name__)
    
    def hampel_filter(self, series: pl.Series, window: int = None, sigma: int = None) -> pl.Series:
        """Hampel滤波器 - 去除极值"""
        
        window = window or self.params.hampel_window
        sigma = sigma or self.params.hampel_sigma
        
        if SKTIME_AVAILABLE:
            return self._sktime_hampel_filter(series, window, sigma)
        else:
            return self._custom_hampel_filter(series, window, sigma)
    
    def _sktime_hampel_filter(self, series: pl.Series, window: int, sigma: int) -> pl.Series:
        """使用sktime的Hampel滤波器"""
        try:
            filter_obj = HampelFilter(window_length=window, n_sigma=sigma)
            
            # 转换为pandas进行处理
            pd_series = series.to_pandas()
            filtered = filter_obj.fit_transform(pd_series)
            
            return pl.from_pandas(filtered, schema=[series.name])
            
        except Exception as e:
            self.logger.warning(f"sktime Hampel filter failed: {e}, using custom implementation")
            return self._custom_hampel_filter(series, window, sigma)
    
    def _custom_hampel_filter(self, series: pl.Series, window: int, sigma: int) -> pl.Series:
        """自定义Hampel滤波实现"""
        
        pd_series = series.to_pandas()
        n = len(pd_series)
        filtered = pd_series.copy()
        
        # 处理边界情况
        if n < window:
            self.logger.warning(f"数据长度 {n} 小于窗口 {window}，跳过Hampel滤波")
            return pl.from_pandas(filtered.to_frame(), schema=[series.name]).get_column(series.name)
        
        # 滑动窗口处理
        for i in range(window, n - window):
            window_data = pd_series[i-window:i+window+1]
            
            # 计算中位数和MAD
            median_val = np.median(window_data)
            mad = np.median(np.abs(window_data - median_val))
            threshold = sigma * mad * 1.4826  # 1.4826是正态分布的修正因子
            
            # 标记异常值
            if np.abs(pd_series[i] - median_val) > threshold:
                filtered[i] = median_val
        
        return pl.from_pandas(filtered.to_frame(), schema=[series.name]).get_column(series.name)
    
    def winsorize(self, series: pl.Series, lower: float = None, upper: float = None) -> pl.Series:
        """Winsor化处理 - 分位截尾"""
        
        lower = lower or self.params.winsor_lower
        upper = upper or self.params.winsor_upper
        
        # 计算分位数
        lower_bound = series.quantile(lower)
        upper_bound = series.quantile(upper)
        
        # 截尾处理
        winsorized = series.clip(
            lower_bound=lower_bound,
            upper_bound=upper_bound
        )
        
        return winsorized
    
    def rolling_zscore(self, series: pl.Series, window: int = None) -> pl.Series:
        """滚动标准化 - Z-score"""
        
        window = window or self.params.zscore_window
        
        # 计算滚动均值和标准差
        rolling_mean = series.rolling_mean(window)
        rolling_std = series.rolling_std(window)
        
        # 避免除零
        rolling_std = rolling_std.replace(0.0, 1.0)
        
        # 标准化
        zscore = (series - rolling_mean) / rolling_std
        
        return zscore
    
    def robust_pipeline(self, series: pl.Series, 
                       hampel_window: int = None, hampel_sigma: int = None,
                       winsor_lower: float = None, winsor_upper: float = None,
                       zscore_window: int = None) -> pl.Series:
        """完整稳健处理管线"""
        
        self.logger.debug(f"开始稳健处理管线，数据长度: {len(series)}")
        
        # 1. Hampel去极值
        step1 = self.hampel_filter(series, hampel_window, hampel_sigma)
        self.logger.debug(f"Hampel滤波完成，异常值处理: {len(series)} -> {len(step1)}")
        
        # 2. Winsor截尾
        step2 = self.winsorize(step1, winsor_lower, winsor_upper)
        self.logger.debug(f"Winsor截尾完成")
        
        # 3. 滚动标准化
        step3 = self.rolling_zscore(step2, zscore_window)
        self.logger.debug(f"滚动Z-score标准化完成")
        
        return step3
    
    def batch_process(self, data_dict: dict) -> dict:
        """批量处理多个序列"""
        
        processed_dict = {}
        
        for key, series in data_dict.items():
            if isinstance(series, pl.Series):
                try:
                    processed_dict[key] = self.robust_pipeline(series)
                    self.logger.debug(f"处理序列 {key} 完成")
                except Exception as e:
                    self.logger.error(f"处理序列 {key} 失败: {e}")
                    # 返回原始序列
                    processed_dict[key] = series
            else:
                self.logger.warning(f"跳过非序列数据: {key}")
                processed_dict[key] = series
        
        return processed_dict
    
    def validate_processed_data(self, original: pl.Series, processed: pl.Series) -> dict:
        """验证处理后的数据质量"""
        
        validation_report = {
            'original_stats': {
                'mean': original.mean(),
                'std': original.std(),
                'min': original.min(),
                'max': original.max(),
                'null_count': original.null_count()
            },
            'processed_stats': {
                'mean': processed.mean(),
                'std': processed.std(),
                'min': processed.min(),
                'max': processed.max(),
                'null_count': processed.null_count()
            },
            'is_valid': True,
            'warnings': []
        }
        
        # 检查数据长度
        if len(original) != len(processed):
            validation_report['is_valid'] = False
            validation_report['warnings'].append(f"数据长度不匹配: {len(original)} vs {len(processed)}")
        
        # 检查异常值
        if processed.std() == 0:
            validation_report['warnings'].append("处理后数据标准差为0，可能存在过度处理")
        
        # 检查极值
        if abs(processed.max()) > 10 or abs(processed.min()) > 10:
            validation_report['warnings'].append("处理后数据存在极大值，可能处理不充分")
        
        return validation_report


class DataValidator:
    """数据验证器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_series_quality(self, series: pl.Series, 
                               min_observations: int = 50,
                               max_missing_ratio: float = 0.1,
                               max_outlier_ratio: float = 0.05) -> dict:
        """验证序列质量"""
        
        validation_report = {
            'total_observations': len(series),
            'missing_count': series.null_count(),
            'missing_ratio': series.null_count() / len(series),
            'outlier_count': 0,
            'outlier_ratio': 0.0,
            'is_valid': True,
            'quality_score': 0.0,
            'warnings': []
        }
        
        # 检查观测数量
        if len(series) < min_observations:
            validation_report['is_valid'] = False
            validation_report['warnings'].append(f"观测数量不足: {len(series)} < {min_observations}")
            return validation_report
        
        # 检查缺失率
        if validation_report['missing_ratio'] > max_missing_ratio:
            validation_report['is_valid'] = False
            validation_report['warnings'].append(f"缺失率过高: {validation_report['missing_ratio']:.2%} > {max_missing_ratio:.2%}")
            return validation_report
        
        # 检查异常值（使用IQR方法）
        if series.null_count() < len(series):
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outlier_mask = (series < lower_bound) | (series > upper_bound)
            validation_report['outlier_count'] = outlier_mask.sum()
            validation_report['outlier_ratio'] = validation_report['outlier_count'] / len(series)
            
            if validation_report['outlier_ratio'] > max_outlier_ratio:
                validation_report['warnings'].append(f"异常值比例过高: {validation_report['outlier_ratio']:.2%} > {max_outlier_ratio:.2%}")
        
        # 计算质量分数
        missing_penalty = validation_report['missing_ratio']
        outlier_penalty = validation_report['outlier_ratio']
        validation_report['quality_score'] = max(0, 1 - missing_penalty - outlier_penalty)
        
        return validation_report
    
    def validate_correlation(self, series1: pl.Series, series2: pl.Series,
                            min_correlation: float = 0.5) -> dict:
        """验证两个序列的相关性"""
        
        correlation_report = {
            'correlation': 0.0,
            'is_valid': True,
            'common_observations': 0,
            'warnings': []
        }
        
        # 对齐数据
        if len(series1) != len(series2):
            correlation_report['is_valid'] = False
            correlation_report['warnings'].append("序列长度不匹配")
            return correlation_report
        
        # 去除缺失值
        mask = ~(series1.is_null() | series2.is_null())
        series1_clean = series1.filter(mask)
        series2_clean = series2.filter(mask)
        
        correlation_report['common_observations'] = len(series1_clean)
        
        if len(series1_clean) < 10:
            correlation_report['is_valid'] = False
            correlation_report['warnings'].append("有效观测数量不足")
            return correlation_report
        
        # 计算相关性
        try:
            correlation = series1_clean.corr(series2_clean)
            correlation_report['correlation'] = correlation
            
            if abs(correlation) < min_correlation:
                correlation_report['is_valid'] = False
                correlation_report['warnings'].append(f"相关性过低: {correlation:.3f} < {min_correlation}")
            
        except Exception as e:
            correlation_report['is_valid'] = False
            correlation_report['warnings'].append(f"相关性计算失败: {str(e)}")
        
        return correlation_report


class DataTransformer:
    """数据变换器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def log_transform(self, series: pl.Series, add_constant: float = 1e-8) -> pl.Series:
        """对数变换"""
        return (series + add_constant).log()
    
    def sqrt_transform(self, series: pl.Series) -> pl.Series:
        """平方根变换"""
        return series.sqrt()
    
    def box_cox_transform(self, series: pl.Series, lambda_param: float = 0.0) -> pl.Series:
        """Box-Cox变换"""
        if lambda_param == 0:
            return series.log()
        else:
            return (series.pow(lambda_param) - 1) / lambda_param
    
    def standardize(self, series: pl.Series, method: str = 'zscore') -> pl.Series:
        """标准化"""
        if method == 'zscore':
            return (series - series.mean()) / series.std()
        elif method == 'minmax':
            return (series - series.min()) / (series.max() - series.min())
        elif method == 'robust':
            median = series.median()
            mad = (series - median).abs().median()
            return (series - median) / (1.4826 * mad)
        else:
            raise ValueError(f"不支持的标准化方法: {method}")
    
    def detrend(self, series: pl.Series, method: str = 'linear') -> pl.Series:
        """去趋势"""
        if method == 'linear':
            # 线性去趋势
            x = pl.Series(range(len(series)))
            slope = series.corr(x) * series.std() / x.std()
            trend = slope * x + (series.mean() - slope * x.mean())
            return series - trend
        elif method == 'difference':
            # 差分去趋势
            return series.diff()
        else:
            raise ValueError(f"不支持的去趋势方法: {method}")
    
    def seasonal_adjustment(self, series: pl.Series, period: int = 252) -> pl.Series:
        """季节性调整（简化版）"""
        # 计算季节性成分
        seasonal = series.rolling_mean(period)
        # 去除季节性
        return series - seasonal
