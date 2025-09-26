"""
工具函数和配置管理
"""

import yaml
import logging
import numpy as np
import polars as pl
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class StrategyParams:
    """策略参数配置类 - 层次化权重结构"""
    
    # 数据预处理参数
    hampel_window: int = 21
    hampel_sigma: int = 3
    winsor_lower: float = 0.025
    winsor_upper: float = 0.975
    zscore_window: int = 300
    
    # 因子计算参数
    trend_window: int = 20
    trend_halflife: int = 10
    breadth_window: int = 20
    vol_window: int = 20
    rate_momentum_window: int = 20
    valuation_lookback: int = 252
    purebond_window: int = 120
    
    # IV-RV情绪核参数
    iv_rv_rolling: int = 252
    spike_penalty_alpha: float = 0.3
    risk_aversion_beta: float = 0.8
    emotion_smooth_window: int = 10
    
    # Sigmoid映射参数
    sigmoid_slope: float = 2.0
    
    # 执行与风险控制
    position_smooth_alpha: float = 0.6
    max_daily_change: float = 0.10
    dead_zone_threshold: float = 0.02
    circuit_breaker_threshold: float = 2.5
    circuit_breaker_drawdown_threshold: float = -0.15  # 最大回撤阈值
    lockdown_position: float = 0.1
    recovery_days: int = 5
    
    # 交易成本
    cost_bps: float = 2.0
    
    # === 层次化因子权重结构 ===
    
    # 第一层：主因子权重（5个维度）
    main_factor_weights: Dict[str, float] = field(default_factory=lambda: {
        'equity': 0.30,      # 股性因子
        'rate': 0.25,        # 利率因子
        'credit': 0.20,      # 信用因子
        'valuation': 0.15,   # 估值因子
        'fund_flow': 0.10    # 资金流向因子
    })
    
    # 第二层：各主因子内部的子因子权重
    equity_sub_weights: Dict[str, float] = field(default_factory=lambda: {
        'equity_trend': 0.50,        # 趋势强度
        'equity_breadth': 0.30,      # 市场广度
        'equity_vol_supp': 0.20      # 波动压制
    })
    
    rate_sub_weights: Dict[str, float] = field(default_factory=lambda: {
        'rate_slope': 0.50,          # 利率曲线斜率
        'rate_momentum': 0.35,       # 利率动量
        'rate_volatility': 0.15      # 利率波动
    })
    
    credit_sub_weights: Dict[str, float] = field(default_factory=lambda: {
        'credit_spread': 0.50,       # 信用利差
        'credit_lvh': 0.25,          # 信用高低切换
        'credit_liquidity': 0.25     # 流动性指标
    })
    
    valuation_sub_weights: Dict[str, float] = field(default_factory=lambda: {
        'valuation_premium': 0.60,   # 转债溢价率
        'valuation_purebond': 0.40   # 纯债溢价
    })
    
    fund_flow_sub_weights: Dict[str, float] = field(default_factory=lambda: {
        'fund_flow_obv': 0.60,           # OBV能量潮
        'fund_flow_divergence': 0.40     # 量价背离
    })
    
    def get_flat_weights(self) -> Dict[str, float]:
        """将层次化权重展平为单层权重字典"""
        flat_weights = {}
        
        # 遍历每个主因子
        for main_factor, main_weight in self.main_factor_weights.items():
            # 获取对应的子权重字典
            sub_weights_attr = f"{main_factor}_sub_weights"
            if hasattr(self, sub_weights_attr):
                sub_weights = getattr(self, sub_weights_attr)
                
                # 计算每个子因子的最终权重 = 主权重 × 子权重
                for sub_factor, sub_weight in sub_weights.items():
                    flat_weights[sub_factor] = main_weight * sub_weight
        
        return flat_weights
    
    def normalize_weights(self):
        """归一化所有权重，确保各层权重和为1"""
        # 归一化主因子权重
        main_total = sum(self.main_factor_weights.values())
        if main_total > 0:
            for k in self.main_factor_weights:
                self.main_factor_weights[k] /= main_total
        
        # 归一化各子因子权重
        for main_factor in self.main_factor_weights.keys():
            sub_weights_attr = f"{main_factor}_sub_weights"
            if hasattr(self, sub_weights_attr):
                sub_weights = getattr(self, sub_weights_attr)
                sub_total = sum(sub_weights.values())
                if sub_total > 0:
                    for k in sub_weights:
                        sub_weights[k] /= sub_total


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """设置日志配置"""
    
    # 创建日志目录
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 配置日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 创建logger
    logger = logging.getLogger('sigmoid_ivrv')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # 清除现有处理器
    logger.handlers.clear()
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def validate_data_quality(data: pl.DataFrame, 
                         min_observations: int = 100,
                         max_missing_ratio: float = 0.1) -> Dict[str, Any]:
    """验证数据质量"""
    
    quality_report = {
        'total_observations': len(data),
        'missing_ratio': {},
        'outlier_ratio': {},
        'quality_score': 0.0,
        'is_valid': True
    }
    
    # 检查观测数量
    if len(data) < min_observations:
        quality_report['is_valid'] = False
        quality_report['error'] = f"数据量不足: {len(data)} < {min_observations}"
        return quality_report
    
    # 检查缺失率
    for col in data.columns:
        if col != 'date':  # 日期列除外
            missing_count = data[col].null_count()
            missing_ratio = missing_count / len(data)
            quality_report['missing_ratio'][col] = missing_ratio
            
            if missing_ratio > max_missing_ratio:
                quality_report['is_valid'] = False
                quality_report['error'] = f"列 {col} 缺失率过高: {missing_ratio:.2%} > {max_missing_ratio:.2%}"
                return quality_report
    
    # 计算质量分数
    avg_missing_ratio = np.mean(list(quality_report['missing_ratio'].values()))
    quality_report['quality_score'] = max(0, 1 - avg_missing_ratio)
    
    return quality_report


def cross_validate_sources(data1: pl.DataFrame, 
                          data2: pl.DataFrame,
                          min_correlation: float = 0.7) -> Dict[str, Any]:
    """跨数据源验证"""
    
    validation_report = {
        'correlation': {},
        'is_consistent': True,
        'error': None
    }
    
    # 对齐数据
    common_dates = set(data1['date']) & set(data2['date'])
    if len(common_dates) < 50:  # 至少50个共同日期
        validation_report['is_consistent'] = False
        validation_report['error'] = "共同日期数量不足"
        return validation_report
    
    # 计算相关性
    for col in data1.columns:
        if col != 'date' and col in data2.columns:
            try:
                # 对齐数据并计算相关性
                aligned_data1 = data1.filter(pl.col('date').is_in(common_dates)).sort('date')
                aligned_data2 = data2.filter(pl.col('date').is_in(common_dates)).sort('date')
                
                corr = aligned_data1[col].corr(aligned_data2[col])
                validation_report['correlation'][col] = corr
                
                if abs(corr) < min_correlation:
                    validation_report['is_consistent'] = False
                    validation_report['error'] = f"列 {col} 相关性过低: {corr:.3f} < {min_correlation}"
                    
            except Exception as e:
                validation_report['is_consistent'] = False
                validation_report['error'] = f"计算相关性时出错: {str(e)}"
    
    return validation_report


def get_trading_dates(start_date: str, end_date: str) -> pl.Series:
    """获取交易日历"""
    # 这里简化处理，实际应该使用交易日历
    dates = pl.date_range(start_date, end_date, "1d", eager=True)
    return dates


def align_data_to_trading_calendar(data: pl.DataFrame, 
                                 trading_dates: pl.Series) -> pl.DataFrame:
    """将数据对齐到交易日历"""
    
    # 转换为pandas进行对齐（polars的对齐功能有限）
    data_pd = data.to_pandas()
    trading_dates_pd = trading_dates.to_pandas()
    
    # 设置日期为索引
    data_pd['date'] = pd.to_datetime(data_pd['date'])
    data_pd = data_pd.set_index('date')
    
    # 重新索引到交易日历
    aligned_data = data_pd.reindex(trading_dates_pd)
    
    # 前向填充缺失值
    aligned_data = aligned_data.fillna(method='ffill')
    
    # 转换回polars
    aligned_data = aligned_data.reset_index()
    aligned_data.columns = ['date'] + list(aligned_data.columns[1:])
    
    return pl.from_pandas(aligned_data)


def calculate_returns(prices: pl.Series) -> pl.Series:
    """计算收益率"""
    return (prices / prices.shift(1) - 1).fill_nan(0)


def calculate_volatility(returns: pl.Series, window: int = 20) -> pl.Series:
    """计算滚动波动率"""
    return returns.rolling_std(window) * np.sqrt(252)


def calculate_sharpe_ratio(returns: pl.Series) -> float:
    """计算夏普比率"""
    if returns.std() == 0:
        return 0.0
    return returns.mean() / returns.std() * np.sqrt(252)


def calculate_max_drawdown(returns: pl.Series) -> float:
    """计算最大回撤"""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def format_percentage(value: float, decimals: int = 2) -> str:
    """格式化百分比"""
    return f"{value:.{decimals}%}"


def format_number(value: float, decimals: int = 4) -> str:
    """格式化数字"""
    return f"{value:.{decimals}f}"


def save_results(results: Dict[str, Any], filepath: str):
    """保存结果到文件"""
    import json
    import pickle
    
    file_path = Path(filepath)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if file_path.suffix == '.json':
        # 保存为JSON（可读性好，但无法保存复杂对象）
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, (dict, list, str, int, float, bool)):
                serializable_results[key] = value
            else:
                serializable_results[key] = str(type(value))
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)
    
    elif file_path.suffix == '.pkl':
        # 保存为pickle（可保存复杂对象）
        with open(file_path, 'wb') as f:
            pickle.dump(results, f)
    
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")


def load_results(filepath: str) -> Dict[str, Any]:
    """加载结果文件"""
    import json
    import pickle
    
    file_path = Path(filepath)
    
    if file_path.suffix == '.json':
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    elif file_path.suffix == '.pkl':
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")
