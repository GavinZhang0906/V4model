"""
Sigmoid-IVRV 可转债战术择时策略

基于五维因子体系的可转债战术择时策略，采用 Sigmoid 非线性映射和 IV-RV 情绪核叠加。
"""

__version__ = "1.0.0"
__author__ = "Quant Team"
__email__ = "quant@example.com"

from .data_manager import DataManager
from .processors import RobustProcessor
from .factors import FactorEngine
from .signal import SignalGenerator
from .emotion_kernel import EmotionKernel
from .executor import PositionExecutor
from .backtester import VectorBTBacktester
from .optimize import WalkForwardOptimizer, ParameterOptimizer
from .utils import StrategyParams, load_config, setup_logging

__all__ = [
    "DataManager",
    "RobustProcessor", 
    "FactorEngine",
    "SignalGenerator",
    "EmotionKernel",
    "PositionExecutor",
    "VectorBTBacktester",
    "WalkForwardOptimizer",
    "ParameterOptimizer",
    "StrategyParams",
    "load_config",
    "setup_logging",
]
