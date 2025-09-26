#!/usr/bin/env python3
"""
单轮回测脚本

使用方法：
python scripts/run_backtest.py --config config/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import load_config, setup_logging, StrategyParams
from data_manager import DataManager
from signal import SignalGenerator
from emotion_kernel import EmotionKernel
from executor import PositionExecutor
from backtester import VectorBTBacktester, PerformanceAnalyzer


def main():
    """主函数"""
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='运行Sigmoid-IVRV策略回测')
    parser.add_argument('--config', type=str, default='config/config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--start-date', type=str, default=None,
                       help='开始日期 (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                       help='结束日期 (YYYY-MM-DD)')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='输出目录')
    parser.add_argument('--verbose', action='store_true',
                       help='详细输出')
    
    args = parser.parse_args()
    
    # 设置日志
    log_level = 'DEBUG' if args.verbose else 'INFO'
    logger = setup_logging(log_level)
    
    try:
        # 加载配置
        logger.info("加载配置文件...")
        config = load_config(args.config)
        
        # 覆盖日期参数
        if args.start_date:
            config['data']['start_date'] = args.start_date
        if args.end_date:
            config['data']['end_date'] = args.end_date
        
        # 创建输出目录
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建策略参数
        strategy_params = StrategyParams(
            hampel_window=config['preprocess']['hampel_window'],
            hampel_sigma=config['preprocess']['hampel_sigma'],
            winsor_lower=config['preprocess']['winsor_lower'],
            winsor_upper=config['preprocess']['winsor_upper'],
            zscore_window=config['preprocess']['zscore_window'],
            trend_window=config['factors']['trend_window'],
            trend_halflife=config['factors']['trend_halflife'],
            breadth_window=config['factors']['breadth_window'],
            vol_window=config['factors']['vol_window'],
            rate_momentum_window=config['factors']['rate_momentum_window'],
            valuation_lookback=config['factors']['valuation_lookback'],
            purebond_window=config['factors']['purebond_window'],
            iv_rv_rolling=config['emotion_kernel']['iv_rv_rolling'],
            spike_penalty_alpha=config['emotion_kernel']['spike_penalty_alpha'],
            risk_aversion_beta=config['emotion_kernel']['risk_aversion_beta'],
            emotion_smooth_window=config['emotion_kernel']['emotion_smooth_window'],
            sigmoid_slope=config['mapping']['sigmoid_slope'],
            position_smooth_alpha=config['execution']['position_smooth_alpha'],
            max_daily_change=config['execution']['max_daily_change'],
            dead_zone_threshold=config['execution']['dead_zone_threshold'],
            circuit_breaker_threshold=config['execution']['circuit_breaker_threshold'],
            lockdown_position=config['execution']['lockdown_position'],
            recovery_days=config['execution']['recovery_days'],
            cost_bps=config['cost']['cost_bps'],
            main_factor_weights=config['weights']['main'],
            equity_sub_weights=config['weights']['equity'],
            rate_sub_weights=config['weights']['rate'],
            credit_sub_weights=config['weights']['credit'],
            valuation_sub_weights=config['weights']['valuation'],
            fund_flow_sub_weights=config['weights']['fund_flow']
        )
        
        # 1. 数据获取
        logger.info("获取数据...")
        data_manager = DataManager(config)
        price_data = data_manager.fetch_cb_data(
            config['data']['start_date'], 
            config['data']['end_date']
        )
        macro_data = data_manager.fetch_macro_data(
            config['data']['start_date'], 
            config['data']['end_date']
        )
        
        # 对齐宏观数据
        macro_data = data_manager.align_macro_data(price_data, macro_data)
        
        logger.info(f"数据获取完成: 价格数据 {len(price_data)} 行, 宏观数据 {len(macro_data)} 个")
        
        # 2. 信号生成
        logger.info("生成交易信号...")
        signal_generator = SignalGenerator(strategy_params)
        signals = signal_generator.generate_signals(price_data, macro_data)
        
        # 3. 情绪核计算
        logger.info("计算IV-RV情绪核...")
        emotion_kernel = EmotionKernel(strategy_params)
        emotion_score = emotion_kernel.calculate_emotion_score(price_data)
        
        # 4. 执行约束
        logger.info("应用执行约束...")
        executor = PositionExecutor(strategy_params)
        final_position = executor.apply_execution_constraints(
            signals.get_column('base_position'), 
            emotion_score, 
            price_data
        )
        
        # 更新信号
        signals = signals.with_columns([
            pl.Series('emotion_score', emotion_score),
            pl.Series('final_position', final_position)
        ])
        
        # 5. 回测执行
        logger.info("执行回测...")
        backtester = VectorBTBacktester(strategy_params)
        portfolio = backtester.run_backtest(price_data, signals)
        
        # 6. 性能分析
        logger.info("分析性能...")
        metrics = backtester.calculate_metrics(portfolio)
        
        # 7. 生成报告
        logger.info("生成性能报告...")
        performance_report = backtester.generate_performance_report(portfolio)
        
        # 8. 保存结果
        logger.info("保存结果...")
        
        # 保存信号数据
        signals.to_pandas().to_csv(output_dir / 'signals.csv', index=False)
        
        # 保存性能指标
        import json
        with open(output_dir / 'metrics.json', 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
        
        # 保存完整报告
        with open(output_dir / 'performance_report.json', 'w', encoding='utf-8') as f:
            json.dump(performance_report, f, indent=2, ensure_ascii=False, default=str)
        
        # 9. 输出结果
        logger.info("="*60)
        logger.info("回测结果摘要")
        logger.info("="*60)
        logger.info(f"总收益率: {metrics.get('total_return', 0):.2%}")
        logger.info(f"年化收益率: {metrics.get('annual_return', 0):.2%}")
        logger.info(f"年化波动率: {metrics.get('annual_volatility', 0):.2%}")
        logger.info(f"夏普比率: {metrics.get('sharpe_ratio', 0):.3f}")
        logger.info(f"最大回撤: {metrics.get('max_drawdown', 0):.2%}")
        logger.info(f"卡玛比率: {metrics.get('calmar_ratio', 0):.3f}")
        logger.info(f"索提诺比率: {metrics.get('sortino_ratio', 0):.3f}")
        logger.info(f"胜率: {metrics.get('win_rate', 0):.2%}")
        logger.info(f"年化换手率: {metrics.get('annual_turnover', 0):.1f}")
        
        logger.info(f"\n结果已保存到: {output_dir}")
        logger.info("回测完成！")
        
    except Exception as e:
        logger.error(f"回测失败: {e}")
        raise


if __name__ == "__main__":
    main()
