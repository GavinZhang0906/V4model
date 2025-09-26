#!/usr/bin/env python3
"""
参数优化脚本

使用方法：
python scripts/run_optimize.py --config config/config.yaml --stage core
"""

import argparse
import logging
import sys
from pathlib import Path
import json
import pandas as pd

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import load_config, setup_logging, StrategyParams
from data_manager import DataManager
from optimize import WalkForwardOptimizer, ParameterOptimizer, RobustnessValidator


def main():
    """主函数"""
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='运行Sigmoid-IVRV策略参数优化')
    parser.add_argument('--config', type=str, default='config/config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--stage', type=str, default='core',
                       choices=['core', 'factor', 'sub_weight', 'full'],
                       help='优化阶段')
    parser.add_argument('--method', type=str, default='walk_forward',
                       choices=['walk_forward', 'single_optimize'],
                       help='优化方法')
    parser.add_argument('--start-date', type=str, default=None,
                       help='开始日期 (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                       help='结束日期 (YYYY-MM-DD)')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='输出目录')
    parser.add_argument('--n-trials', type=int, default=None,
                       help='优化试验次数')
    parser.add_argument('--timeout', type=int, default=None,
                       help='优化超时时间(秒)')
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
        
        # 覆盖参数
        if args.start_date:
            config['data']['start_date'] = args.start_date
        if args.end_date:
            config['data']['end_date'] = args.end_date
        if args.n_trials:
            config['optuna']['n_trials'] = args.n_trials
        if args.timeout:
            config['optuna']['timeout'] = args.timeout
        
        # 创建输出目录
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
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
        
        # 2. 执行优化
        if args.method == 'walk_forward':
            logger.info(f"开始Walk-Forward优化 (阶段: {args.stage})...")
            
            wf_optimizer = WalkForwardOptimizer(config)
            results = wf_optimizer.run_walk_forward(
                config['data']['start_date'],
                config['data']['end_date'],
                price_data,
                macro_data,
                args.stage
            )
            
            # 保存Walk-Forward结果
            with open(output_dir / 'walk_forward_results.json', 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            # 生成OOS汇总表
            oos_summary = []
            for i, perf in enumerate(results['oos_performance']):
                oos_summary.append({
                    'window': i + 1,
                    'test_start': perf['period'][0],
                    'test_end': perf['period'][1],
                    'sharpe': perf['performance']['sharpe'],
                    'max_drawdown': perf['performance']['max_drawdown'],
                    'total_return': perf['performance']['total_return'],
                    'annual_return': perf['performance']['annual_return']
                })
            
            oos_df = pd.DataFrame(oos_summary)
            oos_df.to_csv(output_dir / 'oos_summary.csv', index=False)
            
            # 输出Walk-Forward结果
            logger.info("="*60)
            logger.info("Walk-Forward优化结果")
            logger.info("="*60)
            logger.info(f"优化窗口数: {len(results['optimization_results'])}")
            logger.info(f"平均OOS夏普比率: {results['summary']['avg_oos_sharpe']:.3f}")
            logger.info(f"OOS夏普比率标准差: {results['summary']['std_oos_sharpe']:.3f}")
            logger.info(f"参数稳定性: {results['summary']['param_stability']:.3f}")
            
            # 输出最佳参数
            best_window_idx = max(range(len(results['params_evolution'])), 
                                key=lambda i: results['params_evolution'][i]['out_sample_score'])
            best_params = results['params_evolution'][best_window_idx]['params']
            
            logger.info("\n最佳参数组合:")
            for param, value in best_params.items():
                logger.info(f"  {param}: {value}")
        
        else:  # single_optimize
            logger.info(f"开始单轮优化 (阶段: {args.stage})...")
            
            optimizer = ParameterOptimizer(price_data, macro_data, config)
            study = optimizer.optimize(
                n_trials=config['optuna']['n_trials'],
                timeout=config['optuna']['timeout']
            )
            
            # 保存优化结果
            optimization_results = {
                'best_params': study.best_params,
                'best_score': study.best_value,
                'n_trials': len(study.trials),
                'stage': args.stage
            }
            
            with open(output_dir / 'optimization_results.json', 'w', encoding='utf-8') as f:
                json.dump(optimization_results, f, indent=2, ensure_ascii=False, default=str)
            
            # 输出单轮优化结果
            logger.info("="*60)
            logger.info("单轮优化结果")
            logger.info("="*60)
            logger.info(f"最佳分数: {study.best_value:.3f}")
            logger.info(f"试验次数: {len(study.trials)}")
            
            logger.info("\n最佳参数:")
            for param, value in study.best_params.items():
                logger.info(f"  {param}: {value}")
        
        # 3. 稳健性验证
        logger.info("执行稳健性验证...")
        
        if args.method == 'walk_forward':
            best_params = results['params_evolution'][best_window_idx]['params']
        else:
            best_params = study.best_params
        
        validator = RobustnessValidator(config)
        
        # 敏感性分析
        logger.info("执行参数敏感性分析...")
        sensitivity_results = validator.sensitivity_analysis(
            best_params, price_data, macro_data
        )
        
        with open(output_dir / 'sensitivity_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(sensitivity_results, f, indent=2, ensure_ascii=False, default=str)
        
        # 蒙特卡洛验证
        logger.info("执行蒙特卡洛验证...")
        mc_results = validator.monte_carlo_validation(
            best_params, price_data, macro_data
        )
        
        with open(output_dir / 'monte_carlo_results.json', 'w', encoding='utf-8') as f:
            json.dump(mc_results, f, indent=2, ensure_ascii=False, default=str)
        
        # 输出稳健性结果
        logger.info("="*60)
        logger.info("稳健性验证结果")
        logger.info("="*60)
        logger.info(f"蒙特卡洛平均分数: {mc_results['mean_score']:.3f}")
        logger.info(f"蒙特卡洛分数标准差: {mc_results['std_score']:.3f}")
        logger.info(f"蒙特卡洛分数范围: [{mc_results['min_score']:.3f}, {mc_results['max_score']:.3f}]")
        
        # 输出最敏感的参数
        if sensitivity_results:
            most_sensitive = max(sensitivity_results.items(), 
                              key=lambda x: x[1]['sensitivity'])
            logger.info(f"最敏感参数: {most_sensitive[0]} (敏感度: {most_sensitive[1]['sensitivity']:.3f})")
        
        logger.info(f"\n优化结果已保存到: {output_dir}")
        logger.info("参数优化完成！")
        
    except Exception as e:
        logger.error(f"参数优化失败: {e}")
        raise


if __name__ == "__main__":
    main()
