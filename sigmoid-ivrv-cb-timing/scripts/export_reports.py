#!/usr/bin/env python3
"""
报告导出脚本

使用方法：
python scripts/export_reports.py --run <run_id>
"""

import argparse
import logging
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import setup_logging


def main():
    """主函数"""
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='导出策略分析报告')
    parser.add_argument('--run', type=str, required=True,
                       help='运行ID或结果目录路径')
    parser.add_argument('--output-format', type=str, default='html',
                       choices=['html', 'pdf', 'excel'],
                       help='输出格式')
    parser.add_argument('--include-charts', action='store_true',
                       help='包含图表')
    parser.add_argument('--verbose', action='store_true',
                       help='详细输出')
    
    args = parser.parse_args()
    
    # 设置日志
    log_level = 'DEBUG' if args.verbose else 'INFO'
    logger = setup_logging(log_level)
    
    try:
        # 确定结果目录
        if Path(args.run).is_dir():
            results_dir = Path(args.run)
        else:
            results_dir = Path('results') / args.run
        
        if not results_dir.exists():
            raise FileNotFoundError(f"结果目录不存在: {results_dir}")
        
        logger.info(f"处理结果目录: {results_dir}")
        
        # 1. 加载结果数据
        logger.info("加载结果数据...")
        
        # 加载性能指标
        metrics_file = results_dir / 'metrics.json'
        if metrics_file.exists():
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
        else:
            metrics = {}
        
        # 加载性能报告
        report_file = results_dir / 'performance_report.json'
        if report_file.exists():
            with open(report_file, 'r', encoding='utf-8') as f:
                performance_report = json.load(f)
        else:
            performance_report = {}
        
        # 加载信号数据
        signals_file = results_dir / 'signals.csv'
        if signals_file.exists():
            signals_df = pd.read_csv(signals_file)
        else:
            signals_df = None
        
        # 2. 生成HTML报告
        if args.output_format == 'html':
            logger.info("生成HTML报告...")
            html_content = generate_html_report(metrics, performance_report, signals_df, args.include_charts)
            
            output_file = results_dir / 'strategy_report.html'
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            logger.info(f"HTML报告已保存: {output_file}")
        
        # 3. 生成Excel报告
        elif args.output_format == 'excel':
            logger.info("生成Excel报告...")
            excel_file = results_dir / 'strategy_report.xlsx'
            
            with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                # 性能指标表
                if metrics:
                    metrics_df = pd.DataFrame([metrics])
                    metrics_df.to_excel(writer, sheet_name='性能指标', index=False)
                
                # 信号数据表
                if signals_df is not None:
                    signals_df.to_excel(writer, sheet_name='信号数据', index=False)
                
                # 如果有Walk-Forward结果
                wf_file = results_dir / 'walk_forward_results.json'
                if wf_file.exists():
                    with open(wf_file, 'r', encoding='utf-8') as f:
                        wf_results = json.load(f)
                    
                    # OOS性能表
                    if 'oos_performance' in wf_results:
                        oos_data = []
                        for i, perf in enumerate(wf_results['oos_performance']):
                            oos_data.append({
                                '窗口': i + 1,
                                '测试开始': perf['period'][0],
                                '测试结束': perf['period'][1],
                                '夏普比率': perf['performance']['sharpe'],
                                '最大回撤': perf['performance']['max_drawdown'],
                                '总收益率': perf['performance']['total_return'],
                                '年化收益率': perf['performance']['annual_return']
                            })
                        
                        oos_df = pd.DataFrame(oos_data)
                        oos_df.to_excel(writer, sheet_name='OOS性能', index=False)
                    
                    # 参数演化表
                    if 'params_evolution' in wf_results:
                        params_data = []
                        for i, param_evo in enumerate(wf_results['params_evolution']):
                            row = {'窗口': i + 1}
                            row.update(param_evo['params'])
                            row['样本内分数'] = param_evo['in_sample_score']
                            row['样本外分数'] = param_evo['out_sample_score']
                            params_data.append(row)
                        
                        params_df = pd.DataFrame(params_data)
                        params_df.to_excel(writer, sheet_name='参数演化', index=False)
            
            logger.info(f"Excel报告已保存: {excel_file}")
        
        # 4. 生成PDF报告
        elif args.output_format == 'pdf':
            logger.info("生成PDF报告...")
            # 这里可以集成reportlab或其他PDF生成库
            logger.warning("PDF生成功能需要安装reportlab库")
        
        logger.info("报告导出完成！")
        
    except Exception as e:
        logger.error(f"报告导出失败: {e}")
        raise


def generate_html_report(metrics, performance_report, signals_df, include_charts):
    """生成HTML报告"""
    
    html_template = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Sigmoid-IVRV策略分析报告</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .header { background-color: #f0f0f0; padding: 20px; border-radius: 5px; }
            .section { margin: 20px 0; }
            .metrics-table { border-collapse: collapse; width: 100%; }
            .metrics-table th, .metrics-table td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            .metrics-table th { background-color: #f2f2f2; }
            .highlight { background-color: #ffffcc; }
            .chart { margin: 20px 0; text-align: center; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Sigmoid-IVRV可转债战术择时策略分析报告</h1>
            <p>生成时间: {timestamp}</p>
        </div>
        
        <div class="section">
            <h2>策略概述</h2>
            <p>本策略基于五维因子体系（股性、利率、信用、估值、资金流向），通过Sigmoid非线性映射和IV-RV情绪核调整，实现可转债的战术择时。</p>
        </div>
        
        <div class="section">
            <h2>核心性能指标</h2>
            <table class="metrics-table">
                <tr>
                    <th>指标</th>
                    <th>数值</th>
                    <th>说明</th>
                </tr>
                <tr>
                    <td>总收益率</td>
                    <td>{total_return:.2%}</td>
                    <td>策略总收益</td>
                </tr>
                <tr>
                    <td>年化收益率</td>
                    <td>{annual_return:.2%}</td>
                    <td>年化收益率</td>
                </tr>
                <tr>
                    <td>年化波动率</td>
                    <td>{annual_volatility:.2%}</td>
                    <td>收益波动性</td>
                </tr>
                <tr>
                    <td>夏普比率</td>
                    <td>{sharpe_ratio:.3f}</td>
                    <td>风险调整收益</td>
                </tr>
                <tr>
                    <td>最大回撤</td>
                    <td>{max_drawdown:.2%}</td>
                    <td>最大损失幅度</td>
                </tr>
                <tr>
                    <td>卡玛比率</td>
                    <td>{calmar_ratio:.3f}</td>
                    <td>收益回撤比</td>
                </tr>
                <tr>
                    <td>索提诺比率</td>
                    <td>{sortino_ratio:.3f}</td>
                    <td>下行风险调整收益</td>
                </tr>
                <tr>
                    <td>胜率</td>
                    <td>{win_rate:.2%}</td>
                    <td>盈利交易比例</td>
                </tr>
                <tr>
                    <td>年化换手率</td>
                    <td>{annual_turnover:.1f}</td>
                    <td>交易频率</td>
                </tr>
            </table>
        </div>
        
        <div class="section">
            <h2>风险分析</h2>
            <p>策略通过四重保护机制控制风险：</p>
            <ul>
                <li><strong>EWMA平滑</strong>：减少信号毛刺，提高稳定性</li>
                <li><strong>单日变动上限</strong>：防止激进调仓，控制交易成本</li>
                <li><strong>死区过滤</strong>：忽略微小变化，减少无效交易</li>
                <li><strong>断路器机制</strong>：极端风险控制，自动降仓保护</li>
            </ul>
        </div>
        
        <div class="section">
            <h2>因子贡献分析</h2>
            <p>五维因子体系权重分布：</p>
            <ul>
                <li><strong>股性因子</strong>：趋势、广度、波动压制</li>
                <li><strong>利率因子</strong>：曲线斜度、动量、波动</li>
                <li><strong>信用因子</strong>：利差、高低切换、流动性</li>
                <li><strong>估值因子</strong>：溢价率、纯债溢价</li>
                <li><strong>资金流向因子</strong>：OBV、量价背离</li>
            </ul>
        </div>
        
        <div class="section">
            <h2>IV-RV情绪核</h2>
            <p>情绪核通过三段设计调整仓位：</p>
            <ul>
                <li><strong>倒U核</strong>：中等波动率最优，极端波动惩罚</li>
                <li><strong>尖刺惩罚</strong>：防止极端风暴，平滑仓位变化</li>
                <li><strong>风险厌恶</strong>：IV-RV差异越大越谨慎</li>
            </ul>
        </div>
        
        {charts_section}
        
        <div class="section">
            <h2>免责声明</h2>
            <p>本报告仅供研究参考，不构成投资建议。投资有风险，入市需谨慎。</p>
        </div>
    </body>
    </html>
    """
    
    # 填充数据
    timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 安全获取指标值
    total_return = metrics.get('total_return', 0)
    annual_return = metrics.get('annual_return', 0)
    annual_volatility = metrics.get('annual_volatility', 0)
    sharpe_ratio = metrics.get('sharpe_ratio', 0)
    max_drawdown = metrics.get('max_drawdown', 0)
    calmar_ratio = metrics.get('calmar_ratio', 0)
    sortino_ratio = metrics.get('sortino_ratio', 0)
    win_rate = metrics.get('win_rate', 0)
    annual_turnover = metrics.get('annual_turnover', 0)
    
    # 图表部分
    charts_section = ""
    if include_charts and signals_df is not None:
        charts_section = """
        <div class="section">
            <h2>策略图表</h2>
            <div class="chart">
                <p>净值曲线和仓位变化图表将在此显示</p>
                <p>（需要安装plotly等可视化库）</p>
            </div>
        </div>
        """
    
    return html_template.format(
        timestamp=timestamp,
        total_return=total_return,
        annual_return=annual_return,
        annual_volatility=annual_volatility,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        calmar_ratio=calmar_ratio,
        sortino_ratio=sortino_ratio,
        win_rate=win_rate,
        annual_turnover=annual_turnover,
        charts_section=charts_section
    )


if __name__ == "__main__":
    main()
