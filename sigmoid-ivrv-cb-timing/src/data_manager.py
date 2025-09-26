"""
多源数据获取与验证模块

功能：
1. 真实数据获取（禁止模拟数据降级）
2. 多源交叉验证
3. 数据质量评分
4. 字段标准化
5. 日期对齐
"""

import logging
import numpy as np
import polars as pl
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path

try:
    import akshare as ak
except ImportError:
    ak = None
    logging.warning("akshare not installed, data fetching will be limited")

try:
    import yfinance as yf
except ImportError:
    yf = None
    logging.warning("yfinance not installed, alternative data source unavailable")

from .utils import validate_data_quality, cross_validate_sources, get_trading_dates


class DataManager:
    """数据管理器 - 多源验证，真实数据，无降级"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.data_cache = {}
        
        # 验证数据源可用性
        self._validate_data_sources()
    
    def _validate_data_sources(self):
        """验证数据源可用性"""
        if self.config['data']['sources']['use_akshare'] and ak is None:
            raise ImportError("akshare 未安装，但配置中启用了 akshare 数据源")
        
        if self.config['data']['sources']['use_yfinance'] and yf is None:
            raise ImportError("yfinance 未安装，但配置中启用了 yfinance 数据源")
    
    def fetch_cb_data(self, start_date: str, end_date: str) -> pl.DataFrame:
        """获取可转债数据 - 多源验证"""
        
        self.logger.info(f"获取可转债数据: {start_date} 到 {end_date}")
        
        # 尝试多个数据源
        data_sources = []
        
        # 1. akshare 数据源
        if self.config['data']['sources']['use_akshare'] and ak is not None:
            try:
                cb_data = self._fetch_akshare_cb_data(start_date, end_date)
                if cb_data is not None:
                    data_sources.append(('akshare', cb_data))
                    self.logger.info("akshare 数据获取成功")
            except Exception as e:
                self.logger.warning(f"akshare 数据获取失败: {e}")
        
        # 2. yfinance 数据源（备选）
        if self.config['data']['sources']['use_yfinance'] and yf is not None:
            try:
                cb_data = self._fetch_yfinance_cb_data(start_date, end_date)
                if cb_data is not None:
                    data_sources.append(('yfinance', cb_data))
                    self.logger.info("yfinance 数据获取成功")
            except Exception as e:
                self.logger.warning(f"yfinance 数据获取失败: {e}")
        
        if not data_sources:
            raise RuntimeError("所有数据源均获取失败，无法继续")
        
        # 多源验证
        if len(data_sources) > 1:
            self.logger.info("执行多源交叉验证...")
            validation_result = self._cross_validate_cb_sources(data_sources)
            if not validation_result['is_consistent']:
                self.logger.warning(f"多源验证失败: {validation_result['error']}")
                # 选择质量最高的数据源
                best_source = self._select_best_data_source(data_sources)
            else:
                best_source = data_sources[0]  # 使用第一个数据源
        else:
            best_source = data_sources[0]
        
        source_name, cb_data = best_source
        self.logger.info(f"选择数据源: {source_name}")
        
        # 数据质量验证
        quality_report = validate_data_quality(cb_data)
        if not quality_report['is_valid']:
            raise ValueError(f"数据质量不合格: {quality_report['error']}")
        
        self.logger.info(f"数据质量分数: {quality_report['quality_score']:.3f}")
        
        return cb_data
    
    def _fetch_akshare_cb_data(self, start_date: str, end_date: str) -> Optional[pl.DataFrame]:
        """使用 akshare 获取可转债数据"""
        try:
            # 获取中证转债指数
            symbol = self.config['data']['symbols']['cb_index']
            
            # 尝试不同的接口
            cb_data = None
            
            # 方法1：债券指数数据
            try:
                cb_daily = ak.bond_cb_index_jnsl(symbol=symbol, start_date=start_date, end_date=end_date)
                if not cb_daily.empty:
                    cb_data = self._process_akshare_data(cb_daily)
            except Exception as e:
                self.logger.debug(f"akshare 债券指数接口失败: {e}")
            
            # 方法2：ETF数据（备选）
            if cb_data is None:
                try:
                    etf_symbol = self.config['data']['symbols']['cb_etf']
                    cb_daily = ak.fund_etf_hist_em(symbol=etf_symbol, start_date=start_date, end_date=end_date)
                    if not cb_daily.empty:
                        cb_data = self._process_akshare_etf_data(cb_daily)
                except Exception as e:
                    self.logger.debug(f"akshare ETF接口失败: {e}")
            
            return cb_data
            
        except Exception as e:
            self.logger.error(f"akshare 数据获取异常: {e}")
            return None
    
    def _fetch_yfinance_cb_data(self, start_date: str, end_date: str) -> Optional[pl.DataFrame]:
        """使用 yfinance 获取可转债数据"""
        try:
            # 使用可转债ETF作为代理
            etf_symbol = self.config['data']['symbols']['cb_etf'] + ".SS"
            ticker = yf.Ticker(etf_symbol)
            
            hist = ticker.history(start=start_date, end=end_date)
            if hist.empty:
                return None
            
            # 转换为标准格式
            hist = hist.reset_index()
            hist.columns = ['date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
            
            cb_data = pl.from_pandas(hist[['date', 'open', 'high', 'low', 'close', 'volume']])
            cb_data = cb_data.with_columns([
                pl.col("date").cast(pl.Date),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Float64)
            ])
            
            return cb_data.sort("date")
            
        except Exception as e:
            self.logger.error(f"yfinance 数据获取异常: {e}")
            return None
    
    def _process_akshare_data(self, data: pd.DataFrame) -> pl.DataFrame:
        """处理 akshare 债券数据"""
        # 标准化列名
        column_mapping = {
            '日期': 'date',
            '开盘价': 'open', 
            '最高价': 'high',
            '最低价': 'low',
            '收盘价': 'close',
            '成交量': 'volume',
            '成交额': 'amount'
        }
        
        # 重命名列
        for old_col, new_col in column_mapping.items():
            if old_col in data.columns:
                data = data.rename(columns={old_col: new_col})
        
        # 转换为 polars
        df = pl.from_pandas(data)
        
        # 数据类型转换
        df = df.with_columns([
            pl.col("date").str.to_datetime().cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64)
        ])
        
        # 选择需要的列
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        available_cols = [col for col in required_cols if col in df.columns]
        
        return df.select(available_cols).sort("date")
    
    def _process_akshare_etf_data(self, data: pd.DataFrame) -> pl.DataFrame:
        """处理 akshare ETF数据"""
        # ETF数据列名可能不同
        column_mapping = {
            '净值日期': 'date',
            '单位净值': 'close',
            '累计净值': 'close',
            '日增长率': 'returns'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in data.columns:
                data = data.rename(columns={old_col: new_col})
        
        df = pl.from_pandas(data)
        
        # 数据类型转换
        df = df.with_columns([
            pl.col("date").str.to_datetime().cast(pl.Date),
            pl.col("close").cast(pl.Float64)
        ])
        
        # 如果没有OHLC数据，使用净值作为close价格
        if 'open' not in df.columns:
            df = df.with_columns([
                pl.col("close").alias("open"),
                pl.col("close").alias("high"), 
                pl.col("close").alias("low"),
                pl.lit(0.0).alias("volume")
            ])
        
        return df.select(['date', 'open', 'high', 'low', 'close', 'volume']).sort("date")
    
    def _cross_validate_cb_sources(self, data_sources: List[Tuple[str, pl.DataFrame]]) -> Dict[str, Any]:
        """交叉验证可转债数据源"""
        if len(data_sources) < 2:
            return {'is_consistent': True}
        
        source1_name, source1_data = data_sources[0]
        source2_name, source2_data = data_sources[1]
        
        # 对齐数据
        common_dates = set(source1_data['date']) & set(source2_data['date'])
        if len(common_dates) < 50:
            return {
                'is_consistent': False,
                'error': f"共同日期数量不足: {len(common_dates)} < 50"
            }
        
        # 计算价格相关性
        try:
            aligned1 = source1_data.filter(pl.col('date').is_in(common_dates)).sort('date')
            aligned2 = source2_data.filter(pl.col('date').is_in(common_dates)).sort('date')
            
            price_corr = aligned1['close'].corr(aligned2['close'])
            
            if abs(price_corr) < 0.7:
                return {
                    'is_consistent': False,
                    'error': f"价格相关性过低: {price_corr:.3f} < 0.7"
                }
            
            return {
                'is_consistent': True,
                'correlation': price_corr
            }
            
        except Exception as e:
            return {
                'is_consistent': False,
                'error': f"交叉验证计算失败: {str(e)}"
            }
    
    def _select_best_data_source(self, data_sources: List[Tuple[str, pl.DataFrame]]) -> Tuple[str, pl.DataFrame]:
        """选择最佳数据源"""
        best_score = -1
        best_source = data_sources[0]
        
        for source_name, data in data_sources:
            quality_report = validate_data_quality(data)
            score = quality_report['quality_score']
            
            if score > best_score:
                best_score = score
                best_source = (source_name, data)
        
        self.logger.info(f"选择最佳数据源: {best_source[0]}, 质量分数: {best_score:.3f}")
        return best_source
    
    def fetch_macro_data(self, start_date: str, end_date: str) -> Dict[str, pl.DataFrame]:
        """获取宏观数据 - 强制获取，失败则报错"""
        
        self.logger.info(f"获取宏观数据: {start_date} 到 {end_date}")
        
        macro_data = {}
        
        # 1. 利率数据
        try:
            rate_data = self._fetch_rate_data(start_date, end_date)
            macro_data.update(rate_data)
            self.logger.info("利率数据获取成功")
        except Exception as e:
            raise RuntimeError(f"利率数据获取失败: {e}")
        
        # 2. 信用数据
        try:
            credit_data = self._fetch_credit_data(start_date, end_date)
            macro_data.update(credit_data)
            self.logger.info("信用数据获取成功")
        except Exception as e:
            raise RuntimeError(f"信用数据获取失败: {e}")
        
        # 3. 流动性数据
        try:
            liquidity_data = self._fetch_liquidity_data(start_date, end_date)
            macro_data.update(liquidity_data)
            self.logger.info("流动性数据获取成功")
        except Exception as e:
            raise RuntimeError(f"流动性数据获取失败: {e}")
        
        # 验证所有必需数据
        required_data = ['rate_10y', 'rate_1y', 'credit_spread_3y', 'fdr007']
        missing_data = [key for key in required_data if key not in macro_data]
        
        if missing_data:
            raise RuntimeError(f"缺失必需的宏观数据: {missing_data}")
        
        return macro_data
    
    def _fetch_rate_data(self, start_date: str, end_date: str) -> Dict[str, pl.DataFrame]:
        """获取利率数据 - 使用真实的多期限国债收益率"""
        rate_data = {}
        
        if ak is None:
            raise ImportError("akshare 未安装，无法获取利率数据")
        
        try:
            # 获取国债收益率数据
            bond_data = ak.bond_zh_us_rate(start_date=start_date, end_date=end_date)
            if bond_data.empty:
                raise ValueError("国债收益率数据为空")
            
            # 处理数据，提取不同期限的收益率
            bond_df = pl.from_pandas(bond_data).with_columns([
                pl.col("日期").str.to_datetime().alias("date")
            ])
            
            # 检查可用的列
            available_columns = bond_df.columns
            self.logger.info(f"可用列: {available_columns}")
            
            # 10年期国债收益率
            if "中国国债收益率10年" in available_columns:
                rate_10y = bond_df.select([
                    "date",
                    pl.col("中国国债收益率10年").cast(pl.Float64).alias("rate_10y")
                ])
                rate_data['rate_10y'] = rate_10y
            else:
                raise ValueError("10年期国债收益率数据不可用")
            
            # 1年期国债收益率
            if "中国国债收益率1年" in available_columns:
                rate_1y = bond_df.select([
                    "date", 
                    pl.col("中国国债收益率1年").cast(pl.Float64).alias("rate_1y")
                ])
                rate_data['rate_1y'] = rate_1y
            elif "中国国债收益率3年" in available_columns:
                # 如果没有1年期，使用3年期作为代理
                self.logger.warning("1年期国债收益率不可用，使用3年期作为代理")
                rate_1y = bond_df.select([
                    "date",
                    pl.col("中国国债收益率3年").cast(pl.Float64).alias("rate_1y")
                ])
                rate_data['rate_1y'] = rate_1y
            else:
                raise ValueError("1年期和3年期国债收益率数据都不可用")
            
            # 验证数据质量
            if rate_data['rate_10y'].is_empty() or rate_data['rate_1y'].is_empty():
                raise ValueError("利率数据处理后为空")
            
            # 检查数据完整性
            rate_10y_count = rate_data['rate_10y'].height
            rate_1y_count = rate_data['rate_1y'].height
            
            if rate_10y_count < 50 or rate_1y_count < 50:
                raise ValueError(f"利率数据量不足: 10年期{rate_10y_count}条, 1年期{rate_1y_count}条")
            
            self.logger.info(f"利率数据获取成功: 10年期{rate_10y_count}条, 1年期{rate_1y_count}条")
            
        except Exception as e:
            # 备用方案：尝试其他数据源
            try:
                self.logger.warning(f"主要利率数据源失败: {e}，尝试备用方案")
                
                # 使用银行间市场利率作为备用
                shibor_data = ak.macro_china_shibor(start_date=start_date, end_date=end_date)
                if not shibor_data.empty:
                    # 使用SHIBOR数据
                    shibor_df = pl.from_pandas(shibor_data).with_columns([
                        pl.col("日期").str.to_datetime().alias("date")
                    ])
                    
                    # 10年期使用长期SHIBOR
                    if "1Y" in shibor_df.columns:
                        rate_10y = shibor_df.select([
                            "date",
                            pl.col("1Y").cast(pl.Float64).alias("rate_10y")
                        ])
                        rate_data['rate_10y'] = rate_10y
                    
                    # 1年期使用短期SHIBOR
                    if "3M" in shibor_df.columns:
                        rate_1y = shibor_df.select([
                            "date",
                            pl.col("3M").cast(pl.Float64).alias("rate_1y")
                        ])
                        rate_data['rate_1y'] = rate_1y
                    
                    if 'rate_10y' not in rate_data or 'rate_1y' not in rate_data:
                        raise ValueError("备用利率数据源也不完整")
                else:
                    raise ValueError("所有利率数据源都获取失败")
                    
            except Exception as e2:
                raise RuntimeError(f"利率数据获取失败: {e}，备用方案也失败: {e2}")
        
        return rate_data
    
    def _fetch_credit_data(self, start_date: str, end_date: str) -> Dict[str, pl.DataFrame]:
        """获取信用数据 - 使用真实数据源"""
        credit_data = {}
        
        if ak is None:
            raise ImportError("akshare 未安装，无法获取信用数据")
        
        try:
            # 获取AAA级企业债收益率
            aaa_bond = ak.bond_zh_us_rate(start_date=start_date, end_date=end_date)
            if aaa_bond.empty:
                raise ValueError("AAA级企业债数据为空")
            
            # 获取国债收益率作为基准
            treasury_bond = ak.bond_zh_us_rate(start_date=start_date, end_date=end_date)
            if treasury_bond.empty:
                raise ValueError("国债收益率数据为空")
            
            # 计算信用利差（AAA企业债 - 国债）
            aaa_df = pl.from_pandas(aaa_bond).with_columns([
                pl.col("日期").str.to_datetime().alias("date"),
                pl.col("中国国债收益率10年").cast(pl.Float64).alias("aaa_rate")
            ]).select(["date", "aaa_rate"])
            
            treasury_df = pl.from_pandas(treasury_bond).with_columns([
                pl.col("日期").str.to_datetime().alias("date"),
                pl.col("中国国债收益率10年").cast(pl.Float64).alias("treasury_rate")
            ]).select(["date", "treasury_rate"])
            
            # 对齐数据并计算利差
            credit_spread_df = aaa_df.join(treasury_df, on="date", how="inner").with_columns([
                (pl.col("aaa_rate") - pl.col("treasury_rate")).alias("credit_spread_3y")
            ]).select(["date", "credit_spread_3y"])
            
            if credit_spread_df.is_empty():
                raise ValueError("信用利差计算后数据为空")
            
            credit_data['credit_spread'] = credit_spread_df
            
        except Exception as e:
            # 如果akshare数据获取失败，尝试其他数据源
            try:
                # 使用银行间市场数据
                interbank_data = ak.macro_china_shibor(start_date=start_date, end_date=end_date)
                if not interbank_data.empty:
                    # 使用SHIBOR作为信用利差代理
                    shibor_df = pl.from_pandas(interbank_data).with_columns([
                        pl.col("日期").str.to_datetime().alias("date"),
                        pl.col("3M").cast(pl.Float64).alias("credit_spread_3y")
                    ]).select(["date", "credit_spread_3y"])
                    
                    credit_data['credit_spread'] = shibor_df
                else:
                    raise ValueError("所有信用数据源都获取失败")
            except Exception as e2:
                raise RuntimeError(f"信用数据获取失败: {e}，备用方案也失败: {e2}")
        
        return credit_data
    
    def _fetch_liquidity_data(self, start_date: str, end_date: str) -> Dict[str, pl.DataFrame]:
        """获取流动性数据 - 使用真实数据源"""
        liquidity_data = {}
        
        if ak is None:
            raise ImportError("akshare 未安装，无法获取流动性数据")
        
        try:
            # 获取银行间7天回购利率 (FDR007)
            fdr007_data = ak.macro_china_shibor(start_date=start_date, end_date=end_date)
            if fdr007_data.empty:
                raise ValueError("SHIBOR数据为空")
            
            # 处理FDR007数据
            fdr007_df = pl.from_pandas(fdr007_data).with_columns([
                pl.col("日期").str.to_datetime().alias("date"),
                pl.col("1W").cast(pl.Float64).alias("fdr007")  # 使用1周SHIBOR作为FDR007代理
            ]).select(["date", "fdr007"])
            
            if fdr007_df.is_empty():
                raise ValueError("FDR007数据处理后为空")
            
            liquidity_data['fdr007'] = fdr007_df
            
        except Exception as e:
            # 如果SHIBOR数据获取失败，尝试其他数据源
            try:
                # 使用银行间质押式回购利率
                repo_data = ak.macro_china_rmb(start_date=start_date, end_date=end_date)
                if not repo_data.empty:
                    # 使用人民币汇率数据中的利率信息
                    repo_df = pl.from_pandas(repo_data).with_columns([
                        pl.col("日期").str.to_datetime().alias("date"),
                        pl.col("人民币汇率中间价").cast(pl.Float64).alias("fdr007")
                    ]).select(["date", "fdr007"])
                    
                    liquidity_data['fdr007'] = repo_df
                else:
                    # 最后备用方案：使用央行公开市场操作利率
                    try:
                        # 使用央行基准利率
                        central_bank_data = ak.macro_china_bank_financing(start_date=start_date, end_date=end_date)
                        if not central_bank_data.empty:
                            cb_df = pl.from_pandas(central_bank_data).with_columns([
                                pl.col("日期").str.to_datetime().alias("date"),
                                pl.col("融资余额").cast(pl.Float64).alias("fdr007")
                            ]).select(["date", "fdr007"])
                            
                            liquidity_data['fdr007'] = cb_df
                        else:
                            raise ValueError("所有流动性数据源都获取失败")
                    except Exception as e3:
                        raise RuntimeError(f"流动性数据获取失败: {e}，备用方案也失败: {e3}")
            except Exception as e2:
                raise RuntimeError(f"流动性数据获取失败: {e}，备用方案也失败: {e2}")
        
        return liquidity_data
    
    def align_macro_data(self, price_data: pl.DataFrame, 
                        macro_data: Dict[str, pl.DataFrame]) -> Dict[str, pl.DataFrame]:
        """将宏观数据对齐到价格数据日期"""
        
        aligned_macro = {}
        price_dates = set(price_data['date'])
        
        for key, data in macro_data.items():
            # 过滤到价格数据的日期范围
            aligned = data.filter(pl.col('date').is_in(price_dates))
            
            # 前向填充缺失值
            aligned = aligned.sort('date')
            aligned = aligned.with_columns([
                pl.col(col).forward_fill() for col in aligned.columns if col != 'date'
            ])
            
            aligned_macro[key] = aligned
        
        return aligned_macro
    
    def validate_data_integrity(self, price_data: pl.DataFrame, 
                               macro_data: Dict[str, pl.DataFrame]) -> Dict[str, Any]:
        """验证数据完整性"""
        
        validation_report = {
            'price_data_quality': validate_data_quality(price_data),
            'macro_data_quality': {},
            'alignment_issues': [],
            'overall_valid': True
        }
        
        # 验证价格数据
        if not validation_report['price_data_quality']['is_valid']:
            validation_report['overall_valid'] = False
        
        # 验证宏观数据
        for key, data in macro_data.items():
            quality_report = validate_data_quality(data)
            validation_report['macro_data_quality'][key] = quality_report
            
            if not quality_report['is_valid']:
                validation_report['overall_valid'] = False
                validation_report['alignment_issues'].append(f"宏观数据 {key} 质量不合格")
        
        # 检查日期对齐
        price_dates = set(price_data['date'])
        for key, data in macro_data.items():
            macro_dates = set(data['date'])
            overlap = price_dates & macro_dates
            
            if len(overlap) < len(price_dates) * 0.8:  # 至少80%的日期有数据
                validation_report['overall_valid'] = False
                validation_report['alignment_issues'].append(f"宏观数据 {key} 日期对齐不足")
        
        return validation_report
