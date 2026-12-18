# -*- coding: utf-8 -*-
"""
AU 国内黄金期货：未来 7 个交易日预测系统
Mac + PyCharm

功能：
1. AkShare 获取 AU0 国内黄金主力连续日线
2. Yahoo Finance 获取 COMEX 黄金 GC=F、美元指数期货 DX=F（失败时读取本地缓存）
3. FRED 获取美国 10 年期 TIPS 实际收益率 DFII10
4. AkShare 获取 USD/CNY（中国银行美元汇买价）
5. 特征工程：收益率、均线、RSI、MACD、ATR、波动率、量价指标
6. RandomForest / XGBoost / LightGBM 三模型比较
7. 未来 1~7 个交易日直接多步回归预测
8. 未来 7 个交易日涨跌概率分类
9. TimeSeriesSplit 时间序列交叉验证（gap=7）
10. 留出集评估及简化的非重叠 7 日回测
11. 保存 CSV、模型指标和图表

重要说明：
- AU0 是主力连续合约，不是固定交割月份合约；主力换月可能产生拼接跳空。
- 国际市场行情严格使用中国交易日之前的最近一个已完成交易日，避免同日美国收盘价泄漏。
- CPI 未纳入本版本，因为必须按真实发布日期做 point-in-time 对齐，不能简单按月份填充。
- 7 日预测是模型估计，不是交易建议；回测暂未计入手续费、滑点、保证金和涨跌停约束。
"""

import os
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
)

from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier


# ============================================================
# 0. 配置
# ============================================================

START_DATE = "2023-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")

HORIZONS = list(range(1, 8))
FORECAST_HORIZON = 7

TEST_SIZE_RATIO = 0.20
CV_SPLITS = 5
CV_GAP = FORECAST_HORIZON

RANDOM_STATE = 42

# 回测概率阈值：概率 >= 0.55 才做多；否则空仓
LONG_PROB_THRESHOLD = 0.55

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
# Mac 中文字体可按本机情况选择：
# plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
# 如果中文图表显示方框，可取消上面一行注释。

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. 通用工具
# ============================================================

def normalize_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """把 DataFrame 索引统一为无时区的日期索引。"""
    out = df.copy()
    idx = pd.to_datetime(out.index)

    try:
        if idx.tz is not None:
            idx = idx.tz_convert(None)
    except Exception:
        pass

    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def to_numeric_columns(df: pd.DataFrame, columns):
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def align_external_strictly_before(
    target_index: pd.DatetimeIndex,
    external_series: pd.Series,
    output_name: str
) -> pd.Series:
    """
    对每一个中国交易日，只匹配日期严格早于该日期的最近一条海外行情。
    例如中国 12 月 18 日收盘，只能使用日期 <= 12 月 17 日的海外日线。
    """
    target_dates = pd.DatetimeIndex(pd.to_datetime(target_index))
    if target_dates.tz is not None:
        target_dates = target_dates.tz_convert(None)
    # 显式统一到 datetime64[ns]，避免 Pandas 不同时间精度导致 merge_asof 报错
    target_dates = target_dates.normalize().astype("datetime64[ns]")
    target = pd.DataFrame({"cn_date": target_dates}).sort_values("cn_date")

    ext = external_series.dropna().copy()
    ext_dates = pd.DatetimeIndex(pd.to_datetime(ext.index))
    if ext_dates.tz is not None:
        ext_dates = ext_dates.tz_convert(None)
    ext.index = ext_dates.normalize().astype("datetime64[ns]")
    ext = ext[~ext.index.duplicated(keep="last")].sort_index()

    ext_df = ext.rename(output_name).reset_index()
    ext_df.columns = ["ext_date", output_name]
    ext_df = ext_df.sort_values("ext_date")

    merged = pd.merge_asof(
        target,
        ext_df,
        left_on="cn_date",
        right_on="ext_date",
        direction="backward",
        allow_exact_matches=False
    )

    return pd.Series(
        merged[output_name].values,
        index=pd.DatetimeIndex(merged["cn_date"]),
        name=output_name
    )


# ============================================================
# 2. 国内 AU 主力连续合约
# ============================================================

def get_domestic_gold() -> pd.DataFrame:
    print("\n[1/4] 获取国内 AU 黄金主力连续行情...")

    start_ak = START_DATE.replace("-", "")
    end_ak = END_DATE.replace("-", "")

    raw = ak.futures_main_sina(
        symbol="AU0",
        start_date=start_ak,
        end_date=end_ak
    )

    if raw is None or raw.empty:
        raise RuntimeError("AkShare futures_main_sina 返回空数据。")

    print("AU0 原始字段：", raw.columns.tolist())

    rename_map = {
        "日期": "date",
        "开盘价": "open",
        "最高价": "high",
        "最低价": "low",
        "收盘价": "close",
        "成交量": "volume",
        "持仓量": "open_interest",
        "动态结算价": "settlement",
    }
    raw = raw.rename(columns=rename_map)

    required = ["date", "close", "volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise RuntimeError(f"AU0 数据缺少必要字段：{missing}")

    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")

    numeric_cols = [
        "open", "high", "low", "close",
        "volume", "open_interest", "settlement"
    ]
    raw = to_numeric_columns(raw, numeric_cols)
    raw = raw.dropna(subset=["date", "close"])

    raw = raw.set_index("date").sort_index()
    raw = raw.loc[START_DATE:END_DATE]
    raw = raw[~raw.index.duplicated(keep="last")]

    keep_cols = [
        c for c in [
            "open", "high", "low", "close",
            "volume", "open_interest", "settlement"
        ] if c in raw.columns
    ]
    gold = raw[keep_cols].copy()

    gold = gold.rename(columns={
        "open": "au_open",
        "high": "au_high",
        "low": "au_low",
        "close": "au_close",
        "volume": "au_volume",
        "open_interest": "au_open_interest",
        "settlement": "au_settlement",
    })

    if len(gold) < 300:
        raise RuntimeError(f"AU0 有效数据只有 {len(gold)} 行，请检查数据源。")

    print(f"AU0 获取成功：{len(gold)} 行")
    print(gold.tail())
    return gold


# ============================================================
# 3. 国际黄金、美元指数：Yahoo Finance + 本地缓存
# ============================================================

EXTERNAL_CACHE_DIR = DATA_DIR / "external_cache"
EXTERNAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_close_series(close: pd.Series, name: str) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce").dropna().copy()
    close.index = pd.to_datetime(close.index)
    try:
        if close.index.tz is not None:
            close.index = close.index.tz_convert(None)
    except Exception:
        pass
    close.index = close.index.normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close.name = name
    return close


def download_yahoo_close(ticker: str, start: str, end: str) -> pd.Series:
    """从 Yahoo 下载日线收盘价。遇到限流时由上层读取本地缓存。"""
    df = yf.download(
        ticker,
        start=start,
        end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=20,
        multi_level_index=False
    )
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance {ticker} 返回空数据（可能被限流或代码不可用）。")

    # 兼容 yfinance 不同版本的普通列和 MultiIndex 列
    if isinstance(df.columns, pd.MultiIndex):
        candidates = [c for c in df.columns if str(c[0]).lower() == "close"]
        if not candidates:
            candidates = [c for c in df.columns if str(c[0]).lower() == "adj close"]
        if not candidates:
            raise RuntimeError(f"{ticker} 找不到 Close 字段：{df.columns}")
        close = df[candidates[0]]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        col = "Close" if "Close" in df.columns else "Adj Close" if "Adj Close" in df.columns else None
        if col is None:
            raise RuntimeError(f"{ticker} 找不到 Close 字段：{df.columns}")
        close = df[col]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

    close = _normalize_close_series(close, ticker)
    if close.empty:
        raise RuntimeError(f"Yahoo Finance {ticker} 收盘价为空。")
    return close


def get_external_close_with_cache(cache_key: str, tickers, start: str, end: str) -> pd.Series:
    """优先请求行情；请求失败时使用历史缓存，首次运行无缓存则明确报错。"""
    cache_file = EXTERNAL_CACHE_DIR / f"{cache_key}.csv"
    last_error = None

    for ticker in tickers:
        try:
            series = download_yahoo_close(ticker, start, end)
            # 保留完整已获取历史，供下次限流时使用
            if cache_file.exists():
                old = pd.read_csv(cache_file, parse_dates=["date"], index_col="date")["close"]
                old = _normalize_close_series(old, cache_key)
                series = pd.concat([old, series])
                series = series[~series.index.duplicated(keep="last")].sort_index()
            series.rename("close").to_csv(cache_file, header=True, index_label="date")
            print(f"{cache_key} 数据已更新并缓存：{cache_file}")
            return series.rename(cache_key)
        except Exception as exc:
            last_error = exc
            print(f"行情源 {ticker} 获取失败：{exc}")

    if cache_file.exists():
        cached = pd.read_csv(cache_file, parse_dates=["date"], index_col="date")["close"]
        cached = _normalize_close_series(cached, cache_key)
        cached = cached.loc[pd.to_datetime(start):pd.to_datetime(end)]
        if not cached.empty:
            print(f"{cache_key} 改用本地缓存：{len(cached)} 行，最新日期 {cached.index.max().date()}")
            return cached.rename(cache_key)

    raise RuntimeError(f"{cache_key} 在线获取失败且没有可用缓存。最后错误：{last_error}")


def get_international_data(target_index: pd.DatetimeIndex) -> pd.DataFrame:
    print("\n[2/4] 获取国际黄金和美元指数...")
    result = pd.DataFrame(index=target_index)

    # COMEX 黄金期货作为国际黄金参考，不等同伦敦现货 XAU/USD
    try:
        gc = get_external_close_with_cache("comex_gold", ["GC=F"], START_DATE, END_DATE)
        result["comex_gold_close"] = align_external_strictly_before(
            target_index, gc, "comex_gold_close"
        )
        result["comex_gold_ret_1d"] = result["comex_gold_close"].pct_change()
        print("COMEX 黄金特征可用")
    except Exception as e:
        print("COMEX 黄金获取失败，相关特征将被跳过：", e)

    # DX-Y.NYB 在 Yahoo 上可能无法正常返回历史数据，改用美元指数期货 DX=F
    try:
        dxy = get_external_close_with_cache("dxy", ["DX=F", "DX-Y.NYB"], START_DATE, END_DATE)
        result["dxy_close"] = align_external_strictly_before(
            target_index, dxy, "dxy_close"
        )
        result["dxy_ret_1d"] = result["dxy_close"].pct_change()
        print("美元指数特征可用（Yahoo 代码 DX=F 优先）")
    except Exception as e:
        print("美元指数获取失败，相关特征将被跳过：", e)

    return result


# ============================================================
# 4. 美国实际利率：FRED DFII10
# ============================================================

def get_fred_real_yield(target_index: pd.DatetimeIndex) -> pd.DataFrame:
    print("\n[3/4] 获取 FRED 美国 10 年期 TIPS 实际收益率...")

    try:
        fred = web.DataReader(
            "DFII10",
            "fred",
            START_DATE,
            END_DATE
        )

        series = pd.to_numeric(
            fred["DFII10"], errors="coerce"
        ).dropna()

        aligned = align_external_strictly_before(
            target_index,
            series,
            "real_yield_10y"
        )

        out = pd.DataFrame(index=target_index)
        out["real_yield_10y"] = aligned
        out["real_yield_change_1d"] = out["real_yield_10y"].diff()
        out["real_yield_change_5d"] = out["real_yield_10y"].diff(5)

        print("FRED DFII10 获取成功")
        return out

    except Exception as e:
        print("FRED 获取失败，实际利率特征将被跳过：", e)
        return pd.DataFrame(index=target_index)


# ============================================================
# 5. USD/CNY：AkShare 中国银行汇买价
# ============================================================

def get_usdcny(target_index: pd.DatetimeIndex) -> pd.DataFrame:
    print("\n[4/4] 获取 USD/CNY 汇率...")

    try:
        fx = ak.fx_boc_rate_sina(
            symbol="美元",
            start_date=START_DATE.replace("-", ""),
            end_date=END_DATE.replace("-", "")
        )

        if fx is None or fx.empty:
            raise RuntimeError("汇率接口返回空数据")

        fx = fx.rename(columns={
            "日期": "date",
            "中行汇买价": "usdcny"
        })

        if "date" not in fx.columns or "usdcny" not in fx.columns:
            raise RuntimeError(f"汇率字段不符合预期：{fx.columns.tolist()}")

        fx["date"] = pd.to_datetime(fx["date"], errors="coerce")
        fx["usdcny"] = pd.to_numeric(fx["usdcny"], errors="coerce")
        fx = fx.dropna(subset=["date", "usdcny"])
        fx = fx.set_index("date").sort_index()
        fx = fx[~fx.index.duplicated(keep="last")]

        # 为避免日终汇率时间戳带来的不确定性，严格使用前一日及更早的数据
        aligned = align_external_strictly_before(
            target_index,
            fx["usdcny"],
            "usdcny"
        )

        out = pd.DataFrame(index=target_index)
        out["usdcny"] = aligned
        out["usdcny_ret_1d"] = out["usdcny"].pct_change()
        out["usdcny_ret_5d"] = out["usdcny"].pct_change(5)

        print("USD/CNY 获取成功")
        return out

    except Exception as e:
        print("USD/CNY 获取失败，汇率特征将被跳过：", e)
        return pd.DataFrame(index=target_index)


# ============================================================
# 6. 特征工程
# ============================================================

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    close = out["au_close"]
    volume = out["au_volume"]

    # 国内黄金收益率和动量
    for period in [1, 2, 3, 5, 10, 20]:
        out[f"au_return_{period}d"] = close.pct_change(period)

    # 价格均线及偏离率
    for period in [5, 10, 20, 30, 60]:
        ma = close.rolling(period).mean()
        out[f"ma_{period}"] = ma
        out[f"ma_bias_{period}"] = close / ma - 1

    # 滚动波动率
    daily_ret = close.pct_change()
    for period in [5, 10, 20]:
        out[f"volatility_{period}"] = daily_ret.rolling(period).std()

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # ATR 14
    if all(c in out.columns for c in ["au_high", "au_low"]):
        prev_close = close.shift(1)
        tr1 = out["au_high"] - out["au_low"]
        tr2 = (out["au_high"] - prev_close).abs()
        tr3 = (out["au_low"] - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        out["atr_14"] = true_range.rolling(14).mean()
        out["atr_pct"] = out["atr_14"] / close

    # 成交量、持仓量
    if "au_volume" in out.columns:
        out["volume_ma_5"] = volume.rolling(5).mean()
        out["volume_ma_20"] = volume.rolling(20).mean()
        out["volume_ratio_5"] = (
            volume / out["volume_ma_5"].replace(0, np.nan)
        )
        out["volume_change_1d"] = volume.pct_change()

    if "au_open_interest" in out.columns:
        oi = out["au_open_interest"]
        out["oi_change_1d"] = oi.pct_change()
        out["oi_change_5d"] = oi.pct_change(5)

    if "au_settlement" in out.columns:
        out["settlement_basis"] = (
            out["au_settlement"] / close - 1
        )

    # 外盘因子变化
    for col in ["comex_gold_close", "dxy_close", "usdcny"]:
        if col in out.columns:
            out[f"{col}_ret_1d_local"] = out[col].pct_change()
            out[f"{col}_ret_5d_local"] = out[col].pct_change(5)

    # 实际利率变化
    if "real_yield_10y" in out.columns:
        out["real_yield_ma_5"] = out["real_yield_10y"].rolling(5).mean()
        out["real_yield_ma_20"] = out["real_yield_10y"].rolling(20).mean()

    return out


# ============================================================
# 7. 组装数据集
# ============================================================

def build_dataset():
    gold = get_domestic_gold()
    idx = gold.index

    international = get_international_data(idx)
    real_yield = get_fred_real_yield(idx)
    fx = get_usdcny(idx)

    df = gold.join(international, how="left")
    df = df.join(real_yield, how="left", rsuffix="_fred")
    df = df.join(fx, how="left", rsuffix="_fx")
    df = df.sort_index()

    # 外部宏观数据只向前填充，不反向填充
    for col in [
        "comex_gold_close",
        "comex_gold_ret_1d",
        "dxy_close",
        "dxy_ret_1d",
        "real_yield_10y",
        "real_yield_change_1d",
        "real_yield_change_5d",
        "usdcny",
        "usdcny_ret_1d",
        "usdcny_ret_5d",
    ]:
        if col in df.columns:
            df[col] = df[col].ffill()

    df = add_technical_features(df)

    # 未来 1~7 个交易日累计收益率标签
    for h in HORIZONS:
        df[f"target_return_{h}d"] = (
            df["au_close"].shift(-h) / df["au_close"] - 1
        )

    # 未来 7 个交易日后价格高于当前收盘价则为上涨
    df["target_up_7d"] = np.where(
        df["target_return_7d"].notna(),
        (df["target_return_7d"] > 0).astype(int),
        np.nan
    )

    # 每个预测日的单日涨跌标签：第 h 天收盘 / 第 h-1 天收盘 - 1
    for h in HORIZONS:
        previous_close = df["au_close"].shift(-(h - 1))
        future_close = df["au_close"].shift(-h)
        daily_return = future_close / previous_close - 1
        df[f"target_daily_return_{h}d"] = daily_return
        df[f"target_up_{h}d"] = np.where(
            daily_return.notna(),
            (daily_return > 0).astype(int),
            np.nan
        )

    df.to_csv(DATA_DIR / "gold_raw.csv", encoding="utf-8-sig")
    print("\n合并后的数据字段：")
    print(df.columns.tolist())
    print("\n最新数据：")
    print(df.tail(3))

    return df


# ============================================================
# 8. 特征列选择
# ============================================================

def select_feature_columns(df: pd.DataFrame):
    exclude_prefixes = ("target_",)
    exclude_exact = {
        "au_open", "au_high", "au_low",
        "au_close", "au_settlement"
    }

    features = []

    for col in df.columns:
        if col in exclude_exact:
            continue
        if col.startswith(exclude_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].notna().sum() > 0:
                features.append(col)

    # 防止误把未来标签放入特征
    features = [
        c for c in features
        if not c.startswith("target_")
    ]

    if not features:
        raise RuntimeError("没有可用的特征列。")

    return features


# ============================================================
# 9. 模型工厂
# ============================================================

def regression_models():
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=350,
            max_depth=7,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=350,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1
        )
    }


def classification_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=350,
            max_depth=7,
            min_samples_leaf=5,
            max_features=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=350,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1
        )
    }


def make_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", clone(estimator))
    ])


# ============================================================
# 10. 时间序列交叉验证：回归
# ============================================================

def regression_time_series_cv(X, y, estimator, horizon):
    """
    每个 horizon 使用 TimeSeriesSplit。
    gap=horizon，避免训练标签跨入验证区间。
    """
    splitter = TimeSeriesSplit(
        n_splits=CV_SPLITS,
        gap=horizon
    )

    maes = []
    rmses = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X), 1):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        pipe = make_pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_valid)

        maes.append(mean_absolute_error(y_valid, pred))
        rmses.append(np.sqrt(mean_squared_error(y_valid, pred)))

    return float(np.mean(maes)), float(np.mean(rmses))


# ============================================================
# 11. 时间序列交叉验证：分类
# ============================================================

def classification_time_series_cv(X, y, estimator, gap=FORECAST_HORIZON):
    splitter = TimeSeriesSplit(
        n_splits=CV_SPLITS,
        gap=gap
    )

    briers = []
    accuracies = []

    for train_idx, valid_idx in splitter.split(X):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        # 某一折若只有一个类别，跳过该折
        if y_train.nunique() < 2 or y_valid.nunique() < 2:
            continue

        pipe = make_pipeline(estimator)
        pipe.fit(X_train, y_train)

        model = pipe.named_steps["model"]
        classes = list(model.classes_)
        if 1 not in classes:
            continue

        proba = pipe.predict_proba(X_valid)[:, classes.index(1)]
        pred = (proba >= 0.5).astype(int)

        briers.append(brier_score_loss(y_valid, proba))
        accuracies.append(accuracy_score(y_valid, pred))

    if not briers:
        return np.nan, np.nan

    return float(np.mean(briers)), float(np.mean(accuracies))


# ============================================================
# 12. 主训练、测试和模型选择
# ============================================================

def train_and_evaluate(df, features):
    print("\n开始训练三个模型...")

    all_metrics = []
    selected_regressors = {}
    selected_regressor_cv = {}

    # 对每一个预测期限分别训练模型
    for h in HORIZONS:
        target = f"target_return_{h}d"

        data_h = df.dropna(subset=[target]).copy()
        X = data_h[features]
        y = data_h[target].astype(float)

        if len(data_h) < 250:
            raise RuntimeError(f"{h}日预测有效样本不足：{len(data_h)}")

        split = int(len(data_h) * (1 - TEST_SIZE_RATIO))

        # 留出集开始前留出 gap，避免训练标签覆盖测试时段
        train_end = split - h
        if train_end <= 100:
            raise RuntimeError("训练数据不足，请扩大历史数据范围。")

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[split:]
        y_test = y.iloc[split:]

        model_map = regression_models()
        cv_scores = {}

        for model_name, estimator in model_map.items():
            cv_mae, cv_rmse = regression_time_series_cv(
                X_train, y_train, estimator, h
            )
            cv_scores[model_name] = cv_mae

            all_metrics.append({
                "task": f"regression_{h}d",
                "model": model_name,
                "cv_mae": cv_mae,
                "cv_rmse": cv_rmse,
                "test_mae": np.nan,
                "test_rmse": np.nan,
                "test_direction_accuracy": np.nan,
            })

        best_name = min(
            cv_scores,
            key=lambda k: cv_scores[k]
            if np.isfinite(cv_scores[k]) else float("inf")
        )
        selected_regressors[h] = model_map[best_name]
        selected_regressor_cv[h] = cv_scores[best_name]

        # 在留出集上评估三个模型
        for model_name, estimator in model_map.items():
            pipe = make_pipeline(estimator)
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)

            mae = mean_absolute_error(y_test, pred)
            rmse = np.sqrt(mean_squared_error(y_test, pred))
            direction_acc = accuracy_score(
                (y_test > 0).astype(int),
                (pred > 0).astype(int)
            )

            for row in all_metrics:
                if (
                    row["task"] == f"regression_{h}d"
                    and row["model"] == model_name
                ):
                    row["test_mae"] = mae
                    row["test_rmse"] = rmse
                    row["test_direction_accuracy"] = direction_acc
                    break

        print(
            f"{h}日回归：CV选择 {best_name}，"
            f"CV MAE={selected_regressor_cv[h]:.6f}"
        )

    # 7日方向分类
    cls_data = df.dropna(subset=["target_up_7d"]).copy()
    Xc = cls_data[features]
    yc = cls_data["target_up_7d"].astype(int)

    split = int(len(cls_data) * (1 - TEST_SIZE_RATIO))
    train_end = split - FORECAST_HORIZON

    Xc_train = Xc.iloc[:train_end]
    yc_train = yc.iloc[:train_end]
    Xc_test = Xc.iloc[split:]
    yc_test = yc.iloc[split:]

    cls_map = classification_models()
    cls_cv_scores = {}

    for model_name, estimator in cls_map.items():
        cv_brier, cv_acc = classification_time_series_cv(
            Xc_train, yc_train, estimator
        )
        cls_cv_scores[model_name] = cv_brier

        pipe = make_pipeline(estimator)
        pipe.fit(Xc_train, yc_train)
        model = pipe.named_steps["model"]
        classes = list(model.classes_)
        up_idx = classes.index(1)

        prob = pipe.predict_proba(Xc_test)[:, up_idx]
        pred = (prob >= 0.5).astype(int)

        row = {
            "task": "classification_7d",
            "model": model_name,
            "cv_mae": np.nan,
            "cv_rmse": np.nan,
            "cv_brier": cv_brier,
            "cv_accuracy": cv_acc,
            "test_mae": np.nan,
            "test_rmse": np.nan,
            "test_direction_accuracy": accuracy_score(yc_test, pred),
            "test_precision": precision_score(yc_test, pred, zero_division=0),
            "test_recall": recall_score(yc_test, pred, zero_division=0),
            "test_f1": f1_score(yc_test, pred, zero_division=0),
            "test_brier": brier_score_loss(yc_test, prob),
        }
        all_metrics.append(row)

        print(
            f"{model_name} 分类：CV Brier={cv_brier:.5f}，"
            f"测试准确率={row['test_direction_accuracy']:.4f}，"
            f"测试 Brier={row['test_brier']:.5f}"
        )

    valid_cls = {
        k: v for k, v in cls_cv_scores.items()
        if np.isfinite(v)
    }
    if not valid_cls:
        raise RuntimeError("分类模型交叉验证失败，请检查标签分布。")

    best_cls_name = min(valid_cls, key=valid_cls.get)
    best_classifier = cls_map[best_cls_name]

    print("\n分类模型按 CV Brier Score 选择：", best_cls_name)

    # 留出集上展示最佳分类模型的详细报告
    best_test_pipe = make_pipeline(best_classifier)
    best_test_pipe.fit(Xc_train, yc_train)
    best_test_model = best_test_pipe.named_steps["model"]
    best_classes = list(best_test_model.classes_)
    best_prob = best_test_pipe.predict_proba(Xc_test)[:, best_classes.index(1)]
    best_pred = (best_prob >= 0.5).astype(int)

    print("\n最佳分类模型测试集报告：")
    print(classification_report(
        yc_test,
        best_pred,
        labels=[0, 1],
        target_names=["7日下跌或持平", "7日上涨"],
        zero_division=0
    ))
    print("混淆矩阵：")
    print(confusion_matrix(yc_test, best_pred, labels=[0, 1]))

    # 保存指标
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(
        RESULT_DIR / "model_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 在全部有效历史样本上训练最终模型
    final_regressors = {}
    for h in HORIZONS:
        target = f"target_return_{h}d"
        data_h = df.dropna(subset=[target])
        pipe = make_pipeline(selected_regressors[h])
        pipe.fit(data_h[features], data_h[target].astype(float))
        final_regressors[h] = pipe

    final_cls_data = df.dropna(subset=["target_up_7d"])
    final_classifier = make_pipeline(best_classifier)
    final_classifier.fit(
        final_cls_data[features],
        final_cls_data["target_up_7d"].astype(int)
    )

    return (
        metrics_df,
        final_regressors,
        final_classifier,
        best_cls_name,
        best_test_pipe,
        Xc_test,
        yc_test,
        best_prob,
        best_pred
    )


# ============================================================
# 13. 每个未来交易日的单日涨跌分类模型
# ============================================================

def train_daily_direction_models(df, features):
    """分别训练未来第 1~7 个交易日的单日涨跌分类器。"""
    print("\\n开始训练未来 1~7 日每日涨跌分类模型...")

    daily_models = {}
    metric_rows = []

    for h in HORIZONS:
        target = f"target_up_{h}d"
        data_h = df.dropna(subset=[target]).copy()
        X, y = data_h[features], data_h[target].astype(int)

        if len(data_h) < 250 or y.nunique() < 2:
            raise RuntimeError(
                f"第 {h} 日分类有效样本不足或只有一个类别："
                f"样本数={len(data_h)}，类别数={y.nunique()}"
            )

        split = int(len(data_h) * (1 - TEST_SIZE_RATIO))
        train_end = split - h
        if train_end <= 100:
            raise RuntimeError(f"第 {h} 日分类训练数据不足。")

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test, y_test = X.iloc[split:], y.iloc[split:]
        model_map = classification_models()
        cv_scores = {}
        test_scores = {}

        for model_name, estimator in model_map.items():
            cv_brier, cv_acc = classification_time_series_cv(
                X_train, y_train, estimator, gap=h
            )
            cv_scores[model_name] = cv_brier

            pipe = make_pipeline(estimator)
            pipe.fit(X_train, y_train)
            classes = list(pipe.named_steps["model"].classes_)
            if 1 in classes:
                up_idx = classes.index(1)
                test_prob = pipe.predict_proba(X_test)[:, up_idx]
            else:
                test_prob = np.zeros(len(X_test), dtype=float)

            test_pred = (test_prob >= 0.5).astype(int)
            test_brier = brier_score_loss(y_test, test_prob)
            test_acc = accuracy_score(y_test, test_pred)
            test_scores[model_name] = test_acc

            metric_rows.append({
                "horizon_day": h,
                "model": model_name,
                "cv_brier": cv_brier,
                "cv_accuracy": cv_acc,
                "test_accuracy": test_acc,
                "test_brier": test_brier,
                "test_precision": precision_score(
                    y_test, test_pred, zero_division=0
                ),
                "test_recall": recall_score(
                    y_test, test_pred, zero_division=0
                ),
                "test_f1": f1_score(
                    y_test, test_pred, zero_division=0
                ),
                "test_samples": len(y_test),
            })

        valid_scores = {
            name: score for name, score in cv_scores.items()
            if np.isfinite(score)
        }
        if not valid_scores:
            raise RuntimeError(f"第 {h} 日分类模型交叉验证没有有效结果。")

        best_name = min(valid_scores, key=valid_scores.get)
        final_pipe = make_pipeline(model_map[best_name])
        final_pipe.fit(X, y)
        daily_models[h] = final_pipe

        print(
            f"第 {h} 日涨跌：选择 {best_name}，"
            f"CV Brier={valid_scores[best_name]:.5f}，"
            f"测试准确率={test_scores[best_name]:.4f}"
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(
        RESULT_DIR / "daily_direction_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )
    return daily_models, metrics


# ============================================================
# 14. 未来 7 个交易日预测
# ============================================================

def make_forecast(
    df, features, final_regressors, final_classifier, daily_classifiers
):
    # 最新一条有完整本地技术特征的记录
    usable = df.dropna(subset=["au_close"]).copy()
    latest = usable.iloc[[-1]]

    # SimpleImputer 可处理部分外部宏观字段缺失
    X_latest = latest[features]

    latest_date = latest.index[-1]
    current_price = float(latest["au_close"].iloc[0])

    rows = []

    for h in HORIZONS:
        predicted_return = float(
            final_regressors[h].predict(X_latest)[0]
        )
        predicted_price = current_price * (1 + predicted_return)

        rows.append({
            "horizon_trading_days": h,
            "base_date": latest_date.strftime("%Y-%m-%d"),
            "base_au_close": current_price,
            "predicted_cumulative_return": predicted_return,
            "predicted_price": predicted_price,
        })

    forecast = pd.DataFrame(rows)

    # 每个未来交易日的单日涨跌概率（相对前一个交易日）
    daily_up_probs, daily_down_probs, daily_directions = [], [], []
    for h in HORIZONS:
        daily_pipe = daily_classifiers[h]
        daily_model = daily_pipe.named_steps["model"]
        daily_classes = list(daily_model.classes_)
        if 1 in daily_classes:
            up_idx = daily_classes.index(1)
            up_prob = float(daily_pipe.predict_proba(X_latest)[0, up_idx])
        else:
            up_prob = 0.0

        daily_up_probs.append(up_prob)
        daily_down_probs.append(1.0 - up_prob)
        daily_directions.append("上涨" if up_prob >= 0.5 else "下跌或持平")

    forecast["daily_up_probability"] = daily_up_probs
    forecast["daily_down_probability"] = daily_down_probs
    forecast["predicted_daily_direction"] = daily_directions

    # 7日累计涨跌概率（第7日收盘相对今天收盘）
    classifier_model = final_classifier.named_steps["model"]
    classes = list(classifier_model.classes_)
    up_idx = classes.index(1)

    up_probability = float(
        final_classifier.predict_proba(X_latest)[0, up_idx]
    )

    forecast["seven_day_up_probability"] = up_probability
    forecast["seven_day_down_probability"] = 1 - up_probability

    forecast.to_csv(
        DATA_DIR / "predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("AU 黄金未来 7 个交易日预测")
    print("=" * 65)
    print("最新行情日期：", latest_date.strftime("%Y-%m-%d"))
    print("最新 AU 收盘价：", round(current_price, 2), "元/克")
    print("未来 7 日上涨概率：", round(up_probability * 100, 2), "%")
    print("未来 7 日下跌概率：", round((1 - up_probability) * 100, 2), "%")
    print("\n逐日预测（方向概率针对该日相对前一交易日的涨跌）：")
    display_cols = [
        "horizon_trading_days",
        "predicted_price",
        "predicted_cumulative_return",
        "predicted_daily_direction",
        "daily_up_probability",
        "daily_down_probability",
    ]
    display_forecast = forecast[display_cols].copy()
    for col in ["daily_up_probability", "daily_down_probability"]:
        display_forecast[col] = display_forecast[col].map(lambda x: f"{x:.2%}")
    print(display_forecast.to_string(index=False))

    return forecast, latest_date, current_price, up_probability


# ============================================================
# 14. 简化的非重叠 7 日回测
# ============================================================

def run_backtest(
    df,
    features,
    classifier_template,
    test_X,
    test_y,
    test_prob
):
    """
    留出测试集上的非重叠 7 日信号回测：
    - 每隔 7 个 AU 交易日产生一次信号
    - 上涨概率 >= LONG_PROB_THRESHOLD 时做多
    - 否则空仓
    - 不计手续费、滑点、保证金和涨跌停
    该结果仅为研究性简化回测，不等同实盘收益。
    """
    cls_df = df.dropna(subset=["target_up_7d"]).copy()
    split = int(len(cls_df) * (1 - TEST_SIZE_RATIO))
    test_start = split

    # 与训练流程相同：测试集从 split 开始
    test_dates = cls_df.index[test_start:]
    bt = pd.DataFrame(index=test_dates)

    bt["actual_7d_return"] = cls_df.loc[
        test_dates, "target_return_7d"
    ].values
    bt["actual_up"] = cls_df.loc[
        test_dates, "target_up_7d"
    ].astype(int).values
    bt["up_probability"] = np.asarray(test_prob)

    # 每 7 个交易日开一次独立的 7 日交易，避免持有期重叠
    bt = bt.iloc[::FORECAST_HORIZON].copy()
    bt["position"] = (
        bt["up_probability"] >= LONG_PROB_THRESHOLD
    ).astype(int)

    bt["strategy_return"] = (
        bt["position"] * bt["actual_7d_return"]
    )

    bt["buy_and_hold_return"] = bt["actual_7d_return"]

    bt["strategy_equity"] = (
        1 + bt["strategy_return"].fillna(0)
    ).cumprod()

    bt["buy_hold_equity"] = (
        1 + bt["buy_and_hold_return"].fillna(0)
    ).cumprod()

    bt["strategy_drawdown"] = (
        bt["strategy_equity"] /
        bt["strategy_equity"].cummax() - 1
    )

    bt.to_csv(
        RESULT_DIR / "backtest.csv",
        encoding="utf-8-sig"
    )

    if len(bt):
        total_strategy = bt["strategy_equity"].iloc[-1] - 1
        total_buy_hold = bt["buy_hold_equity"].iloc[-1] - 1
        max_drawdown = bt["strategy_drawdown"].min()

        print("\n简化非重叠 7 日回测（未扣交易成本）：")
        print("交易次数：", len(bt))
        print("策略累计收益：", f"{total_strategy:.2%}")
        print("同期买入持有累计收益：", f"{total_buy_hold:.2%}")
        print("策略最大回撤：", f"{max_drawdown:.2%}")
    else:
        print("测试集太短，无法生成回测结果。")

    return bt


# ============================================================
# 15. 特征重要性
# ============================================================

def save_feature_importance(
    df,
    features,
    final_regressors,
    horizon=7
):
    model = final_regressors[horizon].named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        print("当前模型不支持 feature_importances_")
        return None

    importance = pd.Series(
        model.feature_importances_,
        index=features,
        name="importance"
    ).sort_values(ascending=False)

    importance.to_csv(
        RESULT_DIR / "feature_importance.csv",
        encoding="utf-8-sig"
    )

    print("\n7 日回归模型特征重要性 Top 15：")
    print(importance.head(15))

    return importance


# ============================================================
# 16. 可视化
# ============================================================

def create_charts(forecast, metrics_df, backtest, importance=None):
    # 图 1：未来 7 日预测价格
    plt.figure(figsize=(11, 5))
    plt.plot(
        forecast["horizon_trading_days"],
        forecast["predicted_price"],
        marker="o",
        label="Predicted AU price"
    )
    plt.xlabel("Future trading day")
    plt.ylabel("Price (CNY / gram)")
    plt.title("AU Gold Futures - 7 Trading Days Forecast")
    plt.xticks(HORIZONS)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "forecast_7days.png", dpi=160)
    plt.close()

    # 图 2：三个模型的 7 日回归测试集 MAE
    reg7 = metrics_df[
        (metrics_df["task"] == "regression_7d")
    ].dropna(subset=["test_mae"])

    if not reg7.empty:
        plt.figure(figsize=(9, 5))
        plt.bar(reg7["model"], reg7["test_mae"])
        plt.ylabel("MAE (7-day cumulative return)")
        plt.title("Model Comparison - 7D Regression Test MAE")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "model_comparison.png", dpi=160)
        plt.close()

    # 图 3：回测净值
    if backtest is not None and not backtest.empty:
        plt.figure(figsize=(11, 5))
        plt.plot(
            backtest.index,
            backtest["strategy_equity"],
            label="Strategy"
        )
        plt.plot(
            backtest.index,
            backtest["buy_hold_equity"],
            label="Buy & Hold"
        )
        plt.title("Non-overlapping 7-day Backtest")
        plt.ylabel("Equity (initial = 1)")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "backtest_equity.png", dpi=160)
        plt.close()

    # 图 4：特征重要性
    if importance is not None and not importance.empty:
        top = importance.head(15).sort_values()
        plt.figure(figsize=(10, 7))
        plt.barh(top.index, top.values)
        plt.xlabel("Feature importance")
        plt.title("Feature Importance - 7D Regression")
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "feature_importance.png", dpi=160)
        plt.close()


# ============================================================
# 17. 主程序
# ============================================================

def main():
    print("=" * 70)
    print("AU 国内黄金期货未来 7 个交易日 AI 预测系统")
    print("=" * 70)
    print("数据开始日期：", START_DATE)
    print("数据结束日期：", END_DATE)
    print("预测周期：未来 7 个交易日")
    print("模型：RandomForest / XGBoost / LightGBM")

    # A. 获取并处理数据
    df = build_dataset()

    # B. 特征列
    features = select_feature_columns(df)
    print("\n特征数量：", len(features))
    print("特征列表：", features)

    # 保存特征数据
    df.to_csv(
        DATA_DIR / "features.csv",
        encoding="utf-8-sig"
    )

    # C. 训练、交叉验证、测试集评估
    (
        metrics_df,
        final_regressors,
        final_classifier,
        best_cls_name,
        best_test_pipe,
        test_X,
        test_y,
        test_prob,
        test_pred
    ) = train_and_evaluate(df, features)

    # D. 训练未来第 1~7 个交易日的单日涨跌分类模型
    daily_classifiers, daily_direction_metrics = train_daily_direction_models(
        df, features
    )

    # E. 未来 7 日价格、每日涨跌概率及 7 日累计方向预测
    forecast, latest_date, current_price, up_probability = make_forecast(
        df,
        features,
        final_regressors,
        final_classifier,
        daily_classifiers
    )

    # E. 简化回测
    backtest = run_backtest(
        df,
        features,
        best_test_pipe,
        test_X,
        test_y,
        test_prob
    )

    # F. 特征重要性
    importance = save_feature_importance(
        df,
        features,
        final_regressors,
        horizon=7
    )

    # G. 图表
    create_charts(
        forecast,
        metrics_df,
        backtest,
        importance
    )

    print("\n" + "=" * 70)
    print("运行完成！")
    print("=" * 70)
    print("最新 AU 日期：", latest_date.strftime("%Y-%m-%d"))
    print("当前 AU 收盘价：", round(current_price, 2), "元/克")
    print("未来 7 日累计上涨概率：", f"{up_probability:.2%}")
    print("每日单日涨跌概率：详见 data/predictions.csv")
    print("分类模型：", best_cls_name)
    print("\n生成文件：")
    print("data/gold_raw.csv")
    print("data/features.csv")
    print("data/predictions.csv")
    print("results/model_metrics.csv")
    print("results/daily_direction_metrics.csv")
    print("results/backtest.csv")
    print("results/feature_importance.csv")
    print("results/forecast_7days.png")
    print("results/model_comparison.png")
    print("results/backtest_equity.png")
    print("results/feature_importance.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序运行失败：", repr(exc))
        print("\n排查建议：")
        print("1. 检查 PyCharm 解释器是否安装了 requirements 中的依赖。")
        print("2. 检查新浪财经、Yahoo Finance、FRED 网络是否可访问。")
        print("3. 检查 AkShare 接口是否变化：ak.futures_main_sina。")
        print("4. 查看上方完整 Traceback，定位具体数据源或字段。")
        raise
