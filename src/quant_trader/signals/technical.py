"""L3 技術指標與進場型態。"""

import pandas as pd

SIGNAL_COLUMNS = ["trend_ok", "pullback", "breakout"]


def add_indicators(ohlcv: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上 ma_short, ma_long, atr, rsi, volume_ma, prior_high 欄位。"""
    close = ohlcv["close"]
    return ohlcv.assign(
        ma_short=close.rolling(params["ma_short"]).mean(),
        ma_long=close.rolling(params["ma_long"]).mean(),
        atr=average_true_range(ohlcv, params["atr_window"]),
        rsi=relative_strength_index(close, params["rsi_window"]),
        volume_ma=ohlcv["volume"].rolling(params["breakout"]["volume_window"]).mean(),
        prior_high=close.rolling(params["breakout"]["high_window"]).max().shift(1),
    )


def add_signals(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上 trend_ok, pullback, breakout 三個布林欄（需先 add_indicators）。"""
    return df.assign(
        trend_ok=trend_ok(df, params),
        pullback=pullback_setup(df, params),
        breakout=breakout_setup(df, params),
    )


def average_true_range(ohlcv: pd.DataFrame, window: int) -> pd.Series:
    prev_close = ohlcv["close"].shift(1)
    true_range = pd.concat(
        [
            ohlcv["high"] - ohlcv["low"],
            (ohlcv["high"] - prev_close).abs(),
            (ohlcv["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


def relative_strength_index(close: pd.Series, window: int) -> pd.Series:
    """Wilder RSI。"""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss
    return (100 - 100 / (1 + rs)).where(loss > 0, 100.0).where(gain.notna())


def trend_ok(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤 > MA60、MA20 > MA60、MA60 斜率 > 0。"""
    slope = df["ma_long"].diff(params["ma_slope_window"])
    return (df["close"] > df["ma_long"]) & (df["ma_short"] > df["ma_long"]) & (slope > 0)


def pullback_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """RSI 曾跌破門檻、最低價曾觸及 MA20 + ATR 以下，且今日收盤 > 昨日最高。"""
    p = params["pullback"]
    rsi_dipped = _happened_within(df["rsi"] < p["rsi_below"], p["rsi_lookback"])
    near_ma = df["low"] <= df["ma_short"] + p["touch_atr"] * df["atr"]
    touched = _happened_within(near_ma, p["touch_lookback"])
    reversal = df["close"] > df["high"].shift(1)
    return rsi_dipped & touched & reversal


def breakout_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤創 N 日新高且量能放大。"""
    p = params["breakout"]
    return (df["close"] > df["prior_high"]) & (df["volume"] > p["volume_ratio"] * df["volume_ma"])


def _happened_within(condition: pd.Series, window: int) -> pd.Series:
    return condition.astype(float).rolling(window, min_periods=1).max() > 0
